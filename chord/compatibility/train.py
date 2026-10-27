"""Pair-model training with atomic periodic checkpoints and exact mid-epoch resume.

Per-epoch shuffles are seeded by (seed, epoch), so a resumed run replays the same batch order.
Model, optimizer, CUDA/CPU RNG state, step and batch cursor are all checkpointed. Early stopping,
temperature scaling and the decision threshold use the dev split only.
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from chord.cluster.checkpoint import CheckpointPolicy, GracefulStop
from chord.compatibility.labels import PairData
from chord.compatibility.model import PairMLP
from chord.io import atomic_write_bytes
from chord.seed import seed_everything


@dataclass
class TrainConfig:
    hidden: int = 256
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 8
    seed: int = 42
    ckpt_every_steps: int = 500
    ckpt_every_seconds: float = 900.0
    exclude_invalid_twins: bool = False   # narrow ablation (see labels.build_pair_data)
    exclude_twin_negatives: bool = False  # ablation D proper
    use_ocr_text: bool = False            # add embeddings of OCR text read from each chart's pixels
    exclude_lineage_prefix: str | None = None  # drop these lineages from the train split (zero-shot runs)
    keep_lineages: int = 0  # ... except this many of them (fixed hash order): few-shot curves


def tensors(d: PairData, device) -> list[torch.Tensor]:
    return [torch.from_numpy(x).to(device) for x in (d.q, d.a, d.b, d.op, d.y, d.w, d.ta, d.tb)]


@torch.no_grad()
def predict_logits(model: PairMLP, d: PairData, device, batch: int = 8192) -> np.ndarray:
    model.eval()
    q, a, b, op, _, _, ta, tb = tensors(d, device)
    out = [model(q[i:i + batch], a[i:i + batch], b[i:i + batch], op[i:i + batch],
                 ta[i:i + batch], tb[i:i + batch]).float().cpu()
           for i in range(0, len(d), batch)]
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    # Clipping avoids overflow warnings; float64 sigmoid already saturates beyond |x| ~ 37.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) | (hi == 1.0))
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def pair_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    out = {"n": int(len(y)), "positives": int(y.sum())}
    both = 0 < y.sum() < len(y)
    out["auroc"] = float(roc_auc_score(y, p)) if both else None
    out["auprc"] = float(average_precision_score(y, p)) if y.sum() else None
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    out["precision_valid"] = tp / int(pred.sum()) if pred.sum() else None
    out["recall_valid"] = tp / int(y.sum()) if y.sum() else None
    out["macro_f1"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out["accuracy"] = float((pred == y).mean()) if len(y) else None
    out["ece"] = ece(y, p) if len(y) else None
    return out


def grouped(d: PairData, p: np.ndarray, threshold: float, key: str, min_n: int = 10) -> dict:
    groups: dict = {}
    for i, m in enumerate(d.meta):
        groups.setdefault(str(m[key]), []).append(i)
    return {g: pair_metrics(d.y[idx], p[idx], threshold)
            for g, idx in sorted(groups.items()) if len(idx) >= min_n}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best_t, best_nll = 1.0, math.inf
    for t in np.exp(np.linspace(-3, 3, 241)):
        p = np.clip(sigmoid(logits / t), 1e-7, 1 - 1e-7)
        nll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        if nll < best_nll - 1e-12:
            best_t, best_nll = float(t), nll
    return best_t


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    cands = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    scores = [(f1_score(y, (p >= t).astype(int), average="macro", zero_division=0), -abs(t - 0.5), t)
              for t in cands]
    return float(max(scores)[2]) if scores else 0.5


def _save(path: Path, model, opt, state: dict, cfg: TrainConfig) -> None:
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "state": state,
                "config": asdict(cfg), "model_config": model.config,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
               buf)
    atomic_write_bytes(path, buf.getvalue())


def train_pair_model(train: PairData, dev: PairData, cfg: TrainConfig, ckpt_path: Path, device,
                     log=print, max_steps: int | None = None):
    """Returns (model, state, status) with status in {"completed", "interrupted"}."""
    seed_everything(cfg.seed)
    model = PairMLP(train.q.shape[1], cfg.hidden, cfg.dropout, text_dim=train.ta.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    state = {"epoch": 0, "batch": 0, "step": 0, "best_auprc": -1.0, "best_epoch": None,
             "best_model": None, "bad_epochs": 0, "history": [], "epoch_loss": [0.0, 0]}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["config"] != asdict(cfg):
            raise RuntimeError(f"{ckpt_path} was written with a different TrainConfig")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        torch.set_rng_state(ck["rng_cpu"].cpu())  # map_location may have moved it
        if ck["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng_cuda"]])
        log(f"resumed from step {state['step']} (epoch {state['epoch']}, batch {state['batch']})")
    if state["bad_epochs"] >= cfg.patience or state["epoch"] >= cfg.max_epochs:
        model.load_state_dict(state["best_model"])
        return model, state, "completed"

    q, a, b, op, y, w, ta, tb = tensors(train, device)
    n, bs = len(train), cfg.batch_size
    n_batches = math.ceil(n / bs)
    policy = CheckpointPolicy(cfg.ckpt_every_steps, cfg.ckpt_every_seconds)
    policy.mark_saved(state["step"])
    steps_this_call = 0
    with GracefulStop() as stop:
        while state["epoch"] < cfg.max_epochs:
            model.train()
            g = torch.Generator().manual_seed(cfg.seed * 100003 + state["epoch"])
            perm = torch.randperm(n, generator=g).to(device)
            for bi in range(state["batch"], n_batches):
                idx = perm[bi * bs:(bi + 1) * bs]
                logits = model(q[idx], a[idx], b[idx], op[idx], ta[idx], tb[idx])
                loss_vec = F.binary_cross_entropy_with_logits(logits, y[idx], reduction="none")
                loss = (loss_vec * w[idx]).sum() / w[idx].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                state["step"] += 1
                state["batch"] = bi + 1
                state["epoch_loss"][0] += float(loss.detach())
                state["epoch_loss"][1] += 1
                steps_this_call += 1
                if policy.should_save(state["step"]):
                    _save(ckpt_path, model, opt, state, cfg)
                    policy.mark_saved(state["step"])
                if stop.requested or (max_steps is not None and steps_this_call >= max_steps):
                    _save(ckpt_path, model, opt, state, cfg)
                    return model, state, "interrupted"
            dev_p = sigmoid(predict_logits(model, dev, device))
            m = pair_metrics(dev.y, dev_p, 0.5)
            train_loss = state["epoch_loss"][0] / max(1, state["epoch_loss"][1])
            state["history"].append({"epoch": state["epoch"], "step": state["step"],
                                     "train_loss": train_loss, "dev_auprc": m["auprc"],
                                     "dev_auroc": m["auroc"], "utc_time": time.time()})
            log(f"epoch {state['epoch']:3d} step {state['step']:6d} loss {train_loss:.4f} "
                f"dev AUPRC {m['auprc']:.4f} AUROC {m['auroc']:.4f}")
            if (m["auprc"] or 0) > state["best_auprc"] + 1e-4:
                state.update(best_auprc=m["auprc"], best_epoch=state["epoch"], bad_epochs=0,
                             best_model={k: v.detach().cpu().clone()
                                         for k, v in model.state_dict().items()})
            else:
                state["bad_epochs"] += 1
            state.update(epoch=state["epoch"] + 1, batch=0, epoch_loss=[0.0, 0])
            _save(ckpt_path, model, opt, state, cfg)
            policy.mark_saved(state["step"])
            if state["bad_epochs"] >= cfg.patience:
                log(f"early stop: no dev AUPRC gain for {cfg.patience} epochs")
                break
    model.load_state_dict(state["best_model"])
    return model, state, "completed"
