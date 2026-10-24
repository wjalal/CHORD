"""Retrieval-side contrastive fine-tuning of SigLIP2 (top layers of both towers).

Frozen SigLIP2 text->image retrieval is at chance on charts, so candidate pools come from BM25 over
OCR text, and 3-chart evidence sets often never reach the pool. This trains the question tower and
the chart tower to put *every chart of some valid evidence set* near the question.

* Positives for a training question: the union of charts in its oracle-valid *minimal* sets (the
  train-split set labels used by the set model; 2- and 3-chart sets).
* Negatives: the question's other in-lineage charts (invalid twins, other measures), sampled
  cross-lineage topical charts, random train-split charts, and everything else in the batch.
* Loss: SigLIP's pairwise sigmoid loss with learnable scale/bias (initialised from the model).
* Only the top ``n_vision_layers`` / ``n_text_layers`` train. Vision hidden states at the frozen
  boundary are computed once and cached on the GPU, so a step runs only the top layers.
* Model selection on dev: fraction of questions with some valid set fully inside the top ``eval_k``
  over the whole public corpus (the candidate-pool ceiling the selectors are limited by).

The output is a regular encode run (``embeddings.npy`` + ``queries.npy`` + ``index_manifest.json``,
revision ``<base>+rt:<hash>``) usable by ``CachedEmbeddingRetriever`` and the fused retriever.
Training touches only the train split; dev is used for early stopping only.
"""

from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from chord.compatibility.labels import load_index
from chord.compatibility.set_model import cached_labels
from chord.hashing import sha256_file, stable_hash
from chord.io import atomic_write_bytes, read_json, write_json
from chord.retrieval.embed import _save_npy, text_key
from chord.retrieval.siglip2 import TEXT_MAX_LENGTH
from chord.seed import seed_everything


@dataclass
class DenseTrainConfig:
    n_vision_layers: int = 4
    n_text_layers: int = 4
    lr: float = 1e-5
    lr_logit: float = 1e-3
    weight_decay: float = 1e-4
    questions_per_step: int = 16
    hard_negatives: int = 4
    random_negatives: int = 32
    max_epochs: int = 8
    eval_every_steps: int = 30
    patience_evals: int = 6
    eval_k: int = 20
    seed: int = 42


def _first(x):
    return x[0] if isinstance(x, tuple) else x


def evidence_targets(rows: list[dict]) -> tuple[dict, dict, dict]:
    """From set-label rows: positives (charts of valid minimal sets), the valid sets themselves,
    and hard negatives (charts seen in the question's candidate sets that are never positive)."""
    pos, sets, seen = {}, {}, {}
    for r in rows:
        seen.setdefault(r["question_id"], set()).update(r["charts"])
        if r["label"] == 1:
            pos.setdefault(r["question_id"], set()).update(r["charts"])
            sets.setdefault(r["question_id"], []).append(frozenset(r["charts"]))
    hard = {q: sorted(seen[q] - pos.get(q, set())) for q in seen}
    return {q: sorted(v) for q, v in pos.items()}, sets, hard


class DenseTuner:
    def __init__(self, data_root, ds, base_index_rel: str, cfg: DenseTrainConfig, device="cuda", log=print):
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        self.cfg, self.device, self.ds, self.data_root = cfg, device, ds, data_root
        self.index = load_index(data_root, ds, base_index_rel)
        m = self.index.manifest
        local = snapshot_download(m["model_id"], revision=m["revision"], local_files_only=True)
        self.model = AutoModel.from_pretrained(local, dtype=torch.float32).to(device)
        self.processor = AutoProcessor.from_pretrained(local)
        for p in self.model.parameters():
            p.requires_grad_(False)
        vm, tm = self.model.vision_model, self.model.text_model
        self.vsplit = len(vm.encoder.layers) - cfg.n_vision_layers
        self.trainable = (list(vm.encoder.layers[self.vsplit:]) + [vm.post_layernorm, vm.head]
                          + list(tm.encoder.layers[-cfg.n_text_layers:]) + [tm.final_layer_norm, tm.head])
        for mod in self.trainable:
            for p in mod.parameters():
                p.requires_grad_(True)
        self.logit_scale = torch.nn.Parameter(self.model.logit_scale.detach().clone())
        self.logit_bias = torch.nn.Parameter(self.model.logit_bias.detach().clone())
        self.ids = self.index.ids
        self.pos = {c: i for i, c in enumerate(self.ids)}
        t0 = time.perf_counter()
        self.hidden = self._boundary_cache()
        emb0 = self.embed_charts_all()
        agree = float((emb0.cpu() * torch.from_numpy(self.index.emb)).sum(-1).mean())
        log(f"cached vision boundary states {tuple(self.hidden.shape)} in {time.perf_counter() - t0:.0f}s; "
            f"cosine vs base index {agree:.4f}")
        if agree < 0.99:
            raise RuntimeError(f"partial forward disagrees with the base index (mean cosine {agree:.4f})")

    @torch.no_grad()
    def _boundary_cache(self, batch: int = 32) -> torch.Tensor:
        vm = self.model.vision_model
        out = []
        for b in range(0, len(self.ids), batch):
            imgs = []
            for c in self.ids[b:b + batch]:
                with Image.open(self.data_root.path(self.ds.store.chart(c).image_path)) as im:
                    imgs.append(im.convert("RGB"))
            px = self.processor(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = vm.embeddings(px)
                for layer in vm.encoder.layers[:self.vsplit]:
                    h = _first(layer(h, None))
            out.append(h.to(torch.bfloat16))
        return torch.cat(out)

    def embed_charts(self, idx: torch.Tensor, grad: bool) -> torch.Tensor:
        vm = self.model.vision_model
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.hidden[idx]
            for layer in vm.encoder.layers[self.vsplit:]:
                h = _first(layer(h, None))
            out = vm.head(vm.post_layernorm(h))
            out = out if isinstance(out, torch.Tensor) else out.pooler_output
        return F.normalize(out.float(), dim=-1)

    def embed_texts(self, texts: list[str], grad: bool) -> torch.Tensor:
        inputs = self.processor(text=texts, padding="max_length", max_length=TEXT_MAX_LENGTH,
                                truncation=True, return_tensors="pt").to(self.device)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.get_text_features(**inputs)
            out = out if isinstance(out, torch.Tensor) else out.pooler_output
        return F.normalize(out.float(), dim=-1)

    @torch.no_grad()
    def embed_charts_all(self, batch: int = 64) -> torch.Tensor:
        self.model.eval()
        return torch.cat([self.embed_charts(torch.arange(b, min(b + batch, len(self.ids)), device=self.device), False)
                          for b in range(0, len(self.ids), batch)])

    @torch.no_grad()
    def embed_texts_all(self, texts: list[str], batch: int = 128) -> torch.Tensor:
        self.model.eval()
        return torch.cat([self.embed_texts(texts[b:b + batch], False) for b in range(0, len(texts), batch)])

    def params(self):
        return [p for mod in self.trainable for p in mod.parameters()]

    def trainable_state(self) -> dict:
        ids = {id(p) for p in self.params()} | {id(b) for mod in self.trainable for b in mod.buffers()}
        sd = {k: v for k, v in self.model.state_dict(keep_vars=True).items() if id(v) in ids}
        return {**{k: v.detach().cpu().clone() for k, v in sd.items()},
                "__logit_scale": self.logit_scale.detach().cpu().clone(),
                "__logit_bias": self.logit_bias.detach().cpu().clone()}

    def load_trainable(self, sd: dict) -> None:
        sd = dict(sd)
        with torch.no_grad():
            self.logit_scale.copy_(sd.pop("__logit_scale"))
            self.logit_bias.copy_(sd.pop("__logit_bias"))
        self.model.load_state_dict(sd, strict=False)


def valid_set_recall(chart_emb: torch.Tensor, q_emb: torch.Tensor, ids: list[str], qids: list[str],
                     sets: dict, k: int) -> dict:
    """Fraction of questions with some valid set fully in the top-k, and mean positive-chart recall."""
    top = torch.topk(q_emb @ chart_emb.T, k, dim=1).indices.cpu().numpy()
    full, chart_rec = [], []
    for row, q in zip(top, qids):
        got = {ids[j] for j in row}
        vs = sets.get(q, [])
        full.append(float(any(s <= got for s in vs)))
        u = set().union(*vs) if vs else set()
        chart_rec.append(len(u & got) / len(u) if u else 0.0)
    return {"valid_set_in_topk": float(np.mean(full)), "positive_chart_recall": float(np.mean(chart_rec)),
            "n": len(qids)}


def run_dense_training(data_root, ds, base_index_rel: str, run_rel: str, cfg: DenseTrainConfig, log=print) -> dict:
    seed_everything(cfg.seed, deterministic_torch=False)
    device = "cuda"
    tuner = DenseTuner(data_root, ds, base_index_rel, cfg, device, log)
    qtext = {q.question_id: q.question for q in ds.questions}
    lab = {s: evidence_targets(cached_labels(data_root, ds, s, 42, 6)) for s in ("train", "dev", "test")}
    pos_tr, _, hard_tr = lab["train"]
    train_q = sorted(q for q in pos_tr if q in qtext)
    train_charts = np.array([tuner.pos[c.chart_id] for c in ds.store.public_corpus()
                             if ds.store.chart(c.chart_id).split == "train"])
    dev_q = sorted(q for q in lab["dev"][1] if q in qtext)
    log(f"train questions {len(train_q)}, train charts {len(train_charts)}, dev questions {len(dev_q)}")

    params = tuner.params()
    opt = torch.optim.AdamW([{"params": params, "lr": cfg.lr},
                             {"params": [tuner.logit_scale, tuner.logit_bias], "lr": cfg.lr_logit,
                              "weight_decay": 0.0}], weight_decay=cfg.weight_decay)
    run_dir = data_root.path(run_rel)
    ckpt = run_dir / "dense_checkpoint.pt"
    state = {"step": 0, "epoch": 0, "best": -1.0, "bad": 0, "history": [], "best_step": None}
    best_blob = None

    def evaluate(split_q, sets):
        c = tuner.embed_charts_all()
        q = tuner.embed_texts_all([qtext[x] for x in split_q])
        return valid_set_recall(c, q, tuner.ids, split_q, sets, cfg.eval_k)

    base = evaluate(dev_q, lab["dev"][1])
    log(f"frozen dev: {base}")
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if ck["config"] != asdict(cfg):
            raise RuntimeError("dense checkpoint has a different config")
        tuner.load_trainable(ck["trainable"])
        opt.load_state_dict(ck["optimizer"])
        state, best_blob = ck["state"], ck["best_blob"]
        log(f"resumed at step {state['step']}")
    steps_per_epoch = int(np.ceil(len(train_q) / cfg.questions_per_step))
    t0 = time.perf_counter()
    while state["epoch"] < cfg.max_epochs and state["bad"] < cfg.patience_evals:
        order = np.random.default_rng(cfg.seed * 31 + state["epoch"]).permutation(len(train_q))
        start = state["step"] - state["epoch"] * steps_per_epoch
        for s in range(start, steps_per_epoch):
            rng = np.random.default_rng([cfg.seed, state["step"]])
            batch_q = [train_q[i] for i in order[s * cfg.questions_per_step:(s + 1) * cfg.questions_per_step]]
            charts = set()
            for q in batch_q:
                charts.update(tuner.pos[c] for c in pos_tr[q])
                h = hard_tr.get(q, [])
                if h:
                    charts.update(tuner.pos[c] for c in rng.choice(h, min(cfg.hard_negatives, len(h)), replace=False))
            charts.update(rng.choice(train_charts, cfg.random_negatives, replace=False).tolist())
            charts = sorted(charts)
            y = torch.tensor([[1.0 if tuner.ids[j] in pos_tr[q] else -1.0 for j in charts] for q in batch_q],
                             device=device)
            tuner.model.train()
            ce = tuner.embed_charts(torch.tensor(charts, device=device), True)
            qe = tuner.embed_texts([qtext[q] for q in batch_q], True)
            logits = tuner.logit_scale.exp() * qe @ ce.T + tuner.logit_bias
            loss = -F.logsigmoid(y * logits).sum() / len(batch_q)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            state["step"] += 1
            if state["step"] % cfg.eval_every_steps == 0 or s == steps_per_epoch - 1:
                m = evaluate(dev_q, lab["dev"][1])
                state["history"].append({"step": state["step"], "loss": float(loss.detach()), **m,
                                         "seconds": round(time.perf_counter() - t0, 1)})
                log(f"step {state['step']:5d} loss {float(loss.detach()):.4f} dev valid_set@{cfg.eval_k} "
                    f"{m['valid_set_in_topk']:.4f} chart_recall {m['positive_chart_recall']:.4f} "
                    f"({time.perf_counter() - t0:.0f}s)")
                if m["valid_set_in_topk"] > state["best"] + 1e-4:
                    state.update(best=m["valid_set_in_topk"], bad=0, best_step=state["step"])
                    best_blob = tuner.trainable_state()
                else:
                    state["bad"] += 1
                buf = io.BytesIO()
                torch.save({"trainable": tuner.trainable_state(), "optimizer": opt.state_dict(), "state": state,
                            "best_blob": best_blob, "config": asdict(cfg)}, buf)
                atomic_write_bytes(ckpt, buf.getvalue())
                if state["bad"] >= cfg.patience_evals:
                    break
        else:
            state["epoch"] += 1
            continue
        break
    if best_blob is not None:
        tuner.load_trainable(best_blob)
    metrics = {"frozen_dev": base, "dev": evaluate(dev_q, lab["dev"][1]),
               "test": evaluate(sorted(q for q in lab["test"][1] if q in qtext), lab["test"][1])}
    log(f"final dev {metrics['dev']}  test {metrics['test']}")

    emb_all = tuner.embed_charts_all()
    texts, seen = [], set()
    for q in ds.questions:
        key = text_key(q.question)
        if key not in seen:
            seen.add(key)
            texts.append(q.question)
    qv = tuner.embed_texts_all(texts)
    base_dir = data_root.path(base_index_rel)
    bm = read_json(base_dir / "index_manifest.json")
    tag = stable_hash({"base": bm["revision"], "cfg": asdict(cfg), "best_step": state["best_step"]}, 12)
    _save_npy(run_dir / "embeddings.npy", emb_all.cpu().numpy().astype(np.float16))
    write_json(run_dir / "chart_ids.json", tuner.ids)
    _save_npy(run_dir / "queries.npy", qv.cpu().numpy().astype(np.float16))
    write_json(run_dir / "query_ids.json", [text_key(t) for t in texts])
    files = {n: sha256_file(run_dir / n) for n in ("embeddings.npy", "chart_ids.json", "queries.npy", "query_ids.json")}
    write_json(run_dir / "index_manifest.json",
               {**{k: bm[k] for k in ("dataset_hash", "model_id", "dtype", "charts")},
                "encoder": "siglip2rt", "revision": f"{bm['revision']}+rt:{tag}", "base_index": base_index_rel,
                "n": len(tuner.ids), "dim": int(emb_all.shape[1]), "dense_config": asdict(cfg), "files": files})
    return {"metrics": metrics, "best_step": state["best_step"], "history": state["history"],
            "logit_scale": float(tuner.logit_scale.exp()), "logit_bias": float(tuner.logit_bias),
            "seconds": round(time.perf_counter() - t0, 1),
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20}
