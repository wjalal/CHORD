"""Stage A: partial fine-tuning of the SigLIP2 vision tower jointly with the pair head.

The last ``n_layers`` encoder layers, post-layernorm and pooling head are trainable; earlier layers
are frozen (no activations kept for them, since their parameters do not require grad). The
question side stays frozen (cached text-tower embeddings). Labels are the same train-split pair
labels as the frozen pair model.

Optional (sg020; main.tex "Stage A", L_facet): ``facet_weight`` > 0 adds linear facet heads on the fine-tuned image
embedding, trained with cross-entropy on provenance labels of train-split charts (targets only): the display
transform (level / relative / log) and the role (female / male / total / other). ``exclude_lineage_prefix`` /
``keep_lineages`` drop held-out-source train lineages from both the pair and the facet labels (zero-shot / few-shot).

Outputs are drop-in replacements for the frozen pipeline:
* ``<run>/embeddings.npy`` + ``chart_ids.json`` + copied query cache + ``index_manifest.json``
  (revision ``<base>+ft:<hash>``), i.e. a regular encode run;
* ``<run>/model.pt``: the jointly trained pair head, bound to that index;
* with facets: ``<run>/facets.json``, every chart's predicted facets (argmax and class probabilities).
"""

from __future__ import annotations

import io
import math
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from chord.compatibility.labels import OPS, build_pair_data, dropped_train_lineages, load_index
from chord.compatibility.model import PairMLP
from chord.compatibility.train import best_threshold, fit_temperature, pair_metrics, sigmoid
from chord.hashing import sha256_file, stable_hash
from chord.io import atomic_write_bytes, read_json, write_json
from chord.retrieval.embed import _save_npy
from chord.seed import seed_everything


@dataclass
class FinetuneConfig:
    n_layers: int = 4
    lr_encoder: float = 1e-5
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    pairs_per_step: int = 64
    max_epochs: int = 4
    eval_every_steps: int = 100
    patience_evals: int = 4
    seed: int = 42
    hidden: int = 256
    dropout: float = 0.1
    facet_weight: float = 0.0
    exclude_lineage_prefix: str = ""
    keep_lineages: int = 0


FACETS = {"transform": ("level", "relative", "log"), "role": ("female", "male", "total", "other")}


def facet_labels(p) -> dict[str, int]:
    """Provenance -> class index per facet (training targets only; never a model input)."""
    transform = ("relative" if p.normalization == "index_base_year" else
                 "log" if p.transform == "log_display" else "level")
    role = next((r for r in ("female", "male", "total") if p.measure_id.startswith(r + "_")), "other")
    return {"transform": FACETS["transform"].index(transform), "role": FACETS["role"].index(role)}


class FacetHeads(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.heads = torch.nn.ModuleDict({f: torch.nn.Linear(dim, len(c)) for f, c in FACETS.items()})

    def forward(self, emb: torch.Tensor) -> dict[str, torch.Tensor]:
        return {f: h(emb) for f, h in self.heads.items()}


def _pixels(data_root, store, ids, processor, device, dtype, batch=64) -> torch.Tensor:
    out = []
    for b in range(0, len(ids), batch):
        imgs = []
        for c in ids[b:b + batch]:
            with Image.open(data_root.path(store.chart(c).image_path)) as im:
                imgs.append(im.convert("RGB"))
        out.append(processor(images=imgs, return_tensors="pt")["pixel_values"].to(device, dtype))
    return torch.cat(out)


class Finetuner:
    def __init__(self, data_root, ds, base_index_rel: str, cfg: FinetuneConfig, device="cuda"):
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        self.cfg, self.device, self.ds, self.data_root = cfg, device, ds, data_root
        self.base_rel = base_index_rel
        self.index = load_index(data_root, ds, base_index_rel)
        m = self.index.manifest
        local = snapshot_download(m["model_id"], revision=m["revision"], local_files_only=True)
        self.model = AutoModel.from_pretrained(local, dtype=torch.float32).to(device)
        self.processor = AutoProcessor.from_pretrained(local)
        for p in self.model.parameters():
            p.requires_grad_(False)
        vm = self.model.vision_model
        self.trainable = list(vm.encoder.layers[-cfg.n_layers:]) + [vm.post_layernorm, vm.head]
        for mod in self.trainable:
            for p in mod.parameters():
                p.requires_grad_(True)
        self.ids = self.index.ids
        self.pos = {c: i for i, c in enumerate(self.ids)}
        self.pixels = _pixels(data_root, ds.store, self.ids, self.processor, device, torch.bfloat16)

    def embed(self, idx: torch.Tensor, grad: bool) -> torch.Tensor:
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.get_image_features(pixel_values=self.pixels[idx])
            out = out if isinstance(out, torch.Tensor) else out.pooler_output
        return F.normalize(out.float(), dim=-1)

    @torch.no_grad()
    def embed_all(self, batch: int = 64) -> torch.Tensor:
        self.model.eval()
        return torch.cat([self.embed(torch.arange(b, min(b + batch, len(self.ids)), device=self.device), False)
                          for b in range(0, len(self.ids), batch)])


def _pair_logits(head, emb_all, d, device):
    a = emb_all[torch.tensor([m["chart_i_pos"] for m in d.meta], device=device)]
    b = emb_all[torch.tensor([m["chart_j_pos"] for m in d.meta], device=device)]
    q = torch.from_numpy(d.q).to(device)
    op = torch.from_numpy(d.op).to(device)
    with torch.no_grad():
        head.eval()
        return head(q, a, b, op).float().cpu().numpy()


def run_finetune(data_root, ds, base_index_rel: str, run_rel: str, cfg: FinetuneConfig, log=print) -> dict:
    seed_everything(cfg.seed, deterministic_torch=False)
    device = "cuda"
    ft = Finetuner(data_root, ds, base_index_rel, cfg, device)
    drop = dropped_train_lineages(ds, cfg.exclude_lineage_prefix or None, cfg.keep_lineages)
    data = {s: build_pair_data(data_root, ds, ft.index, s, drop_lineages=drop if s == "train" else None)
            for s in ("train", "dev", "test")}
    charts = [ds.store.chart(c) for c in ft.ids]
    flab = {f: torch.tensor([facet_labels(p)[f] for p in charts], device=device) for f in FACETS}
    fmask = torch.tensor([p.split == "train" and p.lineage_group not in drop for p in charts], device=device)
    facets = FacetHeads(ft.index.emb.shape[1]).to(device) if cfg.facet_weight > 0 else None
    for d in data.values():
        for m in d.meta:
            m["chart_i_pos"], m["chart_j_pos"] = ft.pos[m["chart_i"]], ft.pos[m["chart_j"]]
    head = PairMLP(ft.index.emb.shape[1], cfg.hidden, cfg.dropout).to(device)
    params_enc = [p for mod in ft.trainable for p in mod.parameters()]
    head_params = list(head.parameters()) + (list(facets.parameters()) if facets is not None else [])
    opt = torch.optim.AdamW([{"params": params_enc, "lr": cfg.lr_encoder},
                             {"params": head_params, "lr": cfg.lr_head}], weight_decay=cfg.weight_decay)
    run_dir = data_root.path(run_rel)
    ckpt = run_dir / "finetune_checkpoint.pt"
    state = {"step": 0, "epoch": 0, "best": -1.0, "bad": 0, "history": [], "best_step": None}
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if ck["config"] != asdict(cfg):
            raise RuntimeError("finetune checkpoint has a different config")
        ft.model.load_state_dict(ck["encoder"], strict=False)
        head.load_state_dict(ck["head"])
        if facets is not None:
            facets.load_state_dict(ck["facets"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        log(f"resumed at step {state['step']}")
    tr = data["train"]
    w_all = torch.from_numpy(tr.w).to(device)
    y_all = torch.from_numpy(tr.y).to(device)
    q_all = torch.from_numpy(tr.q).to(device)
    op_all = torch.from_numpy(tr.op).to(device)
    ia = torch.tensor([m["chart_i_pos"] for m in tr.meta], device=device)
    ib = torch.tensor([m["chart_j_pos"] for m in tr.meta], device=device)
    steps_per_epoch = math.ceil(len(tr) / cfg.pairs_per_step)
    best_blob = None
    t0 = time.perf_counter()
    while state["epoch"] < cfg.max_epochs and state["bad"] < cfg.patience_evals:
        perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(cfg.seed * 31 + state["epoch"])).to(device)
        start = state["step"] - state["epoch"] * steps_per_epoch
        for s in range(start, steps_per_epoch):
            idx = perm[s * cfg.pairs_per_step:(s + 1) * cfg.pairs_per_step]
            uniq, inv = torch.unique(torch.cat([ia[idx], ib[idx]]), return_inverse=True)
            ft.model.train()
            head.train()
            emb = ft.embed(uniq, True)
            a, b = emb[inv[:len(idx)]], emb[inv[len(idx):]]
            logit = head(q_all[idx], a, b, op_all[idx])
            loss = (F.binary_cross_entropy_with_logits(logit, y_all[idx], reduction="none") * w_all[idx]).sum() / w_all[idx].sum()
            if facets is not None and bool(fmask[uniq].any()):  # L_facet on this step's labelled train charts
                keep = uniq[fmask[uniq]]
                out = facets(emb[fmask[uniq]])
                loss = loss + cfg.facet_weight * sum(F.cross_entropy(out[f], flab[f][keep]) for f in FACETS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_enc + head_params, 1.0)
            opt.step()
            state["step"] += 1
            if state["step"] % cfg.eval_every_steps == 0 or s == steps_per_epoch - 1:
                emb_all = ft.embed_all()
                p = sigmoid(_pair_logits(head, emb_all, data["dev"], device))
                m = pair_metrics(data["dev"].y, p, 0.5)
                state["history"].append({"step": state["step"], "loss": float(loss.detach()),
                                         "dev_auprc": m["auprc"], "dev_auroc": m["auroc"],
                                         "seconds": round(time.perf_counter() - t0, 1)})
                log(f"step {state['step']:5d} loss {float(loss.detach()):.4f} dev AUPRC {m['auprc']:.4f} "
                    f"AUROC {m['auroc']:.4f} ({time.perf_counter() - t0:.0f}s)")
                if (m["auprc"] or 0) > state["best"] + 1e-4:
                    state.update(best=m["auprc"], bad=0, best_step=state["step"])
                    best_blob = {"encoder": {k: v.detach().cpu().clone() for mod in ft.trainable
                                             for k, v in _named(ft.model, mod).items()},
                                 "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                                 "facets": ({k: v.detach().cpu().clone() for k, v in facets.state_dict().items()}
                                            if facets is not None else None)}
                else:
                    state["bad"] += 1
                buf = io.BytesIO()
                torch.save({"encoder": {k: v for mod in ft.trainable for k, v in _named(ft.model, mod).items()},
                            "head": head.state_dict(), "optimizer": opt.state_dict(), "state": state,
                            "facets": facets.state_dict() if facets is not None else None,
                            "config": asdict(cfg)}, buf)
                atomic_write_bytes(ckpt, buf.getvalue())
                if state["bad"] >= cfg.patience_evals:
                    break
        else:
            state["epoch"] += 1
            continue
        break
    if best_blob is not None:
        ft.model.load_state_dict(best_blob["encoder"], strict=False)
        head.load_state_dict(best_blob["head"])
        if facets is not None:
            facets.load_state_dict(best_blob["facets"])
    emb_all = ft.embed_all()
    facet_metrics = {}
    if facets is not None:
        with torch.no_grad():
            facets.eval()
            prob = {f: torch.softmax(v.float(), -1).cpu().numpy() for f, v in facets(emb_all).items()}
        write_json(data_root.path(run_rel) / "facets.json", {
            c: {f: {"label": FACETS[f][int(prob[f][i].argmax())],
                    "probs": {k: round(float(x), 4) for k, x in zip(FACETS[f], prob[f][i])}} for f in FACETS}
            for i, c in enumerate(ft.ids)})
        for split in ("train", "dev", "test"):
            rows = [i for i, p in enumerate(charts) if p.split == split]
            facet_metrics[split] = {f: {"accuracy": float(np.mean([prob[f][i].argmax() == int(flab[f][i]) for i in rows])),
                                        "recall": {c: f"{sum(1 for i in rows if int(flab[f][i]) == k and prob[f][i].argmax() == k)}/"
                                                      f"{sum(1 for i in rows if int(flab[f][i]) == k)}"
                                                   for k, c in enumerate(FACETS[f])}}
                                    for f in FACETS} if rows else {}
        log(f"facets: {facet_metrics}")
    logits = {s: _pair_logits(head, emb_all, d, device) for s, d in data.items()}
    temperature = fit_temperature(logits["dev"], data["dev"].y)
    threshold = best_threshold(data["dev"].y, sigmoid(logits["dev"] / temperature))
    metrics = {s: pair_metrics(d.y, sigmoid(logits[s] / temperature), threshold) for s, d in data.items()}

    base_dir = data_root.path(base_index_rel)
    base = read_json(base_dir / "index_manifest.json")
    tag = stable_hash({"base": base["revision"], "cfg": asdict(cfg), "best_step": state["best_step"]}, 12)
    _save_npy(run_dir / "embeddings.npy", emb_all.cpu().numpy().astype(np.float16))
    write_json(run_dir / "chart_ids.json", ft.ids)
    for name in ("queries.npy", "query_ids.json"):
        shutil.copyfile(base_dir / name, run_dir / name)
    files = {n: sha256_file(run_dir / n) for n in ("embeddings.npy", "chart_ids.json", "queries.npy", "query_ids.json")}
    manifest = {**{k: base[k] for k in ("dataset_hash", "model_id", "dtype", "charts")},
                "encoder": "siglip2ft", "revision": f"{base['revision']}+ft:{tag}", "base_index": base_index_rel,
                "n": len(ft.ids), "dim": int(emb_all.shape[1]), "finetune_config": asdict(cfg), "files": files}
    write_json(run_dir / "index_manifest.json", manifest)
    buf = io.BytesIO()
    torch.save({"model": head.state_dict(), "model_config": head.config, "train_config": asdict(cfg),
                "temperature": temperature, "threshold": threshold, "index_rel": run_rel,
                "index_charts": manifest["charts"], "revision": manifest["revision"],
                "encoder": manifest["model_id"], "dataset_hash": ds.dataset_hash, "ocr_text": False}, buf)
    atomic_write_bytes(run_dir / "model.pt", buf.getvalue())
    return {"metrics": metrics, "facets": facet_metrics, "temperature": temperature, "threshold": threshold,
            "best_step": state["best_step"], "history": state["history"],
            "seconds": round(time.perf_counter() - t0, 1),
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20}


def _named(model, module) -> dict:
    """State-dict entries (full model keys) for one submodule."""
    ids = {id(p) for p in module.parameters()} | {id(b) for b in module.buffers()}
    return {k: v for k, v in model.state_dict(keep_vars=True).items() if id(v) in ids}
