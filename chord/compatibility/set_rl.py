"""Stage C (main.tex, optional): execution-grounded GRPO for the Stage B set model.

Policy: a softmax, per training question, over its candidate sets (the same candidate rows Stage B trains on; their
oracle labels are not used here). Reward: a frozen reader's answer on the set, i.e. derender-then-execute over the
cached pixel-derived tables (``table_reader.answer``), graded against the program's reference answer, minus
``size_penalty`` per chart beyond two ("correctness less set-size penalty"). GRPO: per question, ``group`` sets are
sampled from the policy and their rewards normalised within the group; an exact KL term over the enumerated
candidates keeps the policy near the initial (Stage B) model. Model selection uses the dev mean reward of each
question's argmax set, so no oracle label is used after initialisation. The temperature is refitted on dev labels as
in Stage B, because the selector mixes P(valid) with relevance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from chord.compatibility.set_model import _segment_logsumexp
from chord.seed import seed_everything


@dataclass
class SetRLConfig:
    group: int = 16             # sets sampled per question (GRPO group)
    questions_per_step: int = 64
    lr: float = 5e-5
    kl: float = 0.05            # weight of KL(policy || initial model) over the enumerated candidates
    size_penalty: float = 0.1   # reward cost per chart beyond two
    max_epochs: int = 12
    patience: int = 3
    seed: int = 42
    change_charts: bool = False  # the reader's post-hoc OWID "Change in" reading (table-qa --change-charts)


def set_rewards(rows: list[dict], questions: dict, tables: dict, texts: dict, labels: dict,
                size_penalty: float, change_charts: bool = False) -> np.ndarray:
    """Reward per candidate row: frozen-reader answer correct (0 / 1) minus ``size_penalty`` * (|S| - 2)."""
    from chord.evaluation.reader import grade
    from chord.evaluation.table_reader import answer

    cache: dict[tuple, float] = {}
    out = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        key = (r["question_id"], tuple(r["charts"]))
        if key not in cache:
            q = questions[r["question_id"]]
            res = answer(q.question, [tables[c] for c in r["charts"]], [texts[c] for c in r["charts"]],
                         change_charts=change_charts)
            cache[key] = float(bool(res["answer"]) and grade(res["answer"], q, labels)["correct"])
        out[i] = cache[key] - size_penalty * (len(r["charts"]) - 2)
    return out


def _groups(rows: list[dict]) -> list[np.ndarray]:
    by_q: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_q.setdefault(r["question_id"], []).append(i)
    return [np.array(v) for _, v in sorted(by_q.items())]


def _forward(model, tens, idx):
    q, x, t, pad, op = tens[:5]
    return model(q[idx], x[idx], t[idx], pad[idx], op[idx])


@torch.no_grad()
def argmax_reward(model, tens, groups, reward) -> float:
    """Mean over questions of the reward of the policy's most probable candidate set."""
    model.eval()
    total = 0.0
    for start in range(0, len(groups), 256):
        chunk = groups[start:start + 256]
        idx = torch.from_numpy(np.concatenate(chunk)).to(tens[0].device)
        logit = _forward(model, tens, idx).float().cpu().numpy()
        pos = 0
        for gr in chunk:
            total += float(reward[gr[int(np.argmax(logit[pos:pos + len(gr)]))]])
            pos += len(gr)
    return total / len(groups)


def train_set_rl(model, ref_model, tens: dict, rows: dict, reward: dict, cfg: SetRLConfig, device, log=print):
    """GRPO on ``rows["train"]`` (tensors ``tens["train"]``); returns (best model state, history)."""
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    groups = {s: _groups(rows[s]) for s in ("train", "dev")}
    tr, r_tr = tens["train"], torch.from_numpy(reward["train"]).to(device)
    with torch.no_grad():
        ref_model.eval()
        ref_logit = torch.cat([_forward(ref_model, tr, torch.arange(i, min(i + 8192, len(tr[0])), device=device))
                               for i in range(0, len(tr[0]), 8192)]).float()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    best = argmax_reward(model, tens["dev"], groups["dev"], reward["dev"])
    history = [{"epoch": -1, "dev_argmax_reward": best}]
    log(f"init dev argmax reward {best:.4f}")
    best_state, bad = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
    for epoch in range(cfg.max_epochs):
        order = rng.permutation(len(groups["train"]))
        pg_sum = kl_sum = 0.0
        steps = 0
        for start in range(0, len(order), cfg.questions_per_step):
            model.eval()  # no dropout: the sampling policy and the updated policy are the same function
            chunk = [groups["train"][j] for j in order[start:start + cfg.questions_per_step]]
            idx = torch.from_numpy(np.concatenate(chunk)).to(device)
            g = torch.from_numpy(np.concatenate([np.full(len(gr), i) for i, gr in enumerate(chunk)])).to(device)
            logit = _forward(model, tr, idx).float()
            logp = logit - _segment_logsumexp(logit, g, len(chunk))[g]
            ref = ref_logit[idx]
            ref_logp = ref - _segment_logsumexp(ref, g, len(chunk))[g]
            p = logp.exp()
            kl = torch.zeros(len(chunk), device=device).index_add(0, g, p * (logp - ref_logp)).mean()
            pg, n_pg, pos = logit.new_zeros(()), 0, 0
            probs = p.detach().cpu().numpy().astype(np.float64)
            r = r_tr[idx]
            for gr in chunk:
                sl = slice(pos, pos + len(gr))
                pr = probs[sl] / probs[sl].sum()
                pick = torch.from_numpy(rng.choice(len(gr), cfg.group, p=pr)).to(device) + pos
                rs = r[pick]
                if float(rs.std()) > 1e-6:  # a group with one reward value carries no signal
                    adv = (rs - rs.mean()) / (rs.std() + 1e-6)
                    pg = pg - (adv * logp[pick]).sum()
                    n_pg += cfg.group
                pos += len(gr)
            loss = (pg / max(n_pg, 1)) + cfg.kl * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pg_sum += float(pg.detach()) / max(n_pg, 1)
            kl_sum += float(kl)
            steps += 1
        dev = argmax_reward(model, tens["dev"], groups["dev"], reward["dev"])
        history.append({"epoch": epoch, "pg": pg_sum / steps, "kl": kl_sum / steps, "dev_argmax_reward": dev})
        log(f"epoch {epoch:3d} pg {pg_sum / steps:.4f} kl {kl_sum / steps:.4f} dev argmax reward {dev:.4f}")
        if dev > best + 1e-4:
            best, bad = dev, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    return best_state, history
