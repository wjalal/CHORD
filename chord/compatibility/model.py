"""Operation-conditioned pair MLP over frozen embeddings.

    concat([a, b, |a-b|, a*b, q, op_emb] (+ [ta, tb, |ta-tb|, ta*tb])) -> MLP -> logit

``a, b`` are chart pixel embeddings, ``q`` the question-text embedding, and the optional ``ta, tb``
embeddings of visible text transcribed from each chart's own pixels. Validity is order-invariant
in this taxonomy (roles are assigned by measure), so the logit averages both chart orders.
"""

from __future__ import annotations

import torch
from torch import nn

from chord.compatibility.labels import OPS


class PairMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, dropout: float = 0.1, op_dim: int = 16,
                 n_ops: int = len(OPS), text_dim: int = 0):
        super().__init__()
        self.config = {"dim": dim, "hidden": hidden, "dropout": dropout, "op_dim": op_dim,
                       "n_ops": n_ops, "text_dim": text_dim}
        self.text_dim = text_dim
        self.op = nn.Embedding(n_ops, op_dim)
        self.net = nn.Sequential(
            nn.Linear(5 * dim + op_dim + 4 * text_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _ordered(self, q, a, b, op, ta, tb):
        parts = [a, b, (a - b).abs(), a * b, q, self.op(op)]
        if self.text_dim:
            parts += [ta, tb, (ta - tb).abs(), ta * tb]
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)

    def forward(self, q, a, b, op, ta=None, tb=None):
        return 0.5 * (self._ordered(q, a, b, op, ta, tb) + self._ordered(q, b, a, op, tb, ta))
