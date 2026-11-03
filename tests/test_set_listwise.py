"""Stage B listwise objective and caption dropout (set_model.listwise_loss, _question_batches)."""

import math

import torch

from chord.compatibility.set_model import _question_batches, listwise_loss


def test_listwise_loss_matches_per_question_softmax():
    logit = torch.tensor([2.0, 0.5, -1.0, 0.3, 1.2, -0.4, 3.0])
    y = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    g = torch.tensor([0, 0, 0, 1, 1, 2, 2])  # question 2 has no positive: skipped
    want = []
    for q in (0, 1):
        s, lab = logit[g == q], y[g == q]
        want.append(-math.log(float(torch.exp(s[lab > 0]).sum() / torch.exp(s).sum())))
    assert abs(float(listwise_loss(logit, y, g)) - sum(want) / 2) < 1e-6


def test_listwise_loss_is_stable_and_skips_degenerate_questions():
    logit = torch.tensor([300.0, -300.0, 5.0, 4.0], requires_grad=True)
    y = torch.tensor([0.0, 1.0, 1.0, 1.0])
    g = torch.tensor([0, 0, 1, 1])  # question 1 is all-positive: skipped
    loss = listwise_loss(logit, y, g)
    assert abs(float(loss) - 600.0) < 1e-3
    loss.backward()
    assert torch.isfinite(logit.grad).all() and float(logit.grad[2]) == 0.0
    assert float(listwise_loss(torch.zeros(2), torch.ones(2), torch.tensor([0, 0]))) == 0.0


def test_question_batches_cover_every_row_once_with_whole_questions():
    groups = [torch.arange(0, 3), torch.arange(3, 4), torch.arange(4, 10), torch.arange(10, 12)]
    batches = _question_batches(groups, 4, torch.Generator().manual_seed(0))
    rows = torch.cat([i for i, _ in batches]).tolist()
    assert sorted(rows) == list(range(12))
    owner = {r: qi for qi, gr in enumerate(groups) for r in gr.tolist()}
    for idx, g in batches:
        for a in range(len(idx)):  # rows share a local id iff they belong to the same question
            for b in range(len(idx)):
                assert (g[a] == g[b]) == (owner[int(idx[a])] == owner[int(idx[b])])


def test_grpo_moves_the_policy_toward_high_reward_sets():
    import copy

    import numpy as np

    from chord.compatibility.set_model import SetTransformer
    from chord.compatibility.set_rl import SetRLConfig, argmax_reward, train_set_rl

    torch.manual_seed(0)
    n_q, per_q, dim = 24, 6, 8
    n = n_q * per_q
    x = torch.randn(n, 3, dim)
    good = torch.zeros(n)
    good[::per_q] = 1.0  # one rewarded candidate per question, marked by a feature direction
    x[:, :, 0] += 3.0 * good[:, None]
    tens = (torch.randn(n, dim), x, torch.zeros(n, 3, 0), torch.zeros(n, 3, dtype=torch.bool),
            torch.zeros(n, dtype=torch.long), good)
    rows = [{"question_id": f"q{i // per_q:03d}", "charts": ["a", "b"]} for i in range(n)]
    model = SetTransformer(dim, d_model=16, layers=1)
    ref = copy.deepcopy(model)
    reward = good.numpy().astype(np.float32)
    groups = [np.arange(i, i + per_q) for i in range(0, n, per_q)]
    before = argmax_reward(model, tens, groups, reward)
    cfg = SetRLConfig(group=8, questions_per_step=8, lr=3e-3, kl=0.0, max_epochs=15, patience=15)
    state, hist = train_set_rl(model, ref, {"train": tens, "dev": tens}, {"train": rows, "dev": rows},
                               {"train": reward, "dev": reward}, cfg, "cpu", log=lambda *_: None)
    model.load_state_dict(state)
    assert argmax_reward(model, tens, groups, reward) > max(before, 0.8)
    assert len(hist) >= 2
