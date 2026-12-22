import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task2"))

from split import load_split, make_split  # noqa: E402
from train_grpo import REWARDS, GRPODataset, grpo_loss  # noqa: E402
from train_sft import filter_sft_data  # noqa: E402

from cbexp.common import GPT, load_tokenizer  # noqa: E402
from cbexp.datasets import load_sft_data  # noqa: E402


def test_split_is_partition_and_stratified():
    tr, ev = load_split()
    assert len(tr) == 61 and len(ev) == 20
    assert not set(tr) & set(ev)
    assert set(tr) | set(ev) == {(a, b) for a in range(1, 10) for b in range(1, 10)}
    assert sum(a + b >= 10 for a, b in ev) == 11
    # ファイルと生成関数が一致（再現できる）
    s = make_split()
    assert [tuple(p) for p in s["eval"]] == ev


def test_filter_sft_removes_only_eval_additions():
    _, ev = load_split()
    data = load_sft_data()
    kept = filter_sft_data(data, ev)
    assert len(kept) == len(data) - 20
    kept_inst = {x["instruction"] for x in kept}
    for a, b in ev:
        assert f"{a}+{b}=" not in kept_inst
    assert sum(1 for x in kept if x["instruction"].endswith("=") and "+" in x["instruction"]) == 61


def test_rewards():
    assert REWARDS["last_number"](5, "2+3=5") == 1.0
    assert REWARDS["strict"](5, "2+3=5") == 0.0
    assert REWARDS["contains"](5, "4 5 6") == 1.0
    assert REWARDS["last_number"](5, "4 5 6") == 0.0


def test_get_batch_masks_only_response():
    tok = load_tokenizer()
    ds = GRPODataset(tok, [(1, 2)])
    prompt = ds.data[0][0]
    ids, mask = ds.get_batch([prompt, prompt], ["3", "33 4"], "cpu")
    n_p = len(tok.encode(prompt))
    assert mask[:, :n_p].sum() == 0
    assert mask[0].sum() == len(tok.encode("3"))
    assert mask[1].sum() == len(tok.encode("33 4"))
    assert ds.data[0][1] == 3


def test_grpo_loss_at_old_policy():
    """model == old_model のとき比は1なので、損失 = -Σ(A·mask)/N。正のアドバンテージの系列の確率が上がる向きに勾配が出る。"""
    torch.manual_seed(0)
    tok = load_tokenizer()
    m = GPT(tok.vocab_size, 32, 16, 2, 1, 32, 0.0)
    old = GPT(tok.vocab_size, 32, 16, 2, 1, 32, 0.0)
    old.load_state_dict(m.state_dict())
    ids = torch.randint(0, 100, (2, 6))
    mask = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0]], dtype=torch.float)
    adv = torch.tensor([0.5, -0.5])
    loss = grpo_loss(m, old, ids, mask, adv)
    expected = -(0.5 * 3 + (-0.5) * 2) / 2
    assert abs(loss.item() - expected) < 1e-5

    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    from train_grpo import compute_probs
    with torch.no_grad():
        before = (torch.log(compute_probs(m, ids)) * mask[:, 1:]).sum(1)
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        after = (torch.log(compute_probs(m, ids)) * mask[:, 1:]).sum(1)
    assert after[0] > before[0]  # A>0 の系列は確率が上がる
    assert after[1] < before[1]  # A<0 の系列は確率が下がる
