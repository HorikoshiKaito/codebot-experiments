import pytest
import torch

from cbexp import datasets as D
from cbexp.common import MODEL_PATHS, PRETRAIN_TEXT_PATH, format_prompt, generate_batch, load_model, load_tokenizer

needs_models = pytest.mark.skipif(not MODEL_PATHS["sft"].exists(), reason="配布モデル未ダウンロード")


# ------------------------------------------------------------- 生成
@pytest.fixture(scope="module")
def sft():
    return load_model("sft"), load_tokenizer()


@needs_models
def test_batched_greedy_equals_book_generate(sft):
    """バッチ生成（貪欲）が書籍の codebot/utils.generate と同じ結果になる。"""
    from codebot.utils import generate
    m, tok = sft
    prompts = [format_prompt(f"{a}+{b}=") for a in (1, 5, 9) for b in (2, 8)]
    prompts += [format_prompt("show hi"), format_prompt("12+34="), "def ", "x = 1\n"]
    ref = [generate(m, tok, p, max_new_tokens=32, temperature=0)[len(p):] for p in prompts]
    out = generate_batch(m, tok, prompts, max_new_tokens=32, temperature=0)
    assert [o["response"] for o in out] == ref


@needs_models
def test_sampling_is_reproducible_with_seed(sft):
    m, tok = sft
    prompts = [format_prompt(f"{a}+{b}=") for a in range(1, 10) for b in range(1, 4)]
    dev = next(m.parameters()).device

    def run(seed):
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        return [o["response"] for o in generate_batch(m, tok, prompts, 16, 1.0, generator=g)]
    assert run(7) == run(7)


@needs_models
def test_generate_batch_preserves_order(sft):
    m, tok = sft
    # トークン長の異なるプロンプトを混ぜても入力順で返る
    prompts = [format_prompt("123+456="), format_prompt("1+1="), format_prompt("show hi")]
    out = generate_batch(m, tok, prompts, 16, 0)
    single = [generate_batch(m, tok, [p], 16, 0)[0]["response"] for p in prompts]
    assert [o["response"] for o in out] == single


# ------------------------------------------------------------- データ
def test_addition_sets():
    s = D.addition_sets()
    in81 = {(m["a"], m["b"]) for _, _, m in s["in81"]}
    assert len(in81) == 81
    for k in ("zero", "d2_d1", "d2_d2", "d3_d3"):
        pairs = [(m["a"], m["b"]) for _, _, m in s[k]]
        assert len(pairs) == len(set(pairs))
        assert not (set(pairs) & in81), f"{k} が学習データ内の問題を含む"
        for inst, gt, m in s[k]:
            assert gt == m["a"] + m["b"] and inst == f"{m['a']}+{m['b']}="
    assert all(max(m["a"], m["b"]) >= 10 and min(m["a"], m["b"]) < 10 for _, _, m in s["d2_d1"])
    assert s == D.addition_sets()  # 決定的


def test_sft_categories():
    c = D.sft_by_category()
    assert len(c["addition"]) == 81
    assert {x["instruction"] for x in c["addition"]} == {f"{a}+{b}=" for a, b in D.in81()}
    assert all(x["response"] == str(eval(x["instruction"][:-1])) for x in c["addition"])  # noqa: S307


def test_ood_code_not_in_tinycodes():
    corpus = PRETRAIN_TEXT_PATH.read_text(encoding="utf-8")
    ood = D.load_ood_code()
    for s in ood["near"] + ood["far"]:
        assert s not in corpus
        assert D.check_syntax(s)["syntax_ok"]


def test_ood_instructions_not_in_sft():
    insts = {x["instruction"].lower() for x in D.load_sft_data()}
    for x in D.load_ood_instructions():
        assert x["instruction"].lower() not in insts
        assert D.check_syntax(x["response"])["code_like"]


def test_cached_tokenizer_matches_raw():
    raw, cached = load_tokenizer(cache=False), load_tokenizer(cache=True)
    texts = [format_prompt("1+2="), "print('hi')<|endoftext|>", "12 13", "", format_prompt("1+2=")]
    for t in texts:
        a, b = raw.encode(t), cached.encode(t)
        assert a == b
        b.append(-1)  # 返り値を変更してもキャッシュは壊れない
        assert cached.encode(t) == a
