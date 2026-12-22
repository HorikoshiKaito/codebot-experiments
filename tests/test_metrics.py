import math

import pytest
import torch
import torch.nn.functional as F

from cbexp.common import GPT, format_prompt, load_tokenizer
from cbexp.metrics import (check_syntax, extract_last_int, lm_loss_on_documents, score_contains,
                           score_last_number, score_strict, sft_loss)


# ------------------------------------------------------------- 採点
@pytest.mark.parametrize("resp,expected", [("12", 12), ("1+2=3", 3), ("abc", None), ("-5", -5), ("3 4 5", 5)])
def test_extract_last_int(resp, expected):
    assert extract_last_int(resp) == expected


def test_score_strict():
    assert score_strict(12, "12")
    assert score_strict(12, " 12\n")
    assert not score_strict(12, "12 13")
    assert not score_strict(12, "The answer is 12")
    assert not score_strict(12, "120")
    assert not score_strict(12, "")


def test_score_last_number_matches_book_rule():
    # 書籍の calculate_reward: 最後の整数が正解なら 1
    assert score_last_number(12, "The answer is 12")
    assert score_last_number(12, "11 12")
    assert not score_last_number(12, "12 13")
    assert not score_last_number(12, "no number")


def test_score_contains_is_most_lenient():
    assert score_contains(12, "10 11 12 13")
    assert not score_contains(12, "120")  # 部分文字列ではなく整数単位
    for gt, r in [(3, "3"), (3, "x 3"), (3, "3 4"), (3, "4")]:
        # strict ⊆ last_number ⊆ contains
        assert score_strict(gt, r) <= score_last_number(gt, r) <= score_contains(gt, r)


# ------------------------------------------------------------- 構文チェック
def test_check_syntax_valid_code():
    assert check_syntax("x = 1\nprint(x)") == {"syntax_ok": True, "code_like": True}


def test_check_syntax_invalid_code():
    assert check_syntax("print('it's')")["syntax_ok"] is False
    assert check_syntax("def f(:\n  pass")["syntax_ok"] is False
    assert check_syntax("for i in range(3):\n")["syntax_ok"] is False  # 途中で切れたコード


def test_check_syntax_english_word_is_not_code_like():
    r = check_syntax("Hello")
    assert r["syntax_ok"] is True and r["code_like"] is False
    assert check_syntax("Hello. What can I help you with?")["syntax_ok"] is False


def test_check_syntax_does_not_execute():
    # 実行されれば例外になるコードでも、構文が正しければ OK（ast.parse は実行しない）
    assert check_syntax("raise SystemExit(1)")["syntax_ok"] is True
    assert check_syntax("1/0")["syntax_ok"] is True


# ------------------------------------------------------------- 損失
@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    tok = load_tokenizer()
    m = GPT(vocab_size=tok.vocab_size, max_context_len=64, embed_dim=32, n_head=2, n_layer=1,
            ff_dim=64, dropout_rate=0.1)
    m.eval()
    return m, tok


def test_lm_loss_matches_manual(tiny_model):
    m, tok = tiny_model
    doc = "x = 1\nprint(x)"
    ids = [tok.end_token_id] + tok.encode(doc) + [tok.end_token_id]
    with torch.no_grad():
        logits = m(torch.tensor([ids[:-1]]))
        manual = F.cross_entropy(logits[0], torch.tensor(ids[1:])).item()
    v, n = lm_loss_on_documents(m, tok, [doc])
    assert n == len(ids) - 1
    assert math.isclose(v, manual, rel_tol=1e-5)


def test_lm_loss_is_token_weighted(tiny_model):
    m, tok = tiny_model
    d1, d2 = "a = 1", "for i in range(10):\n    print(i * i)"
    v1, n1 = lm_loss_on_documents(m, tok, [d1])
    v2, n2 = lm_loss_on_documents(m, tok, [d2])
    v, n = lm_loss_on_documents(m, tok, [d1, d2])
    assert n == n1 + n2
    assert math.isclose(v, (v1 * n1 + v2 * n2) / n, rel_tol=1e-5)


def test_sft_loss_masks_prompt(tiny_model):
    m, tok = tiny_model
    inst, resp = "show hi", "print('hi')"
    p_ids = tok.encode(format_prompt(inst))
    r_ids = tok.encode(resp + "<|endoftext|>")
    ids = p_ids + r_ids
    with torch.no_grad():
        logits = m(torch.tensor([ids[:-1]]))[0]
    # 応答トークン（+終了トークン）だけを予測対象にする
    pred = logits[len(p_ids) - 1:]
    manual = F.cross_entropy(pred, torch.tensor(r_ids)).item()
    v, n = sft_loss(m, tok, [(inst, resp)], format_prompt)
    assert n == len(r_ids)
    assert math.isclose(v, manual, rel_tol=1e-5)


def test_uniform_model_loss_is_log_vocab(tiny_model):
    _, tok = tiny_model
    m = GPT(vocab_size=tok.vocab_size, max_context_len=64, embed_dim=32, n_head=2, n_layer=1,
            ff_dim=64, dropout_rate=0.0)
    with torch.no_grad():
        m.unembed.weight.zero_()
        m.unembed.bias.zero_()
    m.eval()
    v, _ = lm_loss_on_documents(m, tok, ["x = 1"])
    assert math.isclose(v, math.log(tok.vocab_size), rel_tol=1e-5)
