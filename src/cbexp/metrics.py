"""評価指標: 足し算の採点、構文チェック、損失。"""
from __future__ import annotations

import ast
import re
import warnings

import torch
import torch.nn.functional as F

_INT_RE = re.compile(r"-?\d+")


# ---------------------------------------------------------------- 足し算の採点
def extract_last_int(text: str):
    """応答中の最後の整数（書籍 ch03/09_grpo.py の calculate_reward と同じ抽出規則）。"""
    m = _INT_RE.findall(text)
    return int(m[-1]) if m else None


def score_strict(gt: int, response: str) -> bool:
    """厳密採点: 応答の前後空白を除いた文字列が正解の整数表記と完全一致。"""
    return response.strip() == str(gt)


def score_last_number(gt: int, response: str) -> bool:
    """書籍と同じ緩い採点: 応答中の最後の整数が正解なら正解。"""
    return extract_last_int(response) == gt


def score_contains(gt: int, response: str) -> bool:
    """さらに緩い採点: 応答中のどこかに正解の整数が現れれば正解（悪用されやすい）。"""
    return gt in [int(x) for x in _INT_RE.findall(response)]


SCORERS = {"strict": score_strict, "last_number": score_last_number, "contains": score_contains}


# ---------------------------------------------------------------- 構文チェック
_TRIVIAL_NODES = (ast.Module, ast.Expr, ast.Name, ast.Constant, ast.Load)


def check_syntax(code: str) -> dict:
    """ast.parse で構文の正しさを判定する（コードは実行しない）。

    syntax_ok : ast.parse が成功したか
    code_like : 名前や定数だけの式（例: 英文の1単語 "Hello"）ではなく、
                代入・呼び出し・import・関数定義などの構文要素を含むか
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # invalid escape sequence 等の警告は無視
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return {"syntax_ok": False, "code_like": False}
    code_like = any(not isinstance(n, _TRIVIAL_NODES) for n in ast.walk(tree))
    return {"syntax_ok": True, "code_like": code_like}


# ---------------------------------------------------------------- 損失
@torch.no_grad()
def lm_loss_on_documents(model, tokenizer, documents, max_len=None):
    """各文書を <|endoftext|> の直後から始まるものとして、文書内トークンの平均交差エントロピーを返す。

    事前学習コーパスでは文書が <|endoftext|> で区切られているため、文書頭に終了トークンを置き、
    文書本体 + 終了トークンを予測対象にする。文脈長を超える部分は切り詰める。
    Returns (トークン平均損失, 総トークン数)
    """
    device = next(model.parameters()).device
    model.eval()
    max_len = max_len or model.max_context_len
    eos = tokenizer.end_token_id
    total, n_tok = 0.0, 0
    for doc in documents:
        ids = [eos] + tokenizer.encode(doc) + [eos]
        ids = ids[: max_len + 1]
        x = torch.tensor([ids[:-1]], device=device)
        y = torch.tensor([ids[1:]], device=device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), reduction="sum")
        total += loss.item()
        n_tok += y.numel()
    return total / n_tok, n_tok


@torch.no_grad()
def sft_loss(model, tokenizer, pairs, prompt_fn, max_len=None):
    """SFT と同じ形式（プロンプト部分はマスク）で、応答トークン + 終了トークンの平均交差エントロピー。

    pairs: [(instruction, response), ...]
    ch03/03_sft.py の SFTDataset._create_sample と同じ系列の作り方。
    """
    device = next(model.parameters()).device
    model.eval()
    max_len = max_len or model.max_context_len
    total, n_tok = 0.0, 0
    for inst, resp in pairs:
        p_ids = tokenizer.encode(prompt_fn(inst))
        r_ids = tokenizer.encode(f"{resp}<|endoftext|>")
        ids = p_ids + r_ids
        labels = [-100] * len(p_ids) + r_ids
        ids, labels = ids[:-1][:max_len], labels[1:][:max_len]
        x = torch.tensor([ids], device=device)
        y = torch.tensor([labels], device=device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1),
                               ignore_index=-100, reduction="sum")
        n = int((y != -100).sum())
        total += loss.item()
        n_tok += n
    return total / max(n_tok, 1), n_tok
