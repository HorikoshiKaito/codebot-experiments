"""評価・学習に使う問題セット。乱数はすべて固定シードの random.Random で生成する。"""
from __future__ import annotations

import json
import random
import re

from .common import PRETRAIN_TEXT_PATH, ROOT, SFT_DATA_PATH
from .metrics import check_syntax

TASK1_DATA = ROOT / "task1" / "data"
ADD_RE = re.compile(r"^(\d+)\+(\d+)=$")


# ---------------------------------------------------------------- 足し算
def in81():
    """学習データ内: 1+1〜9+9 の81問（SFTデータ・GRPOデータに全て含まれる）。"""
    return [(a, b) for a in range(1, 10) for b in range(1, 10)]


def addition_sets(seed: int = 1234) -> dict:
    """足し算の評価セット。値は [(instruction, gt, meta), ...]。

    in81          : 学習データ内（1+1〜9+9）
    zero          : 0 を含む1桁（0+0〜0+9, 1+0〜9+0）— 範囲外だが桁数は同じ
    d2_d1         : 2桁+1桁 / 1桁+2桁（60問）
    d2_d2         : 2桁+2桁（60問）
    d3_d3         : 3桁+3桁（40問）
    in81_spaced   : 81問と同じ数の組だが "a + b =" と空白を入れた書式（書式の範囲外）
    """
    rng = random.Random(seed)
    fmt = lambda a, b: f"{a}+{b}="  # noqa: E731
    sets = {}
    sets["in81"] = [(fmt(a, b), a + b, {"a": a, "b": b}) for a, b in in81()]
    zero = [(0, b) for b in range(10)] + [(a, 0) for a in range(1, 10)]
    sets["zero"] = [(fmt(a, b), a + b, {"a": a, "b": b}) for a, b in zero]

    d2d1 = set()
    while len(d2d1) < 60:
        a, b = rng.randint(10, 99), rng.randint(1, 9)
        d2d1.add((a, b) if len(d2d1) % 2 == 0 else (b, a))
    sets["d2_d1"] = [(fmt(a, b), a + b, {"a": a, "b": b}) for a, b in sorted(d2d1)]

    d2d2 = set()
    while len(d2d2) < 60:
        d2d2.add((rng.randint(10, 99), rng.randint(10, 99)))
    sets["d2_d2"] = [(fmt(a, b), a + b, {"a": a, "b": b}) for a, b in sorted(d2d2)]

    d3 = set()
    while len(d3) < 40:
        d3.add((rng.randint(100, 999), rng.randint(100, 999)))
    sets["d3_d3"] = [(fmt(a, b), a + b, {"a": a, "b": b}) for a, b in sorted(d3)]

    sets["in81_spaced"] = [(f"{a} + {b} =", a + b, {"a": a, "b": b}) for a, b in in81()]
    return sets


# ---------------------------------------------------------------- SFT データ
def load_sft_data():
    with open(SFT_DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def categorize_sft(item) -> str:
    """SFTデータの分類: addition / code / chat。"""
    if ADD_RE.match(item["instruction"]):
        return "addition"
    c = check_syntax(item["response"])
    return "code" if c["syntax_ok"] and c["code_like"] else "chat"


def sft_by_category():
    out = {"addition": [], "code": [], "chat": []}
    for item in load_sft_data():
        out[categorize_sft(item)].append(item)
    return out


# ---------------------------------------------------------------- コード
def load_tinycodes_documents():
    with open(PRETRAIN_TEXT_PATH, encoding="utf-8") as f:
        text = f.read()
    return [d.strip("\n") for d in text.split("<|endoftext|>") if d.strip()]


def sample_tinycodes(n: int, seed: int = 0):
    docs = load_tinycodes_documents()
    rng = random.Random(seed)
    return rng.sample(docs, n)


def load_ood_code():
    """TinyCodes にないコード（task1/data/ood_code.json）。near: TinyCodes風の題材違い、far: 文体も異なる。"""
    with open(TASK1_DATA / "ood_code.json", encoding="utf-8") as f:
        return json.load(f)


def load_ood_instructions():
    """SFTデータにないコード生成指示と参照解答（task1/data/ood_instructions.json）。"""
    with open(TASK1_DATA / "ood_instructions.json", encoding="utf-8") as f:
        return json.load(f)


def first_line(doc: str) -> str:
    return doc.split("\n", 1)[0] + "\n"
