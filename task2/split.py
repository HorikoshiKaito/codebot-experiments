"""課題2: 足し算81問を学習用と評価用に分割する。

分け方: 繰り上がりの有無で層化したランダム分割（評価用 20問 ≈ 25%）。
  - 繰り上がりなし (a+b<10) 36問 → 評価用 9問
  - 繰り上がりあり (a+b>=10) 45問 → 評価用 11問
理由:
  - 「学習に使っていない問題」への効果を見るのが目的なので、同じ分布（1桁+1桁）から
    見たことのない組み合わせを取り出す（内挿的な汎化）。桁数の違う問題は別途 OOD として測る。
  - 繰り上がりの有無で難しさが大きく変わる（SFTモデルの誤答は繰り上がりに集中しやすい）ので、
    学習用・評価用で難しさの分布を揃えるために層化する。
  - 交換法則の相手（a+b に対する b+a）が学習用に入っているかは制約せず、事後に分けて分析する。
実行: uv run python task2/split.py  → task2/data/split.json
"""
import json
import random
from pathlib import Path

SEED = 2026
N_EVAL_NO_CARRY = 9
N_EVAL_CARRY = 11
OUT = Path(__file__).resolve().parent / "data" / "split.json"


def make_split(seed=SEED):
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    no_carry = [p for p in pairs if sum(p) < 10]
    carry = [p for p in pairs if sum(p) >= 10]
    rng = random.Random(seed)
    ev = sorted(rng.sample(no_carry, N_EVAL_NO_CARRY) + rng.sample(carry, N_EVAL_CARRY))
    tr = sorted(p for p in pairs if p not in ev)
    return {"seed": seed, "method": "stratified random by carry (a+b>=10)",
            "train": [list(p) for p in tr], "eval": [list(p) for p in ev]}


def load_split(path=OUT):
    with open(path) as f:
        s = json.load(f)
    return [tuple(p) for p in s["train"]], [tuple(p) for p in s["eval"]]


if __name__ == "__main__":
    s = make_split()
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(s, f, indent=1)
    ev = {tuple(p) for p in s["eval"]}
    tr = {tuple(p) for p in s["train"]}
    swapped_in_train = sum((b, a) in tr for a, b in ev)
    print(f"train={len(tr)} eval={len(ev)}; 評価用のうち交換相手(b+a)が学習用にある: {swapped_in_train}")
    print("eval:", " ".join(f"{a}+{b}" for a, b in sorted(ev)))
