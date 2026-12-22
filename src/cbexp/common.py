"""共通ユーティリティ: パス解決、モデル読込、シード固定、実行環境の記録、バッチ生成。

公式リポジトリ (oreilly-japan/deep-learning-from-scratch-6) の codebot パッケージを
そのまま import して使う。モデル定義・トークナイザには手を加えない。
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DLFS6_DIR = Path(os.environ.get("DLFS6_DIR", ROOT / "external" / "dlfs6"))
CODEBOT_DIR = DLFS6_DIR / "codebot"
if str(DLFS6_DIR) not in sys.path:
    sys.path.insert(0, str(DLFS6_DIR))

from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402

TOKENIZER_PATH = CODEBOT_DIR / "merge_rules.pkl"
MODEL_PATHS = {
    "pretrain": CODEBOT_DIR / "model_pretrain.pt",
    "sft": CODEBOT_DIR / "model_sft.pt",
    "grpo": CODEBOT_DIR / "model_grpo.pt",
}
SFT_DATA_PATH = CODEBOT_DIR / "tiny_codes_sft.json"
PRETRAIN_TEXT_PATH = CODEBOT_DIR / "tiny_codes.txt"
PRETRAIN_BIN_PATH = CODEBOT_DIR / "tiny_codes.bin"
RESULTS_DIR = ROOT / "results"


def format_prompt(instruction: str) -> str:
    """SFT / GRPO と同じプロンプト形式（ch03/03_sft.py, ch03/09_grpo.py と同一）。"""
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_tokenizer(cache: bool = True) -> BPETokenizer:
    """トークナイザを読み込む。cache=True ではエンコード結果をメモ化する。

    書籍の BPETokenizer.encode は純 Python で全マージ規則を順に適用するため遅い
    （GRPO では毎 iter 数百回呼ばれる）。同じ文字列には同じ結果を返す純関数なので、
    メモ化しても結果は変わらない（tests で一致を確認）。
    """
    tok = BPETokenizer.load_from(str(TOKENIZER_PATH))
    if cache:
        from functools import lru_cache
        raw = tok.encode

        @lru_cache(maxsize=200_000)
        def _enc(text):
            return tuple(raw(text))

        tok.encode = lambda input_text, show_progress=False: list(_enc(input_text))
    return tok


def load_model(name_or_path: str, device=None) -> GPT:
    device = device or get_device()
    path = MODEL_PATHS.get(name_or_path, name_or_path)
    model = GPT.load_from(str(path), device=device)
    model.eval()
    return model


def _git(args, cwd):
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info() -> dict:
    """実行環境・コミットを記録する（再現性のため全実行の config.json に保存）。"""
    info = {
        "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "experiment_repo_commit": _git(["rev-parse", "HEAD"], ROOT),
        "experiment_repo_dirty": bool(_git(["status", "--porcelain"], ROOT)),
        "dlfs6_commit": _git(["rev-parse", "HEAD"], DLFS6_DIR),
        "argv": sys.argv,
    }
    return info


def make_run_dir(task: str, name: str) -> Path:
    """実行ごとに別ディレクトリへ出力する（共通ルール）。"""
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = RESULTS_DIR / task / f"{stamp}_{name}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def save_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens=64, temperature=0.0,
                   generator: torch.Generator | None = None, batch_size: int = 256):
    """複数プロンプトをまとめて生成する。

    codebot/utils.py の generate() と同じ手順（文脈長を超えたら末尾を使う、
    温度0は argmax、終了トークンで停止）を、トークン長が同じプロンプトごとに
    バッチ化して実行する。パディングを使わないので、位置埋め込みも逐次版と一致する。

    Returns: list of dict {"response": str, "response_ids": list[int], "hit_eos": bool}
             （入力 prompts と同じ順序）
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    eos = tokenizer.end_token_id

    encoded = [tokenizer.encode(p) for p in prompts]
    buckets: dict[int, list[int]] = {}
    for idx, ids in enumerate(encoded):
        buckets.setdefault(len(ids), []).append(idx)

    results = [None] * len(prompts)
    for _, idxs in sorted(buckets.items()):
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            ids = torch.tensor([encoded[i] for i in chunk], dtype=torch.long, device=device)
            B = ids.size(0)
            out = [[] for _ in range(B)]
            done = [False] * B
            hit_eos = [False] * B
            for _ in range(max_new_tokens):
                ctx = ids[:, -model.max_context_len:]
                logits = model(ctx)[:, -1, :].float()
                if temperature == 0:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
                nid = next_id.squeeze(1).tolist()
                for b in range(B):
                    if done[b]:
                        continue
                    if nid[b] == eos:
                        hit_eos[b] = True
                        done[b] = True
                    else:
                        out[b].append(nid[b])
                if all(done):
                    break
                ids = torch.cat([ids, next_id], dim=1)
            for b, i in enumerate(chunk):
                results[i] = {
                    "response": tokenizer.decode(out[b]),
                    "response_ids": out[b],
                    "hit_eos": hit_eos[b],
                }
    if was_training:
        model.train()
    return results
