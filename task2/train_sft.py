"""課題2: 評価用の足し算を除いた SFT データで SFT をやり直す。

学習手順・ハイパーパラメータは書籍 ch03/03_sft.py と同じ（SFTDataset のロジックを移植）。
実行: uv run python task2/train_sft.py --seed 0
"""
from __future__ import annotations

import argparse
import csv
import sys
from itertools import cycle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from cbexp.common import (MODEL_PATHS, environment_info, format_prompt, get_device, load_model,  # noqa: E402
                          load_tokenizer, make_run_dir, save_json, set_seed)
from cbexp.datasets import load_sft_data  # noqa: E402
from split import load_split  # noqa: E402


class SFTDataset(Dataset):
    """ch03/03_sft.py の SFTDataset と同じ（データをリストで受け取るように変更）。"""

    def __init__(self, data, tokenizer, context_len):
        self.tokenizer = tokenizer
        self.context_len = context_len
        self.samples = [self._create_sample(x["instruction"], x["response"]) for x in data]

    def _create_sample(self, instruction, response):
        prompt = format_prompt(instruction)
        response = f"{response}<|endoftext|>"
        prompt_ids = self.tokenizer.encode(prompt)
        response_ids = self.tokenizer.encode(response)
        ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        ids = ids[:-1]
        labels = labels[1:]
        pad_len = self.context_len - len(ids)
        if pad_len > 0:
            ids = ids + [0] * pad_len
            labels = labels + [-100] * pad_len
        elif pad_len < 0:
            ids = ids[:self.context_len]
            labels = labels[:self.context_len]
        return ids, labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids, labels = self.samples[idx]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def filter_sft_data(data, eval_pairs):
    """評価用の足し算（"a+b=" の指示）を SFT データから除く。"""
    drop = {f"{a}+{b}=" for a, b in eval_pairs}
    kept = [x for x in data if x["instruction"] not in drop]
    assert len(data) - len(kept) == len(drop), "評価用の問題が SFT データに見つからない"
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=500)
    ap.add_argument("--no-exclude", action="store_true", help="評価用を除かない（対照用）")
    args = ap.parse_args()

    hp = {"context_len": 256, "batch_size": 32, "learning_rate": 3e-4, "max_iters": args.max_iters,
          "seed": args.seed, "init_model": str(MODEL_PATHS["pretrain"]), "exclude_eval": not args.no_exclude}
    set_seed(args.seed)
    run_dir = make_run_dir("task2", f"sft_seed{args.seed}" + ("_full" if args.no_exclude else ""))
    device = get_device()
    tok = load_tokenizer()
    _, eval_pairs = load_split()
    data = load_sft_data()
    if not args.no_exclude:
        data = filter_sft_data(data, eval_pairs)
    hp["n_sft_items"] = len(data)
    save_json({"hparams": hp, "env": environment_info()}, run_dir / "config.json")

    dataset = SFTDataset(data, tok, hp["context_len"])
    loader = DataLoader(dataset, batch_size=hp["batch_size"], shuffle=True)
    model = load_model("pretrain", device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"])

    log = []
    it = cycle(loader)
    for i in tqdm(range(hp["max_iters"]), mininterval=5):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append({"iter": i, "loss": loss.item()})

    model.save(str(run_dir / "model_sft.pt"))
    with open(run_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iter", "loss"])
        w.writeheader()
        w.writerows(log)
    print(f"final loss {log[-1]['loss']:.4f}\n保存: {run_dir / 'model_sft.pt'}")
    print(f"RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
