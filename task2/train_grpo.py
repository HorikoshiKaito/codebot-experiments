"""課題2: 学習用の足し算だけで GRPO をやり直す。

アルゴリズム・ハイパーパラメータは書籍 ch03/09_grpo.py と同じ。変更点:
  - グループ生成をバッチ化（cbexp.common.generate_batch。サンプリング分布は同じ）
  - 生成の最大トークン数を 32 に制限（書籍は 1000）
  - 報酬関数を選べる（--reward last_number が書籍と同じ）
  - 学習中の評価を学習用・評価用の両方で行い、strict と last_number の両方で採点
実行: uv run python task2/train_grpo.py --sft-model <path> --seed 0 --reward last_number
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from itertools import cycle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from cbexp.common import (GPT, environment_info, format_prompt, generate_batch, get_device,  # noqa: E402
                          load_tokenizer, make_run_dir, save_json, set_seed, sha256_file)
from cbexp.metrics import SCORERS  # noqa: E402
from split import load_split  # noqa: E402

REWARDS = {k: (lambda f: (lambda gt, r: 1.0 if f(gt, r) else 0.0))(f) for k, f in SCORERS.items()}


class GRPODataset(Dataset):
    """ch03/09_grpo.py の GRPODataset と同じ。問題の組を引数で受け取るように変更。"""

    def __init__(self, tokenizer, pairs):
        self.tokenizer = tokenizer
        self.data = [(format_prompt(f"{i}+{j}="), i + j) for i, j in pairs]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def get_batch(self, prompts, responses, device):
        all_ids, all_masks = [], []
        for prompt, response in zip(prompts, responses):
            prompt_ids = self.tokenizer.encode(prompt)
            response_ids = self.tokenizer.encode(response)
            all_ids.append(prompt_ids + response_ids)
            all_masks.append([0] * len(prompt_ids) + [1] * len(response_ids))
        max_len = max(len(ids) for ids in all_ids)
        padded_ids = [ids + [0] * (max_len - len(ids)) for ids in all_ids]
        padded_masks = [m + [0] * (max_len - len(m)) for m in all_masks]
        ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        mask = torch.tensor(padded_masks, dtype=torch.float, device=device)
        return ids, mask


def generate_group(model, tokenizer, prompts, gts, group_size, reward_fn, temperature, max_new_tokens):
    """書籍の generate_group と同じ処理をバッチで行う（各プロンプトを group_size 回生成）。"""
    rep_prompts = [p for p in prompts for _ in range(group_size)]
    res = generate_batch(model, tokenizer, rep_prompts, max_new_tokens=max_new_tokens, temperature=temperature)
    all_prompts, all_responses, all_adv, info = [], [], [], []
    for k, (prompt, gt) in enumerate(zip(prompts, gts)):
        group = res[k * group_size:(k + 1) * group_size]
        responses = [g["response"] for g in group]
        rewards = torch.tensor([reward_fn(int(gt), r) for r in responses])
        advantages = rewards - rewards.mean()  # Dr. GRPO（書籍と同じ。標準偏差で割らない）
        for r, a, g, rw in zip(responses, advantages, group, rewards):
            all_prompts.append(prompt)
            all_responses.append(r)
            all_adv.append(a)
            info.append({"gt": int(gt), "response": r, "reward": float(rw), "hit_eos": g["hit_eos"],
                         "n_tokens": len(g["response_ids"]), "strict": SCORERS["strict"](int(gt), r)})
    return all_prompts, all_responses, torch.stack(all_adv), info


def compute_probs(model, ids):
    logits = model(ids)
    probs = F.softmax(logits[:, :-1, :], dim=-1)
    labels = ids[:, 1:]
    return torch.gather(probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def grpo_loss(model, old_model, ids, mask, advantages, epsilon=0.2):
    """書籍の grpo_loss と同じ。"""
    probs = compute_probs(model, ids)
    with torch.no_grad():
        old_probs = compute_probs(old_model, ids)
    ratio = probs / (old_probs + 1e-8)
    advantages = advantages.unsqueeze(-1)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
    mask = mask[:, 1:]
    token_objective = torch.min(unclipped, clipped) * mask
    return -token_objective.sum() / ids.size(0)


@torch.no_grad()
def evaluate_pairs(model, tok, pairs):
    prompts = [format_prompt(f"{a}+{b}=") for a, b in pairs]
    res = generate_batch(model, tok, prompts, max_new_tokens=32, temperature=0)
    out = {k: sum(f(a + b, r["response"]) for (a, b), r in zip(pairs, res)) / len(pairs) for k, f in SCORERS.items()}
    out["responses"] = {f"{a}+{b}": r["response"] for (a, b), r in zip(pairs, res)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", choices=list(REWARDS), default="last_number")
    ap.add_argument("--max-iters", type=int, default=500)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--train-on", choices=["train", "all81"], default="train",
                    help="all81 は書籍と同じ（評価用も学習に使う）対照条件")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    hp = {"learning_rate": 7e-6, "max_iters": args.max_iters, "n_update_per_generation": 2, "eval_interval": 10,
          "epsilon": 0.2, "group_size": args.group_size, "batch_size": 32, "temperature": args.temperature,
          "max_new_tokens": args.max_new_tokens, "reward": args.reward, "seed": args.seed,
          "sft_model": args.sft_model, "sft_model_sha256": sha256_file(args.sft_model), "train_on": args.train_on,
          "grad_clip": 1.0}
    set_seed(args.seed)
    torch.set_num_threads(4)  # 並列実行時の CPU スレッドの奪い合いを避ける（GPU で計算するので結果には影響しない）
    name = args.name or f"grpo_{args.reward}_seed{args.seed}"
    run_dir = make_run_dir("task2", name)
    save_json({"hparams": hp, "env": environment_info()}, run_dir / "config.json")

    device = get_device()
    tok = load_tokenizer()
    train_pairs, eval_pairs = load_split()
    if args.train_on == "all81":
        train_pairs = sorted(train_pairs + eval_pairs)
    reward_fn = REWARDS[args.reward]

    model = GPT.load_from(args.sft_model, device=device)
    model.train()
    old_model = GPT.load_from(args.sft_model, device=device)
    old_model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"])

    dataset = GRPODataset(tok, train_pairs)
    data_iter = cycle(DataLoader(dataset, batch_size=hp["batch_size"], shuffle=True))

    train_log, eval_log = [], []
    sample_f = open(run_dir / "train_samples.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    pbar = tqdm(range(hp["max_iters"]), mininterval=10)
    for i in pbar:
        if i % hp["eval_interval"] == 0:
            model.eval()
            tr = evaluate_pairs(model, tok, train_pairs)
            ev = evaluate_pairs(model, tok, eval_pairs)
            model.train()
            eval_log.append({"iter": i, **{f"train_{k}": tr[k] for k in SCORERS}, **{f"eval_{k}": ev[k] for k in SCORERS}})

        prompts, gts = next(data_iter)
        old_model.load_state_dict(model.state_dict())
        all_prompts, all_responses, all_adv, info = generate_group(
            old_model, tok, list(prompts), gts.tolist(), hp["group_size"], reward_fn, hp["temperature"],
            hp["max_new_tokens"])
        ids, mask = dataset.get_batch(all_prompts, all_responses, device)
        all_adv = all_adv.to(device)
        for _ in range(hp["n_update_per_generation"]):
            opt.zero_grad()
            loss = grpo_loss(model, old_model, ids, mask, all_adv, hp["epsilon"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp["grad_clip"])
            opt.step()

        n = len(info)
        rewards = [x["reward"] for x in info]
        G = hp["group_size"]
        zero_adv_groups = sum(len(set(rewards[k:k + G])) == 1 for k in range(0, n, G)) / (n // G)
        train_log.append({"iter": i, "loss": loss.item(), "mean_reward": sum(rewards) / n,
                          "sample_strict": sum(x["strict"] for x in info) / n,
                          "mean_tokens": sum(x["n_tokens"] for x in info) / n,
                          "eos_rate": sum(x["hit_eos"] for x in info) / n,
                          "zero_adv_group_frac": zero_adv_groups, "elapsed": time.time() - t0})
        if i % 25 == 0 or i == hp["max_iters"] - 1:
            for x in info:
                sample_f.write(json.dumps({"iter": i, **x}, ensure_ascii=False) + "\n")
        pbar.set_postfix(reward=f"{train_log[-1]['mean_reward']:.2f}",
                         tr=f"{eval_log[-1]['train_strict']:.2f}", ev=f"{eval_log[-1]['eval_strict']:.2f}")
    sample_f.close()

    model.eval()
    tr, ev = evaluate_pairs(model, tok, train_pairs), evaluate_pairs(model, tok, eval_pairs)
    eval_log.append({"iter": hp["max_iters"], **{f"train_{k}": tr[k] for k in SCORERS},
                     **{f"eval_{k}": ev[k] for k in SCORERS}})
    model.save(str(run_dir / "model_grpo.pt"))
    for fn, rows in (("train_log.csv", train_log), ("eval_log.csv", eval_log)):
        with open(run_dir / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    save_json({"final": eval_log[-1], "train_responses": tr["responses"], "eval_responses": ev["responses"],
               "elapsed_sec": time.time() - t0}, run_dir / "summary.json")
    print(f"final train_strict={tr['strict']:.3f} eval_strict={ev['strict']:.3f} "
          f"elapsed={time.time() - t0:.0f}s\nRUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
