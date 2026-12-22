"""課題2: 学習済みモデル（SFT直後・GRPO後）を学習用・評価用・範囲外の足し算で評価し、表と図にまとめる。

results/task2/ 以下の run dir（model_sft.pt / model_grpo.pt を含む）を自動で集める。
参考として配布モデル（81問すべてで学習済み）も同じ条件で評価する。
出力: results/task2/summary_<日時>/ {config.json, per_model.json, table.md, curves_*.png}
実行: uv run python task2/evaluate.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "task1"))
sys.path.insert(0, str(ROOT / "task2"))

import torch  # noqa: E402

from cbexp.common import (MODEL_PATHS, RESULTS_DIR, environment_info, load_model, load_tokenizer,  # noqa: E402
                          make_run_dir, save_json, set_seed)
from cbexp.datasets import addition_sets  # noqa: E402
from eval_models import eval_addition  # noqa: E402
from split import load_split  # noqa: E402

CFG = {"add_max_new_tokens": 32, "add_samples": 10, "sample_temperature": 1.0, "seed": 0}


def build_sets():
    tr, ev = load_split()
    trs = set(tr)
    mk = lambda pairs: [(f"{a}+{b}=", a + b, {"a": a, "b": b}) for a, b in pairs]  # noqa: E731
    ood = addition_sets()
    return {
        "train61": mk(tr),
        "eval20": mk(ev),
        "eval_swap_in_train": mk([(a, b) for a, b in ev if (b, a) in trs]),
        "eval_swap_not_in_train": mk([(a, b) for a, b in ev if (b, a) not in trs]),
        "ood_zero": ood["zero"],
        "ood_d2_d1": ood["d2_d1"],
        "ood_d2_d2": ood["d2_d2"],
    }


def discover_runs():
    runs = []
    for d in sorted((RESULTS_DIR / "task2").iterdir()):
        cfgp = d / "config.json"
        if not cfgp.exists():
            continue
        cfg = json.loads(cfgp.read_text())
        if "hparams" not in cfg:  # summary_* など学習以外の run dir
            continue
        hp = cfg["hparams"]
        if (d / "model_sft.pt").exists():
            label = "SFT直後" + ("" if hp.get("exclude_eval", True) else "(81問)")
            runs.append({"dir": d, "model": d / "model_sft.pt", "stage": "sft", "condition": label,
                         "seed": hp["seed"], "sft_seed": hp["seed"]})
        if (d / "model_grpo.pt").exists():
            sft_dir = Path(hp["sft_model"]).parent
            sft_seed = json.loads((sft_dir / "config.json").read_text())["hparams"]["seed"]
            cond = f"GRPO[{hp['reward']}]" + ("(81問で学習)" if hp.get("train_on") == "all81" else "")
            runs.append({"dir": d, "model": d / "model_grpo.pt", "stage": "grpo", "condition": cond,
                         "seed": hp["seed"], "sft_seed": sft_seed, "hparams": hp})
    return runs


def main():
    sets = build_sets()
    tok = load_tokenizer()
    out_dir = make_run_dir("task2", "summary")
    runs = discover_runs()
    runs += [{"dir": None, "model": MODEL_PATHS["sft"], "stage": "sft", "condition": "配布SFT(81問全部で学習)",
              "seed": None, "sft_seed": None},
             {"dir": None, "model": MODEL_PATHS["grpo"], "stage": "grpo", "condition": "配布GRPO(81問全部で学習)",
              "seed": None, "sft_seed": None}]
    save_json({"config": CFG, "sets": {k: len(v) for k, v in sets.items()}, "env": environment_info(),
               "runs": [{k: str(v) for k, v in r.items() if k != "hparams"} for r in runs]}, out_dir / "config.json")

    per_model = []
    samples = open(out_dir / "samples.jsonl", "w", encoding="utf-8")
    for r in runs:
        print("eval", r["condition"], r["seed"], r["model"], flush=True)
        m = load_model(str(r["model"]))
        res = {}
        for i, (name, items) in enumerate(sets.items()):
            set_seed(CFG["seed"])
            a, rows = eval_addition(m, tok, items, CFG, gen_seed=10_000 + i * 100)
            res[name] = {"greedy_strict": a["greedy"]["strict"], "greedy_last_number": a["greedy"]["last_number"],
                         "greedy_contains": a["greedy"]["contains"],
                         "sampled_strict_mean": a["sampled"]["strict"]["mean"],
                         "sampled_strict_std": a["sampled"]["strict"]["std"],
                         "sampled_last_number_mean": a["sampled"]["last_number"]["mean"]}
            for row in rows:
                if row["decode"] == "greedy" or row["decode"] == "sample0":
                    samples.write(json.dumps({"condition": r["condition"], "seed": r["seed"], "set": name, **row},
                                             ensure_ascii=False) + "\n")
        per_model.append({"condition": r["condition"], "stage": r["stage"], "seed": r["seed"],
                          "sft_seed": r["sft_seed"], "run_dir": str(r["dir"]), "results": res})
        del m
        torch.cuda.empty_cache()
    samples.close()
    save_json(per_model, out_dir / "per_model.json")
    (out_dir / "table.md").write_text(render(per_model, sets), encoding="utf-8")
    plot_curves(runs, out_dir)
    print(f"結果: {out_dir}")


def fmt(vals):
    vals = [100 * v for v in vals]
    if len(vals) == 1:
        return f"{vals[0]:.1f}"
    return f"{statistics.mean(vals):.1f}±{statistics.stdev(vals):.1f}"


def render(per_model, sets):
    groups = defaultdict(list)
    for p in per_model:
        key = p["condition"] if p["sft_seed"] in (0, None) else f"{p['condition']} (SFT seed {p['sft_seed']})"
        groups[key].append(p)
    cols = list(sets.keys())
    out = ["# 課題2 結果: GRPO の汎化\n\n",
           "貪欲生成（T=0）の正答率（%）, strict 採点。複数シードは 平均±標準偏差（標本）。"
           "各シードの値は下の表。\n\n",
           "| 条件 | n | " + " | ".join(f"{c} ({len(sets[c])}問)" for c in cols) + " |\n",
           "|---|---|" + "---|" * len(cols) + "\n"]
    for k, ps in groups.items():
        out.append(f"| {k} | {len(ps)} | " + " | ".join(fmt([p["results"][c]["greedy_strict"] for p in ps])
                                                      for c in cols) + " |\n")
    out.append("\n## 書籍と同じ last_number 採点（貪欲, %）\n\n")
    out.append("| 条件 | n | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols) + "\n")
    for k, ps in groups.items():
        out.append(f"| {k} | {len(ps)} | " + " | ".join(fmt([p["results"][c]["greedy_last_number"] for p in ps])
                                                      for c in cols) + " |\n")
    out.append("\n## T=1.0 サンプリング10回の平均正答率（strict, %）\n\n")
    out.append("| 条件 | n | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols) + "\n")
    for k, ps in groups.items():
        out.append(f"| {k} | {len(ps)} | " + " | ".join(fmt([p["results"][c]["sampled_strict_mean"] for p in ps])
                                                      for c in cols) + " |\n")
    out.append("\n## シードごとの値（貪欲, strict, %）: train61 / eval20\n\n| 条件 | seed | train61 | eval20 |\n|---|---|---|---|\n")
    for k, ps in groups.items():
        for p in sorted(ps, key=lambda p: (p["seed"] is None, p["seed"])):
            out.append(f"| {k} | {p['seed']} | {100 * p['results']['train61']['greedy_strict']:.1f} | "
                       f"{100 * p['results']['eval20']['greedy_strict']:.1f} |\n")
    return "".join(out)


def plot_curves(runs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_cond = defaultdict(list)
    for r in runs:
        if r["stage"] == "grpo" and r["dir"] is not None:
            cond = r["condition"].replace("(81問で学習)", " trained on all 81")  # 図のフォントに日本語がないため
            by_cond[cond + (f" sft{r['sft_seed']}" if r["sft_seed"] else "")].append(r)
    for cond, rs in by_cond.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for r in rs:
            with open(r["dir"] / "eval_log.csv") as f:
                rows = list(csv.DictReader(f))
            it = [int(x["iter"]) for x in rows]
            for ax, key in zip(axes, ("strict", "last_number")):
                ax.plot(it, [100 * float(x[f"train_{key}"]) for x in rows], "-", label=f"train61 seed{r['seed']}")
                ax.plot(it, [100 * float(x[f"eval_{key}"]) for x in rows], "--", label=f"eval20 seed{r['seed']}")
                ax.set_title(f"{cond}: {key} scoring")
                ax.set_xlabel("iteration")
                ax.grid(True, alpha=.3)
        axes[0].set_ylabel("greedy accuracy (%)")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        safe = "".join(c if c.isalnum() else "_" for c in cond)
        fig.savefig(out_dir / f"curves_{safe}.png", dpi=120)
        plt.close(fig)
    # 報酬と strict 正答率（サンプル）の推移: specification gaming の確認用
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for r in runs:
        if r["stage"] != "grpo" or r["dir"] is None or r["sft_seed"] != 0 or "81" in r["condition"]:
            continue
        with open(r["dir"] / "train_log.csv") as f:
            rows = list(csv.DictReader(f))
        it = [int(x["iter"]) for x in rows]
        sm = lambda v, w=20: [statistics.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]  # noqa: E731
        lab = f"{r['hparams']['reward']} s{r['seed']}"
        axes[0].plot(it, sm([float(x["mean_reward"]) for x in rows]), label=lab)
        axes[1].plot(it, sm([float(x["sample_strict"]) for x in rows]), label=lab)
        axes[2].plot(it, sm([float(x["mean_tokens"]) for x in rows]), label=lab)
    for ax, t in zip(axes, ("mean reward (train samples)", "strict-correct rate (train samples)",
                            "mean response length (tokens)")):
        ax.set_title(t + ", moving avg 20")
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=.3)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "reward_vs_strict.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
