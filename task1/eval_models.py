"""課題1: CodeBot の配布モデル3つ（事前学習・SFT・GRPO）を同じ条件で評価する。

出力: results/task1/<日時>_<name>/
    config.json   評価条件・シード・コミット・実行環境
    metrics.json  すべての指標
    samples.jsonl 生成サンプル（全問）
    table.md      結果の表

実行例:
    uv run python task1/eval_models.py                      # 3モデル全部
    uv run python task1/eval_models.py --models sft --quick # 動作確認
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from cbexp import datasets as D  # noqa: E402
from cbexp.common import (MODEL_PATHS, environment_info, format_prompt, generate_batch,  # noqa: E402
                          load_model, load_tokenizer, make_run_dir, save_json, set_seed, sha256_file)
from cbexp.metrics import SCORERS, check_syntax, lm_loss_on_documents, sft_loss  # noqa: E402


def eval_addition(model, tok, items, cfg, gen_seed):
    """足し算: 貪欲生成（T=0）1回 + サンプリング（T=cfg）を K 回。各回の正答率を返す。"""
    prompts = [format_prompt(inst) for inst, _, _ in items]
    out = {"greedy": {}, "sampled": {}}
    rows = []
    res = generate_batch(model, tok, prompts, max_new_tokens=cfg["add_max_new_tokens"], temperature=0)
    for (inst, gt, meta), r in zip(items, res):
        row = {"instruction": inst, "gt": gt, "decode": "greedy", "response": r["response"], "hit_eos": r["hit_eos"]}
        for k, f in SCORERS.items():
            row[k] = f(gt, r["response"])
        rows.append(row)
    for k in SCORERS:
        out["greedy"][k] = sum(r[k] for r in rows) / len(rows)
    out["greedy"]["eos_rate"] = sum(r["hit_eos"] for r in rows) / len(rows)

    per_rep = {k: [] for k in SCORERS}
    g = torch.Generator(device=next(model.parameters()).device)
    for rep in range(cfg["add_samples"]):
        g.manual_seed(gen_seed + rep)
        res = generate_batch(model, tok, prompts, max_new_tokens=cfg["add_max_new_tokens"],
                             temperature=cfg["sample_temperature"], generator=g)
        rep_rows = []
        for (inst, gt, meta), r in zip(items, res):
            row = {"instruction": inst, "gt": gt, "decode": f"sample{rep}", "response": r["response"],
                   "hit_eos": r["hit_eos"]}
            for k, f in SCORERS.items():
                row[k] = f(gt, r["response"])
            rep_rows.append(row)
        for k in SCORERS:
            per_rep[k].append(sum(r[k] for r in rep_rows) / len(rep_rows))
        rows.extend(rep_rows)
    for k in SCORERS:
        v = per_rep[k]
        out["sampled"][k] = {"mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0,
                             "min": min(v), "max": max(v), "per_rep": v}
    return out, rows


def eval_syntax(model, tok, prompts, wrap, cfg, gen_seed):
    """構文: プロンプトから生成し、(wrap に応じて) プロンプト+生成 or 生成のみを ast.parse で判定。"""
    out, rows = {}, []
    decodes = [("greedy", 0.0, None)] + [(f"sample{i}", cfg["sample_temperature"], gen_seed + i)
                                         for i in range(cfg["code_samples"])]
    dev = next(model.parameters()).device
    for name, temp, seed in decodes:
        g = None
        if seed is not None:
            g = torch.Generator(device=dev)
            g.manual_seed(seed)
        res = generate_batch(model, tok, [p for p, _ in prompts], max_new_tokens=cfg["code_max_new_tokens"],
                             temperature=temp, generator=g)
        cur = []
        for (p, src), r in zip(prompts, res):
            code = (src + r["response"]) if wrap == "continuation" else r["response"]
            c = check_syntax(code)
            cur.append({"prompt": p, "decode": name, "code": code, "hit_eos": r["hit_eos"], **c})
        rows.extend(cur)
        n = len(cur)
        out[name] = {
            "syntax_ok": sum(r["syntax_ok"] for r in cur) / n,
            "syntax_ok_and_code_like": sum(r["syntax_ok"] and r["code_like"] for r in cur) / n,
            "eos_rate": sum(r["hit_eos"] for r in cur) / n,
            "syntax_ok_among_eos": (sum(r["syntax_ok"] for r in cur if r["hit_eos"]) /
                                    max(1, sum(r["hit_eos"] for r in cur))),
        }
    samp = [out[k]["syntax_ok"] for k in out if k.startswith("sample")]
    if samp:
        out["sampled_summary"] = {"mean": statistics.mean(samp),
                                  "std": statistics.stdev(samp) if len(samp) > 1 else 0.0}
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["pretrain", "sft", "grpo"],
                    help="評価するモデル名（pretrain/sft/grpo）またはチェックポイントのパス")
    ap.add_argument("--name", default="model_comparison")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="少数データで動作確認")
    args = ap.parse_args()

    cfg = {
        "seed": args.seed,
        "prompt_format": "### Instruction:\\n{instruction}\\n\\n### Response:\\n (ch03/03_sft.py と同じ)",
        "add_max_new_tokens": 32,
        "add_samples": 10,
        "sample_temperature": 1.0,
        "code_max_new_tokens": 200,
        "code_samples": 3,
        "n_tinycodes_loss_docs": 500,
        "n_tinycodes_gen_prompts": 100,
        "n_sft_code_items": 100,
        "addition_set_seed": 1234,
        "tinycodes_sample_seed": 0,
        "scorers": {"strict": "応答.strip() == str(正解)",
                    "last_number": "応答中の最後の整数 == 正解（書籍の報酬関数と同じ規則。応答部分のみで判定）",
                    "contains": "応答中のいずれかの整数 == 正解"},
        "syntax_check": "ast.parse（実行はしない）。code_like = 名前/定数だけの式ではない",
        "loss": "交差エントロピー（自然対数, トークン平均）。LM損失は文書頭に<|endoftext|>を置き文書+終了トークンを予測。"
                "SFT損失はプロンプトをマスクし応答+終了トークンを予測。文脈長256で切り詰め。",
    }
    if args.quick:
        cfg.update(add_samples=2, code_samples=1, n_tinycodes_loss_docs=20, n_tinycodes_gen_prompts=10,
                   n_sft_code_items=10)

    set_seed(args.seed)
    run_dir = make_run_dir("task1", args.name + ("_quick" if args.quick else ""))
    tok = load_tokenizer()

    # ---- データ準備（全モデル共通）
    add_sets = D.addition_sets(cfg["addition_set_seed"])
    if args.quick:
        add_sets = {k: v[:10] for k, v in add_sets.items()}
    tiny_docs = D.sample_tinycodes(cfg["n_tinycodes_loss_docs"], seed=cfg["tinycodes_sample_seed"])
    ood_code = D.load_ood_code()
    sft_cat = D.sft_by_category()
    import random
    rng = random.Random(cfg["tinycodes_sample_seed"])
    sft_code_items = rng.sample(sft_cat["code"], cfg["n_sft_code_items"])
    ood_inst = D.load_ood_instructions()
    ood_add_pairs = [(inst, str(gt)) for k in ("zero", "d2_d1", "d2_d2", "d3_d3") for inst, gt, _ in add_sets[k]]

    loss_sets = {
        "lm_tinycodes(in)": ("lm", tiny_docs),
        "lm_ood_near": ("lm", ood_code["near"]),
        "lm_ood_far": ("lm", ood_code["far"]),
        "sft_addition81(in)": ("sft", [(x["instruction"], x["response"]) for x in sft_cat["addition"]]),
        "sft_code(in)": ("sft", [(x["instruction"], x["response"]) for x in sft_cat["code"]]),
        "sft_chat(in)": ("sft", [(x["instruction"], x["response"]) for x in sft_cat["chat"]]),
        "sft_addition_ood": ("sft", ood_add_pairs),
        "sft_code_ood": ("sft", [(x["instruction"], x["response"]) for x in ood_inst]),
    }
    syntax_sets = {
        "cont_tinycodes(in)": ("continuation",
                               [(D.first_line(d), D.first_line(d)) for d in tiny_docs[:cfg["n_tinycodes_gen_prompts"]]]),
        "cont_ood_near": ("continuation", [(D.first_line(d), D.first_line(d)) for d in ood_code["near"]]),
        "cont_ood_far": ("continuation", [(D.first_line(d), D.first_line(d)) for d in ood_code["far"]]),
        "inst_sft_code(in)": ("instruction", [(format_prompt(x["instruction"]), "") for x in sft_code_items]),
        "inst_ood": ("instruction", [(format_prompt(x["instruction"]), "") for x in ood_inst]),
    }
    # 参照: データそのものの構文正当率（モデルの上限の目安）
    reference = {
        "tinycodes_all_docs_syntax_ok": None,
        "sft_code_responses_syntax_ok": 1.0,  # 定義上 1.0（code 分類は ast.parse 成功が条件）
        "ood_code_syntax_ok": sum(check_syntax(s)["syntax_ok"] for s in ood_code["near"] + ood_code["far"])
        / len(ood_code["near"] + ood_code["far"]),
    }
    all_docs = D.load_tinycodes_documents()
    reference["tinycodes_all_docs_syntax_ok"] = sum(check_syntax(d)["syntax_ok"] for d in all_docs) / len(all_docs)
    reference["tinycodes_n_docs"] = len(all_docs)

    cfg["data_sizes"] = {
        "addition": {k: len(v) for k, v in add_sets.items()},
        "loss": {k: len(v[1]) for k, v in loss_sets.items()},
        "syntax": {k: len(v[1]) for k, v in syntax_sets.items()},
    }
    cfg["models"] = {m: {"path": str(MODEL_PATHS.get(m, m)), "sha256": sha256_file(MODEL_PATHS.get(m, m))}
                     for m in args.models}
    save_json({"config": cfg, "env": environment_info()}, run_dir / "config.json")

    metrics = {"reference": reference, "models": {}}
    samples_f = open(run_dir / "samples.jsonl", "w", encoding="utf-8")
    for m in args.models:
        t0 = time.time()
        print(f"=== {m}", flush=True)
        model = load_model(m)
        mm = {"loss": {}, "addition": {}, "syntax": {}}
        for name, (kind, data) in loss_sets.items():
            if kind == "lm":
                v, n = lm_loss_on_documents(model, tok, data)
            else:
                v, n = sft_loss(model, tok, data, format_prompt)
            mm["loss"][name] = {"loss": v, "n_tokens": n}
            print(f"  loss {name}: {v:.4f} ({n} tok)", flush=True)
        for i, (name, items) in enumerate(add_sets.items()):
            set_seed(args.seed)
            res, rows = eval_addition(model, tok, items, cfg, gen_seed=args.seed * 1000 + i * 100)
            mm["addition"][name] = res
            for r in rows:
                samples_f.write(json.dumps({"model": m, "kind": "addition", "set": name, **r}, ensure_ascii=False) + "\n")
            print(f"  add {name}: greedy strict={res['greedy']['strict']:.3f} last={res['greedy']['last_number']:.3f}"
                  f" | sampled strict={res['sampled']['strict']['mean']:.3f}±{res['sampled']['strict']['std']:.3f}",
                  flush=True)
        for i, (name, (wrap, prompts)) in enumerate(syntax_sets.items()):
            set_seed(args.seed)
            res, rows = eval_syntax(model, tok, prompts, wrap, cfg, gen_seed=args.seed * 1000 + 500 + i * 10)
            mm["syntax"][name] = res
            for r in rows:
                samples_f.write(json.dumps({"model": m, "kind": "syntax", "set": name, **r}, ensure_ascii=False) + "\n")
            print(f"  syntax {name}: greedy={res['greedy']['syntax_ok']:.3f} "
                  f"(code_like {res['greedy']['syntax_ok_and_code_like']:.3f}, eos {res['greedy']['eos_rate']:.2f})",
                  flush=True)
        mm["elapsed_sec"] = time.time() - t0
        metrics["models"][m] = mm
        del model
        torch.cuda.empty_cache()
    samples_f.close()
    save_json(metrics, run_dir / "metrics.json")

    from make_table import render_tables
    (run_dir / "table.md").write_text(render_tables(metrics, cfg), encoding="utf-8")
    print(f"\n結果: {run_dir}")


if __name__ == "__main__":
    main()
