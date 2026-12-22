"""metrics.json から結果の表（Markdown）を作る。

単体実行: uv run python task1/make_table.py results/task1/<run_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ADD_LABEL = {
    "in81": "1+1〜9+9（81問, 学習データ内）",
    "zero": "0を含む1桁（19問, 範囲外）",
    "d2_d1": "2桁+1桁（60問, 範囲外）",
    "d2_d2": "2桁+2桁（60問, 範囲外）",
    "d3_d3": "3桁+3桁（40問, 範囲外）",
    "in81_spaced": "81問を「a + b =」書式で（書式が範囲外）",
}
LOSS_LABEL = {
    "lm_tinycodes(in)": "LM: TinyCodes 500文書（学習データ内）",
    "lm_ood_near": "LM: 自作コード near 30（TinyCodes風・題材が外）",
    "lm_ood_far": "LM: 自作コード far 20（関数/クラス中心・文体も外）",
    "sft_addition81(in)": "SFT形式: 足し算81問（学習データ内）",
    "sft_code(in)": "SFT形式: コード指示（SFTデータ内）",
    "sft_chat(in)": "SFT形式: 会話（SFTデータ内）",
    "sft_addition_ood": "SFT形式: 範囲外の足し算179問",
    "sft_code_ood": "SFT形式: 自作コード指示30（SFTデータ外）",
}
SYN_LABEL = {
    "cont_tinycodes(in)": "続き生成: TinyCodes 1行目から（内）",
    "cont_ood_near": "続き生成: 自作 near 1行目から（外）",
    "cont_ood_far": "続き生成: 自作 far 1行目から（外）",
    "inst_sft_code(in)": "指示応答: SFTのコード指示100（内）",
    "inst_ood": "指示応答: 自作コード指示30（外）",
}


def pct(x):
    return f"{100 * x:.1f}"


def render_tables(metrics: dict, cfg: dict) -> str:
    models = list(metrics["models"].keys())
    M = metrics["models"]
    head = "| 評価セット | " + " | ".join(models) + " |\n|---|" + "---|" * len(models) + "\n"
    out = ["# 課題1 結果: CodeBot のモデル比較\n"]

    out.append("## 1. 損失（交差エントロピー, nats/token, 小さいほど良い）\n")
    out.append(head)
    for k, lab in LOSS_LABEL.items():
        if k in M[models[0]]["loss"]:
            out.append(f"| {lab} | " + " | ".join(f"{M[m]['loss'][k]['loss']:.3f}" for m in models) + " |\n")

    out.append("\n## 2. 足し算の正答率（%）\n")
    out.append(f"貪欲生成（T=0）。括弧内は T={cfg['sample_temperature']} で {cfg['add_samples']} 回サンプリングした"
               "正答率の平均±標準偏差（回の間のばらつき）。採点は strict（応答が正解の数字と完全一致）。\n\n")
    out.append(head)
    for k, lab in ADD_LABEL.items():
        if k in M[models[0]]["addition"]:
            cells = []
            for m in models:
                a = M[m]["addition"][k]
                s = a["sampled"]["strict"]
                cells.append(f"{pct(a['greedy']['strict'])} ({pct(s['mean'])}±{pct(s['std'])})")
            out.append(f"| {lab} | " + " | ".join(cells) + " |\n")
    out.append("\n採点規則による違い（貪欲生成, %）: strict / last_number（書籍の報酬と同じ規則）/ contains\n\n")
    out.append(head)
    for k, lab in ADD_LABEL.items():
        if k in M[models[0]]["addition"]:
            cells = [" / ".join(pct(M[m]["addition"][k]["greedy"][s]) for s in ("strict", "last_number", "contains"))
                     for m in models]
            out.append(f"| {lab} | " + " | ".join(cells) + " |\n")

    out.append("\n## 3. 生成コードの構文の正しさ（ast.parse 成功率, %）\n")
    out.append("貪欲生成。括弧内は T=1.0 サンプリングの平均±標準偏差。[ ] 内は終了トークンで止まった割合"
               "（止まらず200トークンで打ち切られたものは途中で切れて構文エラーになりやすい）。\n\n")
    out.append(head)
    for k, lab in SYN_LABEL.items():
        if k in M[models[0]]["syntax"]:
            cells = []
            for m in models:
                s = M[m]["syntax"][k]
                ss = s.get("sampled_summary", {"mean": float("nan"), "std": float("nan")})
                cells.append(f"{pct(s['greedy']['syntax_ok'])} ({pct(ss['mean'])}±{pct(ss['std'])}) "
                             f"[{pct(s['greedy']['eos_rate'])}]")
            out.append(f"| {lab} | " + " | ".join(cells) + " |\n")
    out.append("\n指示応答で「構文OK かつ コードらしい（名前・定数だけの式でない）」割合（貪欲, %）\n\n")
    out.append(head)
    for k, lab in SYN_LABEL.items():
        if k.startswith("inst") and k in M[models[0]]["syntax"]:
            out.append(f"| {lab} | " + " | ".join(pct(M[m]["syntax"][k]["greedy"]["syntax_ok_and_code_like"])
                                                   for m in models) + " |\n")
    ref = metrics["reference"]
    out.append(f"\n参考: TinyCodes 全{ref['tinycodes_n_docs']}文書そのものの構文正当率 = "
               f"{pct(ref['tinycodes_all_docs_syntax_ok'])}%（学習データ自体に構文エラーが含まれる）\n")
    return "".join(out)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    metrics = json.loads((d / "metrics.json").read_text())
    cfg = json.loads((d / "config.json").read_text())["config"]
    print(render_tables(metrics, cfg))
