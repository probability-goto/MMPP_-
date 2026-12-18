"""段階 2 の集計: pilot_raw.csv -> pilot_best.csv, pilot_summary.md (計算はしない).

    python -m warning_model.summarize
"""
import os
from typing import Dict, List

import numpy as np

from mmpp_experiments.csvio import read_rows, write_csv
from mmpp_experiments.evaluate import METRIC_FIELDS

from warning_model.evaluate import MODELS
from warning_model.pilot import (HERE, NT_MAX, P, P_TARGETS, Q_MAX, Q_MIN, R_W, best, beta_of,
                                 criteria, estimate, load, reference)

BEST = os.path.join(HERE, "pilot_best.csv")
MD = os.path.join(HERE, "pilot_summary.md")
EVALS = ["ref"] + [f"A_{t:.0e}" for t in P_TARGETS] + ["B", "C"]
MODEL_NAME = {"base": "①", "phase": "②", "warn": "③"}
BEST_FIELDS = (["r_W", "evaluation", "model", "feasible", "objective", "limit_E_W", "limit_Cost",
                "limit_P_block", "beta0", "beta1", "n_target", "stage"] + METRIC_FIELDS
               + ["reduction_vs_base_pct", "reduction_vs_phase_pct", "log10_P_phase_over_P", "at_edge"])


def edges(r: dict) -> str:
    """探索の範囲の端にあるパラメータ (②③)."""
    if r["model"] == "base":
        return ""
    out = []
    for k in ("beta0", "beta1"):
        if r[k] in (beta_of(Q_MIN), beta_of(Q_MAX)):
            out.append(f"{k}={r[k]:g}")
    if r["n_target"] in (0, NT_MAX):
        out.append(f"n_target={r['n_target']}")
    return ";".join(out)


def make_best(rows: List[dict]) -> List[dict]:
    out = []
    for r_W in R_W:
        here = {m: [r for r in rows if r["r_W"] == r_W and r["model"] == m] for m in MODELS}
        ref = reference(here["base"])
        out.append({"r_W": r_W, "evaluation": "ref", "model": "base", "feasible": True, "objective": "ERP",
                    **{k: ref[k] for k in ["beta0", "beta1", "n_target", "stage"] + METRIC_FIELDS}})
        for name, (obj, lim) in criteria(ref).items():
            b = {m: best(here[m], (obj, lim)) for m in MODELS}
            for m in MODELS:
                row = {"r_W": r_W, "evaluation": name, "model": m, "feasible": b[m] is not None,
                       "objective": obj, "limit_E_W": lim.get("E_W", ""), "limit_Cost": lim.get("Cost", ""),
                       "limit_P_block": lim.get(P, "")}
                if b[m] is not None:
                    row.update({k: b[m][k] for k in ["beta0", "beta1", "n_target", "stage"] + METRIC_FIELDS})
                    row["at_edge"] = edges(b[m])
                    red = lambda a: 100 * (b[a][obj] - b[m][obj]) / b[a][obj]
                    if m != "base" and b["base"] is not None:
                        row["reduction_vs_base_pct"] = red("base")
                    if m == "warn" and b["phase"] is not None:
                        row["reduction_vs_phase_pct"] = red("phase")
                        row["log10_P_phase_over_P"] = float(np.log10(b["phase"][P] / b[m][P]))
                out.append(row)
    return out


def load_best() -> Dict[tuple, dict]:
    """(r_W, 評価, モデル) -> pilot_best.csv の行 (数値は float, 空欄は nan)."""
    out = {}
    for r in read_rows(BEST):
        d = {k: (float(v) if v != "" else float("nan")) if k not in
             ("evaluation", "model", "feasible", "objective", "stage", "at_edge") else v for k, v in r.items()}
        d["feasible"] = r["feasible"] == "True"
        out[(d["r_W"], d["evaluation"], d["model"])] = d
    return out


# ------------------------------------------------------------ 報告書

def g(x, n=4):
    return "—" if x != x else f"{x:.{n}g}"


def pct(x):
    return "—" if x != x else f"{x:.2f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
        ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]


def params(r):
    if not r["feasible"]:
        return "実行不能"
    if r["model"] == "base":
        return g(r["beta0"], 3)
    return f"({g(r['beta0'], 3)}, {g(r['beta1'], 3)}, {int(r['n_target'])})"


def judge(B) -> dict:
    """依頼の 3.5 の仮の基準."""
    a = {(w, t): B[(w, f"A_{t:.0e}", "warn")]["reduction_vs_phase_pct"] for w in R_W for t in P_TARGETS}
    c = {w: B[(w, "C", "warn")]["log10_P_phase_over_P"] for w in R_W}
    fin = lambda d: {k: v for k, v in d.items() if v == v}
    a, c = fin(a), fin(c)
    a4 = {k: v for k, v in a.items() if k[0] <= 4}
    amax, amax4 = max(a, key=a.get), max(a4, key=a4.get)
    cmax = max(c, key=c.get)
    a8 = max((v for k, v in a.items() if k[0] == 8), default=float("nan"))
    if a[amax4] >= 5 or c[cmax] >= 1:
        v = "続行"
    elif 2 <= a[amax] < 5:
        v = "保留"
    elif a8 < 2 and c[cmax] < 1:
        v = "中止"
    else:
        v = "どれにも当たらない"
    return dict(verdict=v, a=a, c=c, amax=amax, amax4=amax4, cmax=cmax, a8=a8)


def tables(B) -> List[str]:
    L = ["## 基準点 (① の ERP 最小点)", ""]
    L += table(["r_W", "β", "W_ref (E[W])", "Cost_ref", "ERP", "P_ref (P_block)"],
               [[f"{w:g}", g(r["beta0"]), g(r["E_W"], 5), g(r["Cost"], 5), g(r["ERP"], 5), g(r[P])]
                for w in R_W for r in [B[(w, "ref", "base")]]])
    L += ["## 評価A: E[W] ≤ W_ref, P_block ≤ P_target の下での最小の Cost", ""]
    for t in P_TARGETS:
        n = f"A_{t:.0e}"
        L += [f"### P_target = {t:.0e}", ""]
        L += table(["r_W", "① Cost", "② Cost", "③ Cost", "②の①に対する削減率 [%]", "③の①に対する削減率 [%]",
                    "③の②に対する削減率 [%]", "① β", "② (β0, β1, n_target)", "③ (β0, β1, n_target)"],
                   [[f"{w:g}"] + [g(B[(w, n, m)]["Cost"], 5) if B[(w, n, m)]["feasible"] else "実行不能"
                                  for m in MODELS]
                    + [pct(B[(w, n, "phase")]["reduction_vs_base_pct"]),
                       pct(B[(w, n, "warn")]["reduction_vs_base_pct"]),
                       pct(B[(w, n, "warn")]["reduction_vs_phase_pct"])]
                    + [params(B[(w, n, m)]) for m in MODELS] for w in R_W])
        L += ["最良点の E[W] と P_block (上限に対する比):", ""]
        L += table(["r_W"] + [f"{MODEL_NAME[m]} {q}" for m in MODELS for q in ("E[W]/W_ref", "P_block/P_target")],
                   [[f"{w:g}"] + [g(x, 4) for m in MODELS for r in [B[(w, n, m)]]
                                  for x in (r["E_W"] / r["limit_E_W"], r[P] / r["limit_P_block"])] for w in R_W])
    L += ["## 評価B: P_block ≤ P_ref の下での最小の ERP", ""]
    L += table(["r_W", "① ERP", "② ERP", "③ ERP", "②の改善率 [%]", "③の改善率 [%]", "③の②に対する改善率 [%]",
                "② (β0, β1, n_target)", "③ (β0, β1, n_target)", "② P_block/P_ref", "③ P_block/P_ref"],
               [[f"{w:g}"] + [g(B[(w, "B", m)]["ERP"], 5) for m in MODELS]
                + [pct(B[(w, "B", m)]["reduction_vs_base_pct"]) for m in ("phase", "warn")]
                + [pct(B[(w, "B", "warn")]["reduction_vs_phase_pct"])]
                + [params(B[(w, "B", m)]) for m in ("phase", "warn")]
                + [g(B[(w, "B", m)][P] / B[(w, "B", m)]["limit_P_block"], 3) for m in ("phase", "warn")]
                for w in R_W])
    L += ["## 評価C: E[W] ≤ W_ref, Cost ≤ Cost_ref の下での最小の P_block", ""]
    L += table(["r_W", "① P_block", "② P_block", "③ P_block", "②/③ の比", "② (β0, β1, n_target)",
                "③ (β0, β1, n_target)", "② Cost/Cost_ref", "③ Cost/Cost_ref"],
               [[f"{w:g}"] + [g(B[(w, "C", m)][P]) for m in MODELS]
                + [g(10 ** B[(w, "C", "warn")]["log10_P_phase_over_P"], 3)]
                + [params(B[(w, "C", m)]) for m in ("phase", "warn")]
                + [g(B[(w, "C", m)]["Cost"] / B[(w, "C", m)]["limit_Cost"], 5) for m in ("phase", "warn")]
                for w in R_W])
    return L


def judgement(B) -> List[str]:
    j = judge(B)
    (w, t), (w4, t4), wc = j["amax"], j["amax4"], j["cmax"]
    rows = [
        ["続行 (評価A)", "r_W ≤ 4 で ③の②に対する Cost の削減率が 5% 以上",
         f"最大 {j['a'][(w4, t4)]:.2f}% (r_W = {w4:g}, P_target = {t4:.0e})",
         "該当" if j["a"][(w4, t4)] >= 5 else "該当しない"],
        ["続行 (評価C)", "③の最小 P_block が ②より 1 桁以上小さい",
         f"②/③ の比の最大 {10 ** j['c'][wc]:.3g} (r_W = {wc:g})", "該当" if j["c"][wc] >= 1 else "該当しない"],
        ["保留", "評価A の ③の②に対する削減率の最大値が 2% 以上 5% 未満",
         f"全 r_W の最大 {j['a'][(w, t)]:.2f}% (r_W = {w:g}, P_target = {t:.0e})",
         "該当" if 2 <= j["a"][(w, t)] < 5 else "該当しない"],
        ["中止", "r_W = 8 でも評価A の削減率が 2% 未満で, 評価C でも 1 桁の差がない",
         f"r_W = 8 の最大 {j['a8']:.2f}%, 評価C の比の最大 {10 ** j['c'][wc]:.3g}",
         "該当" if j["a8"] < 2 and j["c"][wc] < 1 else "該当しない"]]
    return [f"## 判断のための集計 (仮の基準): **{j['verdict']}**", "",
            "最終判断は依頼者が行う. 基準は依頼の 3.5 による.", ""] + \
        table(["区分", "基準", "根拠の数値", "判定"], rows)


def report(rows, B) -> None:
    from warning_model.pilot_notes import notes
    n = {m: sum(r["model"] == m for r in rows) for m in MODELS}
    bad = sum(r["check"] != "ok" for r in rows)
    e = estimate()
    rc = read_rows(os.path.join(HERE, "verification", "pilot_recheck.csv"))
    L = ["# 段階 2: 試験計算", "",
         "条件は T1 (ρB = 0.8, r1 = 10^1.25 = 17.78), p_FA = 0, p_MD = 0. 数値はすべて `pilot_raw.csv` と "
         "`pilot_best.csv` (探索の確認の節は `pilot_polish.csv` も) から転記した (`python -m warning_model.summarize` がこの報告書を作る). P_block は修論と同じ"
         "到着平均のブロッキング確率である.", ""]
    L += judgement(B) + notes(rows, B) + tables(B)
    L += ["## 計算の記録", "",
          f"- 計算した点: ① {n['base']:,}, ② {n['phase']:,}, ③ {n['warn']:,}, 合計 {len(rows):,}. "
          f"保存則, 流量, 非負性の検査に違反した点: {bad}.",
          f"- 計算前の見積もり: {e['h_total']:.1f} 時間 (12 時間の上限以内). 1 点の計算時間の合計: "
          f"{sum(r['elapsed_s'] for r in rows) / 3600:.1f} 時間 (2 プロセスで並行して計算).",
          "- ① の β は実験 5 と同じ粗い格子 9 点と, その最良点の両隣の間の 21 点. 細かい 21 点は ERP 最小点に加えて"
          "評価 A, C の最良点の周りでも計算した.",
          "- ②③ は粗い格子 968 点の全点のあと, 各評価の最良点の周りを β0, β1 は 10^(1/4) 倍の刻み, n_target は ±1 で, "
          "最良点が動かなくなるまで繰り返し計算した. β0, β1 は指定の範囲 [1e-6, 1e-1] の中だけを探した.",
          f"- 本計算と補助計算の ②③ の最良点 {len(rc)} 点を既存の GTH (`mmpp.gth_solver`) で解き直した. 4 指標の相対誤差の最大は "
          f"{max(float(r[k]) for r in rc for k in r if k.startswith('relerr')):.1e} である "
          "(`verification/pilot_recheck.csv`).",
          "- `pilot_raw.csv` の P_block は時間平均, P_block_arrival_stable は到着平均 (評価に使った値) である.", ""]
    with open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("書きました:", MD)


def main() -> None:
    rows = load()
    write_csv(BEST, BEST_FIELDS, make_best(rows))
    print("書きました:", BEST)
    report(rows, load_best())


if __name__ == "__main__":
    main()
