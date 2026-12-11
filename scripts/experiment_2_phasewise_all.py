"""実験 2: 各フェーズの系で ERP を最小にする beta を, 実際の系 (短フェーズ・長フェーズ) に用いたときの悪化.

既存の CSV だけを読む (モデルと GTH は呼ばない. 必要な beta が CSV にないときだけ design.solve_row で直接解く).
    results/experiment_2.csv            実際の系 (delta = 0.6 の MMPP 到着のベースモデル). stage = grid/coarse/fine/extend/fine2
    results/experiment_2_phasewise.csv  閑散期の系・バースト期の系 (delta = 0, sigma = 1 のポアソン到着)

各フェーズの系の beta* は, その CSV の格子 (logspace(-8, 2, 41) と beta_BE = 0.6 alpha) の上の ERP 最小点.
実際の系の beta* は, 格子と beta* の探索の点を合わせた中の ERP 最小点 (scripts/experiment_2_delayoff.py の beta_star_row).
悪化 = ERP(beta) / ERP(beta*) - 1. P_block は P_block_arrival_stable (論文の表と同じ列).

出力 (既存のファイルは上書きしない):
    results/exp2_phasewise_all.csv
    results/exp2_phasewise_all.md

使用例:
    python scripts/experiment_2_phasewise_all.py
"""
import argparse
import csv
import os
from typing import Dict, List, Optional, Sequence

from mmpp_experiments import design as d
from mmpp_experiments.csvio import read_rows

ALPHA_LEVELS = [0.005, 0.1, 1.0]
PHASES = [("short", "短", d.sigma_of(d.R1_SHORT)), ("long", "長", d.sigma_of(d.R1_LONG))]
BETA_LO = 1e-8
PB = "P_block_arrival_stable"

FIELDS = ["rho_B", "alpha", "sigma", "r1", "phase",
          "beta0", "beta_burst", "beta_star",
          "beta0_at_lower", "beta_burst_at_lower", "beta_star_at_lower", "both_lower",
          "ERP_star", "Pblock_star",
          "ERP_beta0", "Pblock_beta0", "worsen_beta0",
          "ERP_burst", "Pblock_burst", "worsen_burst",
          "source_beta0", "source_burst"]


def _eq(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def _select(rows: Sequence[dict], **cond) -> List[dict]:
    return [r for r in rows if all(_eq(float(r[k]), v) if isinstance(v, float) else r[k] == v
                                   for k, v in cond.items())]


def _argmin(rows: Sequence[dict]) -> dict:
    return min(rows, key=lambda r: float(r["ERP"]))


def _at_lower(beta: float) -> bool:
    return beta <= BETA_LO * (1 + 1e-9)


def actual_at(rows_a: Sequence[dict], rho_B: float, phase: str, sigma: float, alpha: float,
              beta: float) -> Dict[str, object]:
    """実際の系の beta での行. CSV にあればそれを使い, なければ solve_row で直接解く."""
    hit = [r for r in _select(rows_a, phase=phase, alpha=alpha,
                              rho_B=float(d.rho_of(rho_B) * (1 + d.DELTA)))
           if _eq(float(r["beta"]), beta)]
    if hit:
        return dict(ERP=float(hit[0]["ERP"]), Pb=float(hit[0][PB]), source="csv")
    row = d.solve_row(f"rhoB{rho_B:g}_{phase}_a{alpha:g}", d.rho_of(rho_B), d.DELTA, sigma,
                      alpha=alpha, beta=beta)
    if row["check"] != "ok":
        print(f"  [検査違反] rho_B={rho_B:g} {phase} alpha={alpha:g} beta={beta:g}: {row['check']}")
    return dict(ERP=float(row["ERP"]), Pb=float(row[PB]), source="computed")


def build(rows_a: Sequence[dict], rows_b: Sequence[dict]) -> List[dict]:
    out = []
    for rho_B in d.RHO_B_LEVELS:
        for alpha in ALPHA_LEVELS:
            q = _argmin(_select(rows_b, phase="quiet", rho_B_mmpp=float(rho_B), alpha=alpha))
            b = _argmin(_select(rows_b, phase="burst", rho_B_mmpp=float(rho_B), alpha=alpha))
            beta0, beta_b = float(q["beta"]), float(b["beta"])
            for phase, label, sigma in PHASES:
                cond = _select(rows_a, phase=phase, alpha=alpha,
                               rho_B=float(d.rho_of(rho_B) * (1 + d.DELTA)))
                star = _argmin(cond)
                beta_s, erp_s = float(star["beta"]), float(star["ERP"])
                r0 = actual_at(rows_a, rho_B, phase, sigma, alpha, beta0)
                rb = actual_at(rows_a, rho_B, phase, sigma, alpha, beta_b)
                out.append(dict(
                    rho_B=rho_B, alpha=alpha, sigma=sigma, r1=alpha / sigma, phase=label,
                    beta0=beta0, beta_burst=beta_b, beta_star=beta_s,
                    beta0_at_lower=_at_lower(beta0), beta_burst_at_lower=_at_lower(beta_b),
                    beta_star_at_lower=_at_lower(beta_s),
                    both_lower=_at_lower(beta_b) and _at_lower(beta_s),
                    ERP_star=erp_s, Pblock_star=float(star[PB]),
                    ERP_beta0=r0["ERP"], Pblock_beta0=r0["Pb"], worsen_beta0=r0["ERP"] / erp_s - 1,
                    ERP_burst=rb["ERP"], Pblock_burst=rb["Pb"], worsen_burst=rb["ERP"] / erp_s - 1,
                    source_beta0=r0["source"], source_burst=rb["source"],
                ))
    out.sort(key=lambda r: (r["rho_B"], r["r1"]))
    return out


def _sci(x: float) -> str:
    return "1e-8 (下限)" if _at_lower(x) else f"{x:.3g}"


def to_markdown(rows: Sequence[dict]) -> str:
    head = ("| ρ_B | α | σ | r1 | フェーズ | β0 | バースト期の系の β* | 実際の系の β* | 下限どうし "
            "| ERP(β*) | P_block(β*) | ERP(β0) | P_block(β0) | 悪化(β0) "
            "| ERP(バースト期の系の β*) | P_block(バースト期の系の β*) | 悪化(バースト期の系の β*) |")
    lines = [head, "|" + "---|" * 17]
    for r in rows:
        lines.append(
            f"| {r['rho_B']:g} | {r['alpha']:g} | {r['sigma']:.3g} | {r['r1']:.3g} | {r['phase']} "
            f"| {_sci(r['beta0'])} | {_sci(r['beta_burst'])} | {_sci(r['beta_star'])} "
            f"| {'○' if r['both_lower'] else ''} "
            f"| {r['ERP_star']:.3f} | {r['Pblock_star']:.3g} "
            f"| {r['ERP_beta0']:.3f} | {r['Pblock_beta0']:.3g} | {100 * r['worsen_beta0']:+.1f}% "
            f"| {r['ERP_burst']:.3f} | {r['Pblock_burst']:.3g} | {100 * r['worsen_burst']:+.1f}% |")
    return "\n".join(lines) + "\n"


def _write_new(path: str, write) -> None:
    if os.path.exists(path):
        raise FileExistsError(f"{path} は既にある (上書きしない)")
    write(path)
    print(f"保存: {path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-dir", default="results")
    args = parser.parse_args(argv)
    rows_a = read_rows(os.path.join(args.csv_dir, "experiment_2.csv"))
    rows_b = read_rows(os.path.join(args.csv_dir, "experiment_2_phasewise.csv"))
    rows = build(rows_a, rows_b)

    def write_csv(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    def write_md(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(to_markdown(rows))

    _write_new(os.path.join(args.csv_dir, "exp2_phasewise_all.csv"), write_csv)
    _write_new(os.path.join(args.csv_dir, "exp2_phasewise_all.md"), write_md)


if __name__ == "__main__":
    main()
