"""実験 0 (理論とシミュレーションの整合性検証) の再実装.

実験計画のパラメータ (c=20, K=200) と対称 2 位相 MMPP (delta, sigma) を用い,
中バースト水準を固定して rho = lambda_bar / (c*b*mu) を [0.3, 0.95] でスイープする.
各点で理論解析 (mmpp) とシミュレーション (mmpp_sim, 独立レプリケーション法) の
6 指標 (P_block, E[N], E[W], lambda_eff, rho_server, Cost) を比較し,
理論値がシミュレーションの 95% CI に入っているか, 保存則 E[B]+E[I]+E[S]+E[Off]=c,
流量バランス lambda_eff = b*mu*E[B] が成り立つかをコンソールに出力する.

--rhos で rho を指定すると, その点だけを照合して結果を出す (図は描かない).

既定の設定 (ウォームアップ 1,000,000 イベント, 計測 4,000,000 イベント, 20 レプリケーション) は
論文の設定 (results/experiment_0/base.log). 2026-10-28 に, ウォームアップが遅い時定数 1/beta の
5 倍に満たないという警告をなくすため, 100,000 / 1,000,000 / 20 から 1,000,000 / 4,000,000 / 10 に変えた.
2026-11-02 に, 提案モデルの実験 0-P とレプリケーション数をそろえるため 20 に戻した
(10 レプリケーションの結果は archive/experiment_0_10reps/).

使用例:
    python scripts/experiment_0_validation.py --n-points 10 --n-reps 20 \
        --warmup-events 1000000 --measurement-events 4000000
    python scripts/experiment_0_validation.py --quick  # 開発中の軽量実行
"""
import argparse

import numpy as np

from mmpp import ModelParameters
from mmpp_sim import SimMetrics, run_replications
from mmpp_experiments.checks import check_warmup_duration
from mmpp_experiments.evaluate import solve_base
from mmpp_experiments.validation import (BASELINE, DELTA, RHO_RANGE, SIGMA, Comparison,
                                         mmpp_at)


def build_params(rho: float) -> ModelParameters:
    """rho に対応する ModelParameters を構築する (中バースト水準, BASELINE 固定)."""
    C0, C1 = mmpp_at(rho)
    return ModelParameters(C0=C0, C1=C1, **BASELINE)


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-points", type=int, default=10, help="rho スイープ点数")
    parser.add_argument("--n-reps", type=int, default=20, help="独立レプリケーション数")
    parser.add_argument("--warmup-events", type=int, default=1_000_000)
    parser.add_argument("--measurement-events", type=int, default=4_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument(
        "--rhos", type=float, nargs="+", default=None,
        help="rho をこの値だけにする (照合の結果だけを出し, 図は描かない)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="開発中の軽量実行用 (n-points=3, n-reps=3, warmup=5000, measurement=20000)",
    )
    args = parser.parse_args()

    if args.quick:
        args.n_points = 3
        args.n_reps = 3
        args.warmup_events = 5_000
        args.measurement_events = 20_000

    return args


def main() -> None:
    args = parse_args()
    rho_values = (np.linspace(*RHO_RANGE, args.n_points) if args.rhos is None
                  else np.array(args.rhos))
    comparison = Comparison()
    for rho in map(float, rho_values):
        params = build_params(rho)
        theory = solve_base(params)
        replications = run_replications(
            params, n_reps=args.n_reps, seed0=args.seed,
            warmup_events=args.warmup_events, measurement_events=args.measurement_events,
        )
        check_warmup_duration(params, replications)
        print(f"\n=== rho = {rho:.4g} (lambda_bar = {params.lambda_bar:.4g}) ===")
        comparison.add(rho, params, theory, SimMetrics(params, replications))
    comparison.print_summary()
    if args.rhos is None:
        comparison.plot(args.out_dir, "experiment_0_validation",
                        "Experiment 0", f"medium burst, delta={DELTA}, sigma={SIGMA}")


if __name__ == "__main__":
    main()
