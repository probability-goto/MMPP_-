"""実験 0-P (Predictive モデルの理論とシミュレーションの整合性検証).

実験 0 (scripts/experiment_0_validation.py) と同じ実験計画 (c=20, K=200,
中バースト水準 delta=0.6, sigma=0.1, rho in [0.3, 0.95]) を用い,
MMPP/M/c/SET-BATCH/Delayoff/Predictive モデル (mmpp_predictive) の理論解析
(GTH 法) と DES (mmpp_predictive_sim, 独立レプリケーション法) の 6 指標
(P_block, E[N], E[W], lambda_eff, rho_server, Cost) を比較する.

ベースモデルの実験 0 とは異なり, n_target > 0, gamma > 1 の代表値を固定して
Predictive 拡張の 2 機構 (事前セットアップ, Delayoff 加速) が実際に働く
設定で検証する.

--protect を付けると保護 (protect_presetup=protect_delayoff=True) ありのモデルを検証し,
図を experiment_0P_validation_protect.{png,pdf} に保存する. 付けない場合は保護を入れる前の
モデルで, 図は experiment_0P_validation.{png,pdf}.

既定の設定 (ウォームアップ 100,000 イベント, 計測 4,000,000 イベント, 20 レプリケーション) は
論文の設定 (results/experiment_0/predictive_protect.log). 2026-11-19 に, ベースモデルの実験 0
(1,000,000 / 4,000,000 / 20) と計測イベント数をそろえるため, 1,000,000 から 4,000,000 に変えた
(計測 1,000,000 の結果は archive/experiment_0P_measure_1M/). ウォームアップはベースモデルと違う.
ウォームアップもベースモデルと同じにしてやり直しかけた結果は archive/experiment_0P_long_warmup/ (論文では使わない).

使用例:
    python scripts/experiment_0P_validation.py --n-target 10 --gamma 5.0 \
        --n-replications 20 --warmup-events 100000 --measure-events 4000000
    python scripts/experiment_0P_validation.py --protect
    python scripts/experiment_0P_validation.py --quick  # 開発中の軽量実行
"""
import argparse
from typing import Tuple

import numpy as np

from mmpp_predictive import PredictiveModelParameters
from mmpp_predictive_sim import PredictiveSimulator, SimMetrics, run_replications
from mmpp_experiments.checks import check_warmup_duration
from mmpp_experiments.evaluate import solve_predictive
from mmpp_experiments.validation import (BASELINE, DELTA, RHO_RANGE, SIGMA, Comparison,
                                         mmpp_at)


def build_params(
    rho: float, n_target: int, gamma: float, protect: bool = False,
) -> PredictiveModelParameters:
    """rho に対応する PredictiveModelParameters を構築する (中バースト水準, BASELINE 固定)."""
    C0, C1 = mmpp_at(rho)
    return PredictiveModelParameters(
        C0=C0, C1=C1, n_target=n_target, gamma=gamma,
        protect_presetup=protect, protect_delayoff=protect, **BASELINE,
    )


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-target", type=int, default=10, help="事前セットアップの目標稼働サーバー数")
    parser.add_argument("--gamma", type=float, default=5.0, help="Delayoff 加速係数 (F=0 で beta -> gamma*beta)")
    parser.add_argument("--n-replications", type=int, default=20, help="独立レプリケーション数")
    parser.add_argument("--warmup-events", type=int, default=100_000)
    parser.add_argument("--measure-events", type=int, default=4_000_000)
    parser.add_argument("--n-points", type=int, default=10, help="rho スイープ点数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument(
        "--protect", action="store_true",
        help="保護 (protect_presetup=protect_delayoff=True) ありのモデルを検証する",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="短時間で検証する場合のオプション (n-replications=3, warmup=10000, measure=100000, n-points=3)",
    )
    args = parser.parse_args()
    if args.quick:
        args.n_replications = 3
        args.warmup_events = 10_000
        args.measure_events = 100_000
        args.n_points = 3
    return args


def probe_proactive_setup(params: PredictiveModelParameters,
                          args: argparse.Namespace) -> Tuple[int, float]:
    """事前セットアップの発動回数と平均台数 (発動頻度の目安).

    run_replications は SimStats だけを返し, 発動回数を記録しない
    (SimStats は mmpp_sim.stats を再利用しており拡張していない) ので, 短い参考実行を別に 1 回行う.
    """
    probe = PredictiveSimulator(params, seed=args.seed + 9999)
    probe.run(warmup_events=min(args.warmup_events, 5_000),
              measurement_events=min(args.measure_events, 20_000))
    count = probe.proactive_setup_count
    return count, probe.proactive_setup_delta_sum / count if count > 0 else 0.0


def main() -> None:
    args = parse_args()
    comparison = Comparison()
    proactive_stats = []  # (rho, count, mean_delta)
    for rho in map(float, np.linspace(*RHO_RANGE, args.n_points)):
        params = build_params(rho, args.n_target, args.gamma, args.protect)
        theory = solve_predictive(params)
        replications = run_replications(
            params, n_reps=args.n_replications, seed0=args.seed,
            warmup_events=args.warmup_events, measurement_events=args.measure_events,
        )
        check_warmup_duration(params, replications)
        print(f"\n=== rho = {rho:.4g} (lambda_bar = {params.lambda_bar:.4g}), "
              f"n_target={args.n_target}, gamma={args.gamma}, protect={args.protect} ===")
        comparison.add(rho, params, theory, SimMetrics(params, replications))

        count, mean_delta = probe_proactive_setup(params, args)
        proactive_stats.append((rho, count, mean_delta))
        print(f"  [事前セットアップ診断 (参考実行)] 発動回数={count}, "
              f"平均delta_eff={mean_delta:.3g}")

    comparison.print_summary()
    print("事前セットアップ発動診断 (rho, count, mean_delta_eff):")
    for rho, count, mean_delta in proactive_stats:
        print(f"  rho={rho:.4g}: count={count}, mean_delta_eff={mean_delta:.3g}")

    comparison.plot(
        args.out_dir,
        "experiment_0P_validation_protect" if args.protect else "experiment_0P_validation",
        "Experiment 0-P",
        f"Predictive, medium burst, delta={DELTA}, sigma={SIGMA}, "
        f"n_target={args.n_target}, gamma={args.gamma}, protect={args.protect}")


if __name__ == "__main__":
    main()
