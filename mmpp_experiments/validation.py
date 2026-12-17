"""実験 0 / 0-P (解析と DES の照合) で共通の設定, 照合の表示, 図.

scripts/experiment_0_validation.py (ベースモデル) と scripts/experiment_0P_validation.py (Predictive) が使う.
"""
import os
from typing import Dict, List, Sequence, Tuple

from mmpp_experiments.checks import conservation_and_flow_balance
from mmpp_experiments.params import SYSTEM, build_mmpp, compute_interarrival_cv

# 実験計画のベースラインパラメータ (先行研究 6.3 節と同じ規模)
BASELINE = dict(
    **SYSTEM,   # c=20, K=200, b=5, mu=1
    alpha=0.1,  # セットアップ率
    beta=0.005,   # Delayoff 率
)

# 中バースト水準 (対称 2 位相 MMPP): delta = 到着率の相対振れ幅, sigma = 位相遷移率
DELTA = 0.6
SIGMA = 0.1

# rho スイープ範囲の既定値
RHO_RANGE: Tuple[float, float] = (0.3, 0.95)

# (指標キー, 解析の Metrics のメソッド名, DES の SimMetrics のメソッド名 (_ci を付ける前), 表示ラベル)
METRIC_SPECS: List[Tuple[str, str, str, str]] = [
    ("P_block", "arrival_blocking_probability_stable", "arrival_blocking_probability",
     r"$P_{\mathrm{block}}$"),
    ("E[N]", "mean_queue_length", "mean_queue_length", r"$E[N]$"),
    ("E[W]", "mean_waiting_time", "mean_waiting_time", r"$E[W]$"),
    ("lambda_eff", "effective_arrival_rate", "effective_arrival_rate",
     r"$\lambda_{\mathrm{eff}}$"),
    ("rho_server", "utilization", "utilization", r"$\rho_{\mathrm{server}}=E[B]/c$"),
    ("Cost", "energy_cost_paper", "energy_cost_paper", "Cost"),
]


def mmpp_at(rho: float):
    """rho に対応する対称 2 位相 MMPP の (C0, C1) (中バースト水準)."""
    return build_mmpp(rho, DELTA, SIGMA, SYSTEM["c"], SYSTEM["b"], SYSTEM["mu"])


class Comparison:
    """rho ごとに解析と DES を照合して表示し, 結果をためて要約と図を作る."""

    def __init__(self) -> None:
        self.rhos: List[float] = []
        # 指標キー -> rho ごとの (理論値, DES の点推定, CI 下限, CI 上限)
        self.values: Dict[str, List[Tuple[float, float, float, float]]] = {
            key: [] for key, *_ in METRIC_SPECS}
        self.max_conservation_error = 0.0
        self.max_flow_balance_error = 0.0

    def add(self, rho: float, params, theory, sim_metrics) -> None:
        """1 点を照合して表示する."""
        self.rhos.append(rho)
        print(f"  {'metric':<12}{'theory':>12}{'sim':>12}{'CI_lo':>12}{'CI_hi':>12}{'in_CI':>8}")
        for key, theory_name, sim_name, _ in METRIC_SPECS:
            theory_val = getattr(theory, theory_name)()
            pt, ci_lo, ci_hi = getattr(sim_metrics, f"{sim_name}_ci")()
            self.values[key].append((theory_val, pt, ci_lo, ci_hi))
            print(
                f"  {key:<12}{theory_val:>12.5g}{pt:>12.5g}"
                f"{ci_lo:>12.5g}{ci_hi:>12.5g}{'OK' if ci_lo <= theory_val <= ci_hi else 'NG':>8}"
            )
        n_in_ci = sum(self._in_ci(v[-1]) for v in self.values.values())
        print(f"  -> {n_in_ci}/{len(METRIC_SPECS)} 指標で理論値が 95% CI 内")

        # 保存則・流量バランスチェック (理論: 定常分布から, シミュレーション: 合算統計の点推定から)
        print("  [保存則・流量バランス]")
        for label, m in (("theory", theory), ("sim", sim_metrics)):
            cons_err, flow_err = conservation_and_flow_balance(
                params.c, params.b, params.mu,
                m.mean_busy(), m.mean_idle(), m.mean_setup(), m.mean_off(),
                m.effective_arrival_rate(),
            )
            print(
                f"    [{label}] E[B]+E[I]+E[S]+E[Off]-c = {cons_err:.3e}, "
                f"lambda_eff - b*mu*E[B] = {flow_err:.3e}"
            )
            self.max_conservation_error = max(self.max_conservation_error, cons_err)
            self.max_flow_balance_error = max(self.max_flow_balance_error, flow_err)

    @staticmethod
    def _in_ci(value: Tuple[float, float, float, float]) -> bool:
        theory_val, _, ci_lo, ci_hi = value
        return ci_lo <= theory_val <= ci_hi

    def print_summary(self) -> None:
        checked = [v for values in self.values.values() for v in values]
        print("\n=== 合格基準サマリ ===")
        print(f"理論値が sim 95% CI 内: {sum(map(self._in_ci, checked))}/{len(checked)} "
              "(rho 点ごとに 6 指標中 5 つ以上が目安)")
        print(f"保存則の最大誤差: {self.max_conservation_error:.3e}")
        print(f"流量バランスの最大誤差: {self.max_flow_balance_error:.3e}")

    def plot(self, out_dir: str, stem: str, name: str, conditions: str) -> None:
        """6 指標を 2x3 のサブプロットにまとめて PNG と PDF に保存する."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, (key, _, _, ylabel) in zip(axes.flat, METRIC_SPECS):
            theory, pts, lo, hi = zip(*self.values[key])
            ax.plot(self.rhos, theory, "-", color="tab:blue", label="Theory")
            ax.errorbar(
                self.rhos, pts,
                yerr=[[max(p - x, 0.0) for p, x in zip(pts, lo)],
                      [max(x - p, 0.0) for p, x in zip(pts, hi)]],
                fmt="o", color="tab:orange", capsize=3, markersize=4,
                label="Simulation (95% CI)",
            )
            ax.set_xlabel(r"$\rho$", fontsize=16)
            ax.set_ylabel(ylabel, fontsize=16)
            ax.grid(alpha=0.3)
        axes.flat[0].legend(loc="best", fontsize=14)

        # 図中に題名は付けない (論文キャプション側に記載する). 設定情報はコンソールに出力して残す.
        print(f"\nキャプション用情報: {name} ({conditions}, {_cv_label(self.rhos)})")
        fig.tight_layout()

        os.makedirs(out_dir, exist_ok=True)
        png_path = os.path.join(out_dir, f"{stem}.png")
        pdf_path = os.path.join(out_dir, f"{stem}.pdf")
        fig.savefig(png_path, dpi=150)
        fig.savefig(pdf_path, dpi=100)
        plt.close(fig)
        print(f"\n図を保存しました: {png_path}, {pdf_path}")


def _cv_label(rhos: Sequence[float]) -> str:
    """到着間隔の変動係数 (rho スイープ全域での幅).

    delta, sigma は rho に依らず固定だが, sigma/lambda_bar 比が変わるため CV はわずかに rho に依存する.
    """
    cvs = [compute_interarrival_cv(*mmpp_at(rho)) for rho in rhos]
    lo, hi = min(cvs), max(cvs)
    if abs(hi - lo) < 1e-3:
        return f"CV of interarrival time = {lo:.3f}"
    return f"CV of interarrival time = {lo:.3f}-{hi:.3f}"
