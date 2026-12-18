"""段階 2 の図 (図 1〜4) を pilot_best.csv から描く (計算はしない).

    python -m warning_model.plot_pilot

様式は scripts/robustness_misspec_improve.py の図に合わせる: 1 パネル 5.5 x 4.5 インチ, 軸ラベル 16, 目盛 10,
凡例 13, grid(alpha=0.3), 改善率は 0 に横線, 保存は mmpp_experiments.plotting.save_figure.
Base は robustness_misspec.MODEL_STYLE の base, ② は修論の提案モデルの規則なので proposed と同じ書式にする.
横軸の r_W は対数軸で, 範囲が 1 桁半しかないので, 10 の累乗ではなく計算した r_W の値に目盛を付ける.
"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator

from mmpp_experiments.plotting import save_figure, set_log_xaxis, ylim_from_zero

from warning_model.evaluate import MODELS
from warning_model.pilot import HERE, NT_MAX, P, P_TARGETS, R_W
from warning_model.summarize import load_best

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from robustness_misspec import MODEL_STYLE  # noqa: E402

FIG_DIR = os.path.join(HERE, "figures")
STYLE = {"base": MODEL_STYLE["base"],
         "phase": {**MODEL_STYLE["proposed"], "label": "Phase"},
         "warn": dict(color="tab:green", linestyle="-.", marker="^", markersize=5, label="Warning")}
XLABEL = r"$r_W$"


def finish(ax, ylabel):
    set_log_xaxis(ax)
    ax.xaxis.set_major_locator(FixedLocator(R_W))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{x:g}" for x in R_W])
    ax.set_xlabel(XLABEL, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)


def target_title(t):
    return rf"$P_{{\mathrm{{target}}}} = 10^{{{round(math.log10(t))}}}$"


def line(ax, B, name, model, key, **kw):
    """実行できない r_W は描かない."""
    pts = [(w, B[(w, name, model)][key]) for w in R_W if B[(w, name, model)]["feasible"]]
    ax.plot([x for x, _ in pts], [y for _, y in pts], **{**STYLE[model], **kw})


def reduction_panel(ax, B, name, ylabel):
    ax.axhline(0.0, color="0.3", linestyle="-", linewidth=0.8, zorder=1)
    for m in ("phase", "warn"):
        line(ax, B, name, m, "reduction_vs_base_pct", zorder=3)
    finish(ax, ylabel)
    ax.legend(loc="best", fontsize=13)


def main():
    B = load_best()
    A = [f"A_{t:.0e}" for t in P_TARGETS]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, t, name in zip(axes, P_TARGETS, A):
        reduction_panel(ax, B, name, "Cost reduction [%]")
        ax.set_title(target_title(t), fontsize=14)
    fig.tight_layout()
    save_figure(fig, FIG_DIR, "fig1_cost_reduction")

    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    for m in MODELS:
        line(ax, B, "C", m, P)
    top = max(B[(w, "C", m)][P] for w in R_W for m in MODELS if B[(w, "C", m)]["feasible"])
    ax.set_ylim(*ylim_from_zero(1.06 * top))
    finish(ax, r"$P_{\mathrm{block}}$")
    ax.legend(loc="best", fontsize=13)
    fig.tight_layout()
    save_figure(fig, FIG_DIR, "fig2_min_pblock")

    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    reduction_panel(ax, B, "B", "ERP improvement [%]")
    fig.tight_layout()
    save_figure(fig, FIG_DIR, "fig3_erp_improvement")

    fig, axes = plt.subplots(3, 2, figsize=(11, 12.5), sharey="row")
    for j, (t, name) in enumerate(zip(P_TARGETS, A)):
        for i, (key, lab) in enumerate((("beta0", r"$\beta_0$"), ("beta1", r"$\beta_1$"),
                                        ("n_target", r"$n_{\mathrm{target}}$"))):
            ax = axes[i, j]
            for m in (MODELS if key != "n_target" else MODELS[1:]):   # ① に n_target はない
                line(ax, B, name, m, key)
            if key == "n_target":
                ax.set_ylim(*ylim_from_zero(NT_MAX + 1))
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            else:
                ax.set_yscale("log")          # 最良の beta が何桁も変わるので, ここだけ縦軸も対数にする
                ax.set_ylim(10 ** -6.25, 10 ** -0.75)
            finish(ax, lab)
        axes[0, j].set_title(target_title(t), fontsize=14)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, FIG_DIR, "fig4_best_parameters")


if __name__ == "__main__":
    main()
