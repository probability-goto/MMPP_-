"""pilot_summary.md の「気づいた点」と「刻みの確認」. 数値は CSV から埋める.

刻みの確認は, 補助計算 pilot_polish.csv (warning_model.polish) の点を本計算の点に加えて最良点を選び直した
結果と, 本計算だけの結果 (pilot_best.csv) を並べる. pilot_best.csv と図には補助計算を使わない.
"""
import os

from mmpp_experiments.csvio import read_rows

from warning_model.pilot import HERE, P, P_TARGETS, R_W, load
from warning_model.polish import POLISH

A3, A4 = (f"A_{t:.0e}" for t in P_TARGETS)


def polished(rows):
    """補助計算の点を加えた最良点. (r_W, 評価, モデル) -> 行."""
    from warning_model.summarize import make_best
    out = {}
    for r in make_best(rows + load(POLISH)):
        out[(r["r_W"], r["evaluation"], r["model"])] = {**{k: float("nan") for k in (
            "reduction_vs_base_pct", "reduction_vs_phase_pct", "log10_P_phase_over_P")}, **r}
    return out


def step_check(rows, B):
    from warning_model.summarize import g, judge, params, pct, table
    D = polished(rows)
    red = lambda X, w, n, m="warn", k="reduction_vs_phase_pct": X[(w, n, m)][k]
    ratio = lambda X, w: 10 ** X[(w, "C", "warn")]["log10_P_phase_over_P"]
    L = ["## 探索の確認 (補助計算)", "",
         "本計算の ②③ の探索には 2 つの弱点がある. (1) 刻みが 10^(1/4) 倍で, ① の細かい探索の 10^(1/16) 倍より粗い. "
         "(2) 粗い格子の点が制約をわずかに外れると, その近くのよい点は「最良点の周り」の探索では見つからない. "
         "たとえば評価B の ② では, 修論の最良点 (9.79e-04, 9.79e-04, 20) の隣の格子点 (1e-03, 1e-03, 20) が "
         "P_block ≤ P_ref をわずかに外れる. 判定がこれらに左右されないかを確かめるため, 粗い格子の補間から予測した点も"
         "出発点に加え, 刻みを 10^(1/16) 倍まで細かくして探索した (`pilot_polish.csv`, "
         f"{len(load(POLISH)):,} 点). 補間は出発点を選ぶためだけに使い, 評価には実際に計算した値だけを使った. "
         "各欄は「本計算 → 補助計算を加えた場合」である. `pilot_best.csv`, 図1〜4, 上の判定は本計算だけによる.", ""]
    ar = lambda a, b: f"{a} → {b}"
    L += table(["r_W", "評価A 1e-03: ③の②に対する削減率 [%]", "評価A 1e-04: ③の②に対する削減率 [%]",
                "評価A 1e-03: ②の①に対する削減率 [%]", "評価A 1e-04: ②の①に対する削減率 [%]",
                "評価B: ②の改善率 [%]", "評価B: ③の改善率 [%]", "評価C: ②/③ の比", "評価C: ② P_block/① P_block"],
               [[f"{w:g}"] + [ar(pct(red(B, w, n)), pct(red(D, w, n))) for n in (A3, A4)]
                + [ar(*(pct(red(X, w, n, "phase", "reduction_vs_base_pct")) for X in (B, D))) for n in (A3, A4)]
                + [ar(*(pct(red(X, w, "B", m, "reduction_vs_base_pct")) for X in (B, D))) for m in ("phase", "warn")]
                + [ar(*(g(ratio(X, w), 3) for X in (B, D)))]
                + [ar(*(g(X[(w, "C", "phase")][P] / X[(w, "C", "base")][P], 3) for X in (B, D)))] for w in R_W])
    L += ["補助計算を加えた場合の評価Aの最良点:", ""]
    L += table(["r_W"] + [f"{m} (β0, β1, n_target), P_target = {t:.0e}" for t in P_TARGETS for m in "②③"],
               [[f"{w:g}"] + [params(D[(w, n, m)]) for n in (A3, A4) for m in ("phase", "warn")] for w in R_W])
    L += [f"補助計算を加えても, 仮の基準による区分は「{judge(D)['verdict']}」である.", ""]
    return L, D


def flatness(rows, r):
    """最良点から beta1 だけを変えたときの Cost の幅 (制約は問わない). (beta1 の最小, 最大, 変化の最大 [%])."""
    same = [x for x in rows if x["r_W"] == r["r_W"] and x["model"] == r["model"]
            and x["beta0"] == r["beta0"] and x["n_target"] == r["n_target"] and x["beta1"] >= 1e-2]
    return 100 * (max(x["Cost"] for x in same) / min(x["Cost"] for x in same) - 1), len(same)


def notes(rows, B):
    from warning_model.summarize import g, pct
    step, D = step_check(rows, B)
    a = lambda X, w, n, k="reduction_vs_phase_pct", m="warn": X[(w, n, m)][k]
    w3 = max(R_W, key=lambda w: a(B, w, A3))
    w4 = max(R_W, key=lambda w: a(B, w, A4))
    wc = max(R_W, key=lambda w: a(B, w, "C", "log10_P_phase_over_P"))
    wb = max(R_W, key=lambda w: a(B, w, "B", "reduction_vs_base_pct"))
    p, q = B[(w3, A3, "phase")], B[(w3, A3, "warn")]
    cp = [B[(w, "C", m)][P] for w in R_W for m in ("base", "phase", "warn")]
    v2 = {float(r["r_W"]): float(r["pi_phase2"]) for r in
          read_rows(os.path.join(HERE, "verification", "V2_identities.csv"))
          if r["model"] == "warn" and float(r["p_FA"]) == 0 and float(r["p_MD"]) == 0}
    edge = [f"{w:g}" for w in R_W if B[(w, A3, "phase")]["beta1"] == 0.1]
    fl, nfl = flatness(rows, p)
    kb = "reduction_vs_base_pct"
    L = ["## 気づいた点", ""]
    L += [
        f"- **効果が出る範囲**: P_target = 1e-03 では, ③の②に対する削減率は r_W = 0.25, 0.5 で "
        f"{pct(a(B, .25, A3))}%, {pct(a(B, .5, A3))}% とほぼ 0 で, r_W = 1 から {pct(a(B, 1., A3))}% と正になり, "
        f"r_W = {w3:g} で最大の {pct(a(B, w3, A3))}% になる. 補助計算を加えても r_W = 0.25, 0.5 では "
        f"{pct(a(D, .25, A3))}%, {pct(a(D, .5, A3))}% にとどまる. 先行時間がセットアップ時間より短いと, Cost を下げる効果は小さい.",
        f"- **仕組み**: r_W = {w3:g}, P_target = 1e-03 の最良点で, β0 は ② が {g(p['beta0'], 3)}, ③ が {g(q['beta0'], 3)} で"
        f"ある. 前兆で起動し直せる ③ は閑散期に Idle を早く止められ, E[I] が {g(p['E_I'], 3)} 台から {g(q['E_I'], 3)} 台に減る "
        f"(E[S] は {g(p['E_S'], 3)} 台から {g(q['E_S'], 3)} 台).",
        f"- **制約を厳しくすると効果は小さい**: P_target = 1e-04 での③の②に対する削減率は最大 {pct(a(B, w4, A4))}% "
        f"(r_W = {w4:g}), 補助計算を加えると最大 {pct(max(a(D, w, A4) for w in R_W))}% である. この制約だけなら, "
        "基準の 5% には届かない.",
        f"- **先行時間は長いほどよいわけではない**: 評価C の ②/③ の比は r_W = {wc:g} で最大の "
        f"{g(10 ** a(B, wc, 'C', 'log10_P_phase_over_P'), 3)} で, r_W = 8 では "
        f"{g(10 ** a(B, 8., 'C', 'log10_P_phase_over_P'), 3)} に下がる. 評価B の ③ の改善率も r_W = {wb:g} で最大の "
        f"{pct(a(B, wb, 'B', 'reduction_vs_base_pct'))}% である. 前兆フェーズの間は起動した台数を保つので, 長いと"
        f"その間の消費電力が増える (r_W = 8 では全時間の {100 * v2[8.0]:.0f}% が前兆フェーズ).",
        f"- **評価C で 1 桁の差はない**: 「続行」に当たる根拠は評価A だけである.",
        f"- **本計算では ② が過小評価されている**: 評価B の ② の改善率は, 本計算では r_W ≤ 4 で "
        f"{pct(min(a(B, w, 'B', kb, 'phase') for w in R_W[:5]))}〜{pct(max(a(B, w, 'B', kb, 'phase') for w in R_W[:5]))}% だが, "
        f"補助計算を加えると {pct(min(a(D, w, 'B', kb, 'phase') for w in R_W[:5]))}〜"
        f"{pct(max(a(D, w, 'B', kb, 'phase') for w in R_W[:5]))}% になり, 2 相での修論の値 (T1 で 2.675%) に近づく. "
        "評価C などで ② が ① より悪く見えるのも探索の粗さのためで, 補助計算では ① 以下になる. "
        "図1〜4 の ② を読むときは注意し, 本番の計算では次の節の方法で探索することを勧める.",
        f"- **β1 が範囲の上端**: P_target = 1e-03 の ② の最良点は r_W = {', '.join(edge)} で β1 = 0.1 と探索範囲の上端にある. "
        f"保護で n_target 台が残るので, β1 はその台数を超えた分にだけ効く. r_W = {w3:g} の ② の最良点から β1 だけを "
        f"0.01〜0.1 で変えたときの Cost の変化は {fl:.2g}% ({nfl} 点) である. ③ の最良の β1 が r_W ごとに大きく動く (図4) のも"
        f"同じ理由で, β1 の値に意味を読み取らないほうがよい.",
        f"- **① の基準点**: r_W = 8 だけ ① の β が {g(B[(8., 'ref', 'base')]['beta0'], 3)} に移り (他は "
        f"{g(B[(4., 'ref', 'base')]['beta0'], 3)}), W_ref, Cost_ref, P_ref も変わる. r_W の間で比べるときは, "
        "到着過程と基準点の両方が変わっていることに注意する.",
        f"- **図2 の縦軸**: P_block の最大は最小の {max(cp) / min(cp):.1f} 倍で 2 桁に達しないので, 線形軸で読み取れる.",
        "- **図4 の縦軸**: 最良の β0, β1 は何桁も変わるので, β のパネルだけ縦軸を対数にした.",
        f"- **この試験の範囲**: 1 つの条件 (T1) で, 誤報と見逃しがない場合 (p_FA = p_MD = 0) の結果である. "
        "削減率は前兆が必ず当たるときの値なので, 誤報や見逃しがあるときの値はまだ分からない.", ""]
    return L + step
