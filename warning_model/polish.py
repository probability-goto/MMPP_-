"""段階 2 の補助計算: 判定が beta の刻みに左右されないかを確かめる.

    python -m warning_model.polish

本計算 (pilot_raw.csv) の ②③ の刻みは 10^(1/4) 倍で, ① の細かい探索の刻み 10^(1/16) 倍より粗い.
また, 粗い格子の点が制約をわずかに外れると, その近くの谷は「最良点の周り」の探索では見つからない
(例: 評価 B の ② では, 修論の最良点 (9.79e-4, 9.79e-4, 20) の隣の (1e-3, 1e-3, 20) が制約を外れる). そこで
    1. 粗い格子の log Cost, log E[W], log P_block を n_target ごとに (log beta0, log beta1) の 3 次スプラインで
       補間し, 刻み 10^(1/16) 倍の格子の上で各評価の最良点を予測する. 予測値のよい N_START 個の n_target に
       ついて, 予測した点とその周り (beta0, beta1 は 1 刻み) を実際に計算する.
    2. 本計算の点も含めた最良点から始めて, 刻みを 10^(1/8), 10^(1/16) 倍と細かくし, 最良点の周り
       (beta0, beta1 は 1 刻み, n_target は +-1 の 26 点) を繰り返し調べる. 最良点が動かなくなるか,
       1 回の改善が相対 MIN_GAIN 未満になった評価から打ち切る (beta1 がほとんど効かない方向に長く動くため).
補間は出発点を選ぶためだけに使い, 評価には実際に計算した値だけを使う.
範囲 [10^-6, 10^-1] は本計算と同じ. 結果は pilot_polish.csv に分けて書き, pilot_best.csv には混ぜない.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import RectBivariateSpline

from mmpp_experiments.csvio import append_row

from warning_model.pilot import (FIELDS, HERE, MAX_ROUNDS, NT_COARSE, NT_MAX, P, Q_COARSE, R_W, beta_of, center,
                                 compute, criteria, key_of, load, reference)

POLISH = os.path.join(HERE, "pilot_polish.csv")
DENOM = 16      # beta = 10^(q/16)


N_START = 3
MIN_GAIN = 1e-4
Q_LO, Q_HI = -6 * DENOM, -DENOM


def beta16(q: int) -> float:
    """q/16 は 2 進数で正確に表せるので, 本計算の点 10^(q/4) と同じ数になる."""
    return float(10 ** (q / DENOM))


def predicted_starts(coarse, crit):
    """粗い格子の補間から, 各評価の出発点 (q0, q1, n_target) を予測する."""
    x = [q / 4 for q in Q_COARSE]
    q = np.arange(Q_LO, Q_HI + 1)
    at = {(r["beta0"], r["beta1"], r["n_target"]): r for r in coarse}
    surf = {nt: {k: RectBivariateSpline(x, x, [[np.log(at[(beta_of(a), beta_of(b), nt)][k]) for b in Q_COARSE]
                                               for a in Q_COARSE], s=0)(q / DENOM, q / DENOM)
                 for k in ("Cost", "E_W", "ERP", P)} for nt in NT_COARSE}
    out = set()
    for obj, limits in crit.values():
        found = []
        for nt, s in surf.items():
            ok = np.all([s[k] <= np.log(v) for k, v in limits.items()], axis=0)
            if ok.any():
                z = np.where(ok, s[obj], np.inf)
                a, b = np.unravel_index(np.argmin(z), z.shape)
                found.append((z[a, b], int(q[a]), int(q[b]), nt))
        out |= {f[1:] for f in sorted(found)[:N_START]}
    return out


def main():
    main_rows = load()
    rows = main_rows + load(POLISH)
    done = {key_of(r) for r in rows}
    crits = {w: criteria(reference([r for r in main_rows if r["r_W"] == w])) for w in R_W}
    t0 = time.time()

    def around(tasks, r_W, model, stage, q0, q1, nt, step, dn):
        for a in (q0 - step, q0, q0 + step):
            for b in (q1 - step, q1, q1 + step):
                for n in range(nt - dn, nt + dn + 1):
                    if Q_LO <= a <= Q_HI and Q_LO <= b <= Q_HI and 0 <= n <= NT_MAX:
                        k = (r_W, model, beta16(a), beta16(b), n)
                        if k not in done:
                            tasks[k] = (r_W, model, stage, *k[2:])

    with Pool(2) as pool:
        def run(tasks, label):
            for row in pool.imap_unordered(compute, sorted(tasks.values(), key=lambda t: -t[5]), chunksize=1):
                append_row(POLISH, FIELDS, row)
                rows.append(row)
                done.add(key_of(row))
            print(f"[{time.time() - t0:6.0f}s] {label}: {len(tasks)} 点", flush=True)
            return len(tasks)

        tasks = {}
        for r_W in R_W:
            for model in ("phase", "warn"):
                coarse = [r for r in main_rows if r["r_W"] == r_W and r["model"] == model and r["stage"] == "coarse"]
                for q0, q1, nt in predicted_starts(coarse, crits[r_W]):
                    around(tasks, r_W, model, "spline", q0, q1, nt, 1, 0)
        run(tasks, "補間で予測した点とその周り")
        for step in (2, 1):
            last = {}                       # (r_W, モデル, 評価) -> 前の回の最良値
            for n in range(1, MAX_ROUNDS + 1):
                tasks = {}
                for r_W in R_W:
                    for model in ("phase", "warn"):
                        here = [r for r in rows if r["r_W"] == r_W and r["model"] == model]
                        for name, cr in crits[r_W].items():
                            c = center(here, cr)
                            k, value = (r_W, model, name), c[cr[0]]
                            if k in last and last[k] - value < MIN_GAIN * value:
                                last[k] = -np.inf       # この刻みではもう調べない
                                continue
                            last[k] = value
                            q0, q1 = (round(DENOM * np.log10(c[k])) for k in ("beta0", "beta1"))
                            around(tasks, r_W, model, f"polish{step}/16", q0, q1, c["n_target"], step, 1)
                if not run(tasks, f"刻み {step}/16 桁, {n} 回目"):
                    break
            else:
                print("注意: 収束していない")


if __name__ == "__main__":
    main()
