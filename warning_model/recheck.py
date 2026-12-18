"""本計算と補助計算の最良点を, 既存の GTH (mmpp.gth_solver) で解き直して block_gth の値と比べる.

    python -m warning_model.recheck      # -> verification/pilot_recheck.csv
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool

from mmpp_experiments.csvio import write_csv
from mmpp_experiments.design import ALPHA

from warning_model.arrival import build_warning_mmpp
from warning_model.evaluate import solve_point
from warning_model.pilot import HERE, P, P_FA, P_MD, R1, RHO_B, load
from warning_model.polish import POLISH
from warning_model.summarize import make_best

KEYS = ("E_W", "Cost", "ERP", P)


def solve(r):
    C = build_warning_mmpp(RHO_B, R1, r["r_W"], P_FA, P_MD)
    _, d = solve_point(r["model"], *C, ALPHA, r["beta0"], r["beta1"], r["n_target"], solver="band")
    return {**{k: r[k] for k in ("r_W", "model", "beta0", "beta1", "n_target")},
            **{f"relerr_{k}": abs(d[k] / r[k] - 1) for k in KEYS}}


def main():
    rows = load()
    pts = {(r["r_W"], r["model"], r["beta0"], r["beta1"], r["n_target"]): r
           for rr in (rows, rows + load(POLISH)) for r in make_best(rr) if r["model"] != "base" and r["feasible"]}
    with Pool(2) as pool:
        out = pool.map(solve, sorted(pts.values(), key=lambda r: -r["n_target"]), chunksize=1)
    write_csv(os.path.join(HERE, "verification", "pilot_recheck.csv"), list(out[0]), out)
    print(len(out), "点, 相対誤差の最大", max(r[f"relerr_{k}"] for r in out for k in KEYS))


if __name__ == "__main__":
    main()
