"""段階 2 の試験計算: T1 (rho_B = 0.8, r1 = 10^1.25), p_FA = 0, p_MD = 0 で r_W を変える.

    python -m warning_model.pilot --estimate   # 計算回数と総計算時間の見積もり (V5 の計算時間から)
    python -m warning_model.pilot              # 計算 (計算済みの点は飛ばして再開する)

探索:
    ①  beta は実験 5 と同じ格子: 粗い 9 点 [sigma/1000, 100 sigma], 最良点の両隣の間を対数 21 点.
        細かい 21 点は, 実験 5 と同じ ERP 最小点の周りに加えて, 評価 A, C の最良点の周りでも計算する
        (評価 A, C の最良点は ERP 最小点から離れるので, 粗い格子のままだと ① だけ探索が粗くなる).
    ②③ 粗い格子 (beta0, beta1 は 10^-6〜10^-1 の 11 点, n_target は 8 点) の全点のあと,
        各評価の最良点の周り beta0, beta1 = 最良 x 10^{-1/4, 0, 1/4}, n_target = 最良 + {-1, 0, 1}.
        最良点が新しい点に移ったら, 移らなくなるまで同じ刻みで繰り返す.
        beta0, beta1 は指定の範囲 [10^-6, 10^-1] の中だけを探す.

結果は 1 点ごとに pilot_raw.csv に追記する.
"""
import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import itertools
import time
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np

from mmpp_experiments.csvio import append_row, read_rows
from mmpp_experiments.design import ALPHA, sigma_of
from mmpp_experiments.evaluate import METRIC_FIELDS
from mmpp_experiments.map_point import coarse_betas, fine_between

from warning_model.arrival import build_warning_mmpp
from warning_model.evaluate import MODELS, check_of, solve_point

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "pilot_raw.csv")

RHO_B, R1 = 0.8, float(10 ** 1.25)
P_FA, P_MD = 0.0, 0.0
R_W = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
P_TARGETS = [1e-3, 1e-4]

# beta0, beta1 は 10^(q/4) の整数 q で表す (細かい探索の点を浮動小数点の誤差なしに同定するため)
Q_COARSE = list(range(-24, -3, 2))          # 10^-6, 10^-5.5, ..., 10^-1
Q_MIN, Q_MAX = Q_COARSE[0], Q_COARSE[-1]
NT_COARSE = [0, 4, 8, 12, 14, 16, 18, 20]
NT_MAX = 20
N_FINE_BASE = 21                             # 実験 5 と同じ
MAX_ROUNDS = 60

PARAM_FIELDS = ["r_W", "p_FA", "p_MD", "model", "stage", "beta0", "beta1", "n_target"]
FIELDS = PARAM_FIELDS + METRIC_FIELDS + ["min_pi", "elapsed_s", "check"]

Key = Tuple[float, str, float, float, int]


def beta_of(q: int) -> float:
    return float(10 ** (q / 4))


def key_of(r: dict) -> Key:
    return (float(r["r_W"]), r["model"], float(r["beta0"]), float(r["beta1"]), int(r["n_target"]))


# ------------------------------------------------------------ 評価

# 評価の名前 -> (最小にする列, 制約 {列: 上限}) を基準点から作る. 列 P_block_arrival_stable が修論の P_block
P = "P_block_arrival_stable"


def criteria(ref: dict) -> Dict[str, Tuple[str, Dict[str, float]]]:
    """ref: ① の ERP 最小点."""
    out = {f"A_{t:.0e}": ("Cost", {"E_W": ref["E_W"], P: t}) for t in P_TARGETS}
    out["B"] = ("ERP", {P: ref[P]})
    out["C"] = (P, {"E_W": ref["E_W"], "Cost": ref["Cost"]})
    return out


def feasible(r: dict, limits: Dict[str, float]) -> bool:
    return all(r[k] <= v for k, v in limits.items())


def best(rows: List[dict], crit) -> Optional[dict]:
    obj, limits = crit
    feas = [r for r in rows if feasible(r, limits)]
    return min(feas, key=lambda r: r[obj]) if feas else None


def violation(r: dict, limits: Dict[str, float]) -> float:
    """制約の違反の大きさ (対数比の最大). 実行可能点がないときに, 探索の中心を選ぶために使う."""
    return max(np.log(r[k] / v) for k, v in limits.items())


def center(rows, crit) -> dict:
    b = best(rows, crit)
    return b if b is not None else min(rows, key=lambda r: violation(r, crit[1]))


def load(path: str = RAW) -> List[dict]:
    rows = read_rows(path)
    for r in rows:
        for k in METRIC_FIELDS + ["r_W", "p_FA", "p_MD", "beta0", "beta1", "min_pi", "elapsed_s"]:
            r[k] = float(r[k])
        r["n_target"] = int(r["n_target"])
    return rows


def reference(rows: List[dict]) -> dict:
    """① の ERP 最小点 (実験 5 と同じ)."""
    return min((r for r in rows if r["model"] == "base"), key=lambda r: r["ERP"])


# ------------------------------------------------------------ 計算

def compute(task):
    r_W, model, stage, b0, b1, nt = task
    C0, C1 = build_warning_mmpp(RHO_B, R1, r_W, P_FA, P_MD)
    t = time.perf_counter()
    m, d = solve_point(model, C0, C1, ALPHA, b0, b1, nt)
    row = dict(r_W=r_W, p_FA=P_FA, p_MD=P_MD, model=model, stage=stage, beta0=b0, beta1=b1, n_target=nt,
               **d, min_pi=float(m.pi.min()), elapsed_s=time.perf_counter() - t)
    row["check"] = check_of(d, m.pi)
    return row


class Runner:
    def __init__(self, pool):
        self.pool = pool
        self.rows = load()
        self.done = {key_of(r) for r in self.rows}
        self.t0 = time.time()

    def of(self, r_W, model) -> List[dict]:
        return [r for r in self.rows if r["r_W"] == r_W and r["model"] == model]

    def run(self, tasks, label) -> int:
        todo, seen = [], set()
        for t in tasks:
            k = (t[0], t[1], t[3], t[4], t[5])
            if k not in self.done and k not in seen:
                seen.add(k)
                todo.append(t)
        # 重い点 (n_target が大きい) を先に配り, 2 つのプロセスの終わりをそろえる
        todo.sort(key=lambda t: -t[5])
        for n, row in enumerate(self.pool.imap_unordered(compute, todo, chunksize=1)):
            append_row(RAW, FIELDS, row)
            self.rows.append(row)
            self.done.add(key_of(row))
            if row["check"] != "ok":
                print("  検査違反:", key_of(row), row["check"], flush=True)
        print(f"[{time.time() - self.t0:6.0f}s] {label}: {len(todo)} 点", flush=True)
        return len(todo)


def coarse_tasks(r_W, model):
    return [(r_W, model, "coarse", beta_of(q0), beta_of(q1), nt)
            for q0, q1, nt in itertools.product(Q_COARSE, Q_COARSE, NT_COARSE)]


def refine_tasks(r_W, model, c, stage):
    q0, q1 = (round(4 * np.log10(c[k])) for k in ("beta0", "beta1"))
    return [(r_W, model, stage, beta_of(a), beta_of(b), nt)
            for a in (q0 - 1, q0, q0 + 1) for b in (q1 - 1, q1, q1 + 1)
            for nt in (c["n_target"] - 1, c["n_target"], c["n_target"] + 1)
            if Q_MIN <= a <= Q_MAX and Q_MIN <= b <= Q_MAX and 0 <= nt <= NT_MAX]


def run_all() -> None:
    with Pool(2) as pool:
        R = Runner(pool)
        betas = coarse_betas(sigma_of(R1))
        base = lambda r_W, stage, bs: [(r_W, "base", stage, b, b, 0) for b in bs]
        R.run([t for r_W in R_W for t in base(r_W, "coarse", betas)], "① 粗い格子")
        R.run([t for r_W in R_W for t in base(r_W, "fine", fine_between(
            betas, min((r for r in R.of(r_W, "base") if r["stage"] == "coarse"),
                       key=lambda r: r["ERP"])["beta0"], N_FINE_BASE))], "① ERP 最小点の周り")
        crit = {r_W: criteria(reference(R.of(r_W, "base"))) for r_W in R_W}
        R.run([t for r_W in R_W for name, cr in crit[r_W].items() if name != "B"
               for t in base(r_W, "fine_AC", fine_between(
                   betas, center([r for r in R.of(r_W, "base") if r["stage"] == "coarse"], cr)["beta0"],
                   N_FINE_BASE))], "① 評価 A, C の最良点の周り")
        for r_W in R_W:
            for model in ("phase", "warn"):
                R.run(coarse_tasks(r_W, model), f"{model} r_W = {r_W:g} 粗い格子")
        # 再開したときは, 計算済みの回の続きから番号を付ける
        n0 = max([int(r["stage"][4:]) for r in R.rows if r["model"] != "base"
                  and r["stage"].startswith("fine")], default=0)
        for n in range(n0 + 1, MAX_ROUNDS + 1):
            tasks = [t for r_W in R_W for model in ("phase", "warn") for cr in crit[r_W].values()
                     for t in refine_tasks(r_W, model, center(R.of(r_W, model), cr), f"fine{n}")]
            if R.run(tasks, f"②③ 細かい探索 {n} 回目") == 0:
                print("最良点が動かなくなった")
                break
        else:
            print(f"注意: {MAX_ROUNDS} 回でも収束していない")


def estimate() -> dict:
    t = {(r["model"][:1], int(r["n_target"])): float(r["median_s"])
         for r in read_rows(os.path.join(HERE, "verification", "V5_time.csv"))
         if "3相" in r["model"] and (r["solver"] == "block_gth" or r["model"].startswith("①"))}
    n_b = len(Q_COARSE) ** 2
    out = dict(n_base=len(R_W) * (9 + 4 * N_FINE_BASE),
               n_coarse=len(R_W) * 2 * n_b * len(NT_COARSE),
               # 細かい探索は最良点が 3 回動くと仮定した上限の目安 (4 評価 x 26 点 x 3 回)
               n_fine=len(R_W) * 2 * 4 * 26 * 3)
    h = lambda s: s / 3600
    out["h_base"] = h(out["n_base"] * t[("①", 0)])
    out["h_coarse"] = h(len(R_W) * n_b * sum(t[(m, nt)] for m in "②③" for nt in NT_COARSE))
    out["h_fine"] = h(out["n_fine"] / 2 * (t[("②", 20)] + t[("③", 20)]))
    out["h_total"] = out["h_base"] + out["h_coarse"] + out["h_fine"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    e = estimate()
    print(f"見積もり (1 プロセスで順に計算した場合): ① {e['n_base']} 点 {e['h_base']:.2f} 時間, "
          f"②③ の粗い格子 {e['n_coarse']} 点 {e['h_coarse']:.2f} 時間, "
          f"細かい探索 最大 {e['n_fine']} 点 {e['h_fine']:.2f} 時間, 合計 {e['h_total']:.2f} 時間")
    if a.estimate:
        return
    if e["h_total"] > 12:
        raise SystemExit("12 時間を超えるので計算を始めない")
    run_all()


if __name__ == "__main__":
    main()
