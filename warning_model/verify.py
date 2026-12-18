"""段階 1 の検証 V1〜V6. 計算結果を verification/*.csv に書き, そこから verification.md を作る.

    python -m warning_model.verify            # 全部
    python -m warning_model.verify --only V5  # 一部だけ (CSV を更新して報告書を作り直す)
    python -m warning_model.verify --report   # 報告書だけ
"""
import argparse
import os
from fractions import Fraction

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import statistics
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse.linalg import spsolve

from mmpp import ModelParameters
from mmpp import build_generator as build_base_generator
from mmpp.generator import setup_servers
from mmpp_experiments import evaluate as ev
from mmpp_experiments.csvio import read_rows, write_csv
from mmpp_experiments.design import ALPHA
from mmpp_experiments.params import SYSTEM
from mmpp_predictive import PredictiveModelParameters
from mmpp_predictive.state_space import enumerate_is_pairs, pi_by_level, setup_target_delta

from warning_model import des
from warning_model.arrival import BURST, WARNING, build_warning_mmpp
from warning_model.evaluate import solve_point

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "verification")
REPORT = os.path.join(HERE, "verification.md")

TARGETS = {"T1": (0.8, 1.25), "T2": (0.8, 1.0), "T3": (0.6, 1.0)}     # rho_B, log10 r1
R1_T1 = float(10 ** 1.25)
METRICS4 = ["E_W", "Cost", "ERP", "P_block_arrival_stable"]
NAME = {"E_W": "E[W]", "Cost": "Cost", "ERP": "ERP", "P_block_arrival_stable": "P_block"}
MODEL_NAME = {"base": "① base", "phase": "② phase", "warn": "③ warn"}
TOL_V1, TOL_V2 = 1e-10, 1e-12

P_FA, P_MD = 0.2, 0.1       # V2, V3, V5 で使う誤報と見逃しの水準


def path(name):
    return os.path.join(OUT, name + ".csv")


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    write_csv(path(name), list(rows[0]), rows)
    print("書きました:", path(name), flush=True)


def relerr(a, b):
    return abs(a - b) / abs(b) if b else abs(a - b)


# ------------------------------------------------------------ V1

def reference_rows():
    """実験 5 (compare_map) と実験 6 (robustness_misspec, ずれなしの点) の CSV の行."""
    exp6 = [r for r in read_rows(os.path.join(ROOT, "results", "robustness_misspec.csv"))
            if r["axis"] == "r1" and float(r["factor"]) == 1.0]
    for label, (rho_B, _) in TARGETS.items():
        exp5 = read_rows(os.path.join(ROOT, "results", "compare_map", f"compare_map_rhoB{rho_B}.csv"))
        for series, name in (("Base", "base"), ("Predictive", "proposed")):
            r6, = [r for r in exp6 if r["label"] == label and r["model"] == name]
            key = (float(r6["beta"]), int(r6["n_target"]), float(r6["gamma"]), float(r6["r1"]))
            r5 = [r for r in exp5 if r["series"] == series
                  and (float(r["beta"]), int(r["n_target"]), float(r["gamma"]), float(r["r1"])) == key][0]
            yield label, rho_B, key, name, "実験5", {k: float(r5[k]) for k in METRICS4}
            yield label, rho_B, key, name, "実験6", {
                **{k: float(r6[k]) for k in METRICS4[:3]}, "P_block_arrival_stable": float(r6["P_block"])}


def v1():
    rows = []
    for label, rho_B, (beta, nt, g, r1), name, source, ref in reference_rows():
        C = build_warning_mmpp(rho_B, r1, None, 0.0, 1.0)
        if name == "base":
            cases = [("base", "既存のGTH"), ("warn", "band"), ("warn", "block")]   # ③ は n_target = 0
        else:
            cases = [("warn", "band"), ("warn", "block"), ("phase", "block")]
        for model, solver in cases:
            _, d = solve_point(model, *C, ALPHA, g * beta, beta, nt,
                               solver=solver if model != "base" else "block")
            rows.append(dict(label=label, source=source, reference=name, model=model, solver=solver,
                             rho_B=rho_B, r1=r1, beta0=g * beta, beta1=beta, n_target=nt,
                             **{f"ref_{k}": ref[k] for k in METRICS4},
                             **{f"calc_{k}": d[k] for k in METRICS4},
                             **{f"relerr_{k}": relerr(d[k], ref[k]) for k in METRICS4}))
    save("V1_reproduction", rows)


# ------------------------------------------------------------ V2, V6, ソルバーの照合

POINTS = [  # model, r_W, p_FA, p_MD, beta0, beta1, n_target
    ("base", 1.0, P_FA, P_MD, 7.70e-4, 7.70e-4, 0),
    ("base", 4.0, P_FA, P_MD, 1e-4, 1e-4, 0),
    ("base", 8.0, 0.0, 0.0, 1e-5, 1e-5, 0),
    ("phase", 1.0, P_FA, P_MD, 3e-3, 3e-4, 16),
    ("phase", 4.0, P_FA, P_MD, 1e-5, 1e-2, 12),
    ("phase", 8.0, 0.0, 0.0, 1e-1, 1e-6, 20),
    ("warn", 1.0, P_FA, P_MD, 3e-3, 3e-4, 16),
    ("warn", 4.0, P_FA, P_MD, 1e-5, 1e-2, 12),
    ("warn", 8.0, 0.0, 0.0, 1e-1, 1e-6, 20),
    ("warn", 0.25, 0.0, 0.0, 1e-3, 1e-1, 8),
]


def phase_stationary_exact(C0):
    """フェーズ遷移の定常分布を, 非対角成分 (遷移率) だけから有理数で計算する."""
    q = [[Fraction(float(C0[x, y])) if x != y else Fraction(0) for y in range(3)] for x in range(3)]
    w = [q[y][x] * q[z][x] + q[y][x] * q[z][y] + q[y][z] * q[z][x]
         for x, y, z in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
    return np.array([float(x / sum(w)) for x in w])


def v2():
    rows = []
    for model, r_W, pf, pm, b0, b1, nt in POINTS:
        C0, C1 = build_warning_mmpp(0.8, R1_T1, r_W, pf, pm)
        m, d = solve_point(model, C0, C1, ALPHA, b0, b1, nt)
        marg = m.pi.reshape(-1, 3).sum(axis=0)
        # 既存の phase_stationary は C0 + C1 の対角 (到着率の足し引き) を使うので 1e-12 程度の桁落ちを含む.
        # 判定には遷移率だけから計算した値を使い, phase_stationary との差も残す
        stat = ModelParameters(C0=C0, C1=C1, alpha=ALPHA, beta=b0, **SYSTEM).phase_stationary
        rows.append(dict(model=model, r_W=r_W, p_FA=pf, p_MD=pm, beta0=b0, beta1=b1, n_target=nt,
                         err_sum=abs(m.pi.sum() - 1.0),
                         relerr_flow=relerr(SYSTEM["b"] * SYSTEM["mu"] * d["E_B"], d["lambda_eff"]),
                         err_phase=float(np.abs(marg - phase_stationary_exact(C0)).max()),
                         err_phase_vs_existing=float(np.abs(marg - stat).max()),
                         **{f"pi_phase{F}": marg[F] for F in range(3)}))
    save("V2_identities", rows)


def solver_check():
    """block_gth と既存の GTH の定常分布の全成分の比較, n_target = 0, beta0 = beta1 の ②③ と ① の比較."""
    rows = []
    for model, r_W, pf, pm, b0, b1, nt in POINTS:
        C = build_warning_mmpp(0.8, R1_T1, r_W, pf, pm)
        if model == "base":
            _, ref = solve_point("base", *C, ALPHA, b0, b1, 0)
            for other in ("phase", "warn"):
                _, d = solve_point(other, *C, ALPHA, b0, b1, 0)
                rows.append(dict(check="n_target=0, beta0=beta1 と ①", model=other, r_W=r_W, p_FA=pf,
                                 p_MD=pm, beta0=b0, beta1=b1, n_target=0, max_relerr_pi="",
                                 min_pi="", max_relerr_metrics=max(relerr(d[k], ref[k]) for k in METRICS4)))
            continue
        ma, da = solve_point(model, *C, ALPHA, b0, b1, nt, solver="block")
        mb, db = solve_point(model, *C, ALPHA, b0, b1, nt, solver="band")
        pos = mb.pi > 0
        assert ((ma.pi > 0) == pos).all()
        rows.append(dict(check="block_gth と既存のGTH", model=model, r_W=r_W, p_FA=pf, p_MD=pm,
                         beta0=b0, beta1=b1, n_target=nt,
                         max_relerr_pi=float(np.abs(ma.pi[pos] / mb.pi[pos] - 1).max()),
                         min_pi=float(mb.pi[pos].min()),
                         max_relerr_metrics=max(relerr(da[k], db[k]) for k in METRICS4)))
    save("V0_solver", rows)


def v6():
    i, s = np.array(enumerate_is_pairs(SYSTEM["c"])).T
    rows = []
    for model, pm in (("warn", 0.0), ("warn", P_MD), ("phase", 0.0)):
        for pf in (0.0, P_FA):
            for r_W, b0, b1, nt in ((1.0, 3e-3, 3e-4, 16), (4.0, 1e-1, 1e-1, 8), (4.0, 1e-5, 1e-2, 20)):
                C = build_warning_mmpp(0.8, R1_T1, r_W, pf, pm)
                m, _ = solve_point(model, *C, ALPHA, b0, b1, nt)
                w = pi_by_level(m.pi, SYSTEM["c"], SYSTEM["K"], 3)[:, :, WARNING]
                bad = w[:, setup_target_delta(i, s, nt, SYSTEM["c"]) > 0]
                # 2->1 の遷移の率は状態によらないので, 遷移時点の分布は F = 2 の中の条件付き分布
                rows.append(dict(model=model, p_MD=pm, p_FA=pf, r_W=r_W, beta0=b0, beta1=b1, n_target=nt,
                                 prob_delta_positive=float(bad.sum() / w.sum()),
                                 n_states=int((bad > 0).sum())))
    save("V6_presetup", rows)


# ------------------------------------------------------------ V3, V4 (DES)

V3_POINTS = [(model, r_W, b0, b1, nt) for r_W in (1.0, 4.0) for model, b0, b1, nt in
             (("base", 7.70e-4, 7.70e-4, 0), ("phase", 3e-3, 3e-4, 16), ("warn", 3e-3, 3e-4, 16))]
N_REPS, WARMUP, MEASURE, SEED = 20, 1_000_000, 100_000_000, 42


def v3(pool):
    rows = []
    for n, (model, r_W, b0, b1, nt) in enumerate(V3_POINTS):
        C0, C1 = build_warning_mmpp(0.8, R1_T1, r_W, P_FA, P_MD)
        t = time.time()
        reps = [x.stats for x in pool.map(des.replicate, des.replication_tasks(
            N_REPS, SEED + 1000 * n, model=model, C0=C0, C1=C1, alpha=ALPHA, beta0=b0, beta1=b1, nt=nt,
            warmup_events=WARMUP, measure_events=MEASURE, **SYSTEM), chunksize=1)]
        sm = des.SimMetrics(ModelParameters(C0=C0, C1=C1, alpha=ALPHA, beta=b0, **SYSTEM), reps)
        _, d = solve_point(model, C0, C1, ALPHA, b0, b1, nt)
        for k, f in (("E_W", "mean_waiting_time"), ("Cost", "energy_cost_paper"),
                     ("P_block_arrival_stable", "arrival_blocking_probability")):
            mean, lo, hi = getattr(sm, f + "_ci")()
            rows.append(dict(model=model, r_W=r_W, p_FA=P_FA, p_MD=P_MD, beta0=b0, beta1=b1, n_target=nt,
                             metric=NAME[k], theory=d[k], sim=mean, ci_lo=lo, ci_hi=hi,
                             in_ci=lo <= d[k] <= hi, n_reps=N_REPS, warmup_events=WARMUP,
                             measure_events=MEASURE,
                             sim_time_per_rep=statistics.mean(x.total_duration for x in reps)))
        print(f"V3 {model} r_W={r_W}: {time.time() - t:.0f}s", rows[-3:], flush=True)
    save("V3_des", rows)


def hit_exact(C0, C1, beta, thr):
    """解析値: バースト期が終わる前に i + S(i,j) >= thr に達する確率と, 達した場合の平均時間."""
    p = ModelParameters(C0=C0, C1=C1, alpha=ALPHA, beta=beta, **SYSTEM)
    Q = build_base_generator(p).tocsr()
    pi = ev.solve_base(p).pi.reshape(SYSTEM["K"] + 1, SYSTEM["c"] + 1, 2)
    j, i = np.ogrid[:SYSTEM["K"] + 1, :SYSTEM["c"] + 1]
    power = np.broadcast_to(i + setup_servers(i, j, SYSTEM["b"], SYSTEM["c"]), pi.shape[:2])
    start = pi[:, :, 0] / pi[:, :, 0].sum()         # 0->1 の率は状態によらない
    below = power < thr
    idx = (np.arange(p.N).reshape(pi.shape)[:, :, BURST])
    T, A = idx[below], idx[~below]
    Qtt = Q[T][:, T].tocsc()
    h = spsolve(Qtt, -np.asarray(Q[T][:, A].sum(axis=1)).ravel())
    m1 = spsolve(Qtt, -h)
    p_hit = start[~below].sum() + start[below] @ h
    return dict(exact_p_reach=float(p_hit), exact_mean=float(start[below] @ m1 / p_hit))


def v4(pool):
    r1, beta = R1_T1, 7.70e-4
    C0, C1 = build_warning_mmpp(0.8, r1, None, 0.0, 1.0)
    thr = (16, 20)
    reps = pool.map(des.replicate, des.replication_tasks(
        N_REPS, SEED + 9000, model="base", C0=C0, C1=C1, alpha=ALPHA, beta0=beta, beta1=beta, nt=0,
        warmup_events=WARMUP, measure_events=MEASURE, thresholds=thr, max_bursts=100_000, **SYSTEM),
        chunksize=1)
    hit = np.concatenate([x.hit[:-1] for x in reps])     # 最後のバースト期は途中で終わりうるので除く
    rows = []
    for m, n in enumerate(thr):
        x = hit[:, m]
        ok = x[~np.isnan(x)]
        for cond, y in (("達した全バースト期", ok), ("開始時に未達だったもの", ok[ok > 0])):
            rows.append(dict(threshold=n, condition=cond, n_bursts=len(x), n_used=len(y),
                             frac_at_start=float((ok == 0).sum() / len(x)),
                             frac_not_reached=float(np.isnan(x).mean()),
                             mean=float(y.mean()), se=float(y.std(ddof=1) / np.sqrt(len(y))),
                             median=float(np.median(y)), p90=float(np.percentile(y, 90)),
                             p99=float(np.percentile(y, 99)),
                             **(hit_exact(C0, C1, beta, n) if cond == "達した全バースト期"
                                else dict(exact_p_reach="", exact_mean=""))))
    save("V4_powerup", rows)


# ------------------------------------------------------------ V5

def v5():
    """1 点の計算時間 (生成行列の構築, 到達できる状態の抽出, GTH, 指標). 他の計算を止めて順に測る."""
    s = [r for r in read_rows(path("V1_reproduction")) if r["label"] == "T1" and r["reference"] == "proposed"][0]
    b0, b1, nt = float(s["beta0"]), float(s["beta1"]), int(s["n_target"])
    C2 = build_warning_mmpp(0.8, R1_T1, None, 0.0, 1.0)
    C3 = build_warning_mmpp(0.8, R1_T1, 4.0, P_FA, P_MD)
    prop = PredictiveModelParameters(C0=C2[0], C1=C2[1], alpha=ALPHA, beta=b1, n_target=nt, gamma=1.0,
                                     protect_presetup=True, protect_delayoff=True, **SYSTEM)
    cases = [("修論の提案モデル (2相)", "既存のGTH", nt, lambda: ev.solve_predictive(prop), 5),
             ("③ warn (3相)", "既存のGTH", nt, lambda: solve_point("warn", *C3, ALPHA, b0, b1, nt, "band"), 5),
             ("② phase (3相)", "既存のGTH", nt, lambda: solve_point("phase", *C3, ALPHA, b0, b1, nt, "band"), 5),
             ("③ warn (2相)", "block_gth", nt, lambda: solve_point("warn", *C2, ALPHA, b0, b1, nt), 9)]
    cases += [(f"{MODEL_NAME[k]} (3相)", "block_gth", n,
               lambda k=k, n=n: solve_point(k, *C3, ALPHA, b0, b1, n), 5)
              for k in ("warn", "phase") for n in (20, 18, 16, 14, 12, 8, 4, 0)]
    cases += [("① base (3相)", "既存のGTH", 0, lambda: solve_point("base", *C3, ALPHA, b1, b1, 0), 5)]
    rows = []
    for name, solver, n, f, reps in cases:
        m = f()     # 測定の前に 1 回計算しておく (numba のキャッシュの読み込みなど)
        m = m[0] if isinstance(m, tuple) else m
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        rows.append(dict(model=name, solver=solver, n_target=n, reps=reps, median_s=statistics.median(ts),
                         min_s=min(ts), max_s=max(ts),
                         n_states=int((m.pi > 0).sum())))
        print("V5", rows[-1], flush=True)
    save("V5_time", rows)


# ------------------------------------------------------------ 報告書

def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
        ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]


def g(x, n=4):
    return f"{float(x):.{n}g}"


def e(x):
    return f"{float(x):.1e}"


def setting(r):
    return f"({g(r['beta0'])}, {g(r['beta1'])}, {r['n_target']})"


def report():
    R = {n[:-4]: read_rows(os.path.join(OUT, n)) for n in sorted(os.listdir(OUT)) if n.endswith(".csv")}
    fl = lambda rows, k: [float(r[k]) for r in rows if r[k] != ""]
    v1r, v2r, v3r, v4r, v5r, v6r, v0r = (R[k] for k in (
        "V1_reproduction", "V2_identities", "V3_des", "V4_powerup", "V5_time", "V6_presetup", "V0_solver"))
    max1 = max(max(fl(v1r, "relerr_" + k)) for k in METRICS4)
    max2 = max(max(fl(v2r, k)) for k in ("err_sum", "relerr_flow", "err_phase"))
    n_in = sum(r["in_ci"] == "True" for r in v3r)
    t = {(r["model"], r["solver"], int(r["n_target"])): float(r["median_s"]) for r in v5r}
    t2, t3 = t[("修論の提案モデル (2相)", "既存のGTH", 20)], t[("③ warn (3相)", "既存のGTH", 20)]
    b2, b3 = t[("③ warn (2相)", "block_gth", 20)], t[("③ warn (3相)", "block_gth", 20)]
    p3 = t[("② phase (3相)", "既存のGTH", 20)]
    ns = {(r["model"], r["solver"]): int(r["n_states"]) for r in v5r if r["n_target"] == "20"}
    n2, n3, np3 = (ns[(k, "既存のGTH")] for k in ("修論の提案モデル (2相)", "③ warn (3相)", "② phase (3相)"))
    v6ok = [r for r in v6r if r["model"] == "warn"]
    ok6 = all(float(r["prob_delta_positive"]) == 0 for r in v6ok)
    max0 = max(fl(v0r, "max_relerr_pi"))
    ok = lambda x: "合格" if x else "**不合格**"
    v4a = {r["threshold"]: r for r in v4r if r["condition"] == "達した全バースト期"}

    L = ["# 段階 1: 実装の検証", "",
         "数値はすべて `warning_model/verification/*.csv` から転記した "
         "(`python -m warning_model.verify` が CSV とこの報告書を作る). "
         "P_block は修論と同じ到着平均のブロッキング確率である.", "",
         "## まとめ", ""]
    L += table(["項目", "結果", "判定"], [
        ["V1 修論の再現", f"相対誤差の最大 {e(max1)} (目安 1e-10)", ok(max1 <= TOL_V1)],
        ["V2 恒等式", f"誤差の最大 {e(max2)} (目安 1e-12)", ok(max2 <= TOL_V2)],
        ["V3 シミュレーション", f"95%信頼区間に入ったもの {n_in}/{len(v3r)}",
         "下の表を参照" if n_in < len(v3r) else ok(True)],
        ["V4 電源オンの台数が増える速さ",
         f"平均 {g(v4a['16']['mean'], 3)} (16台), {g(v4a['20']['mean'], 3)} (20台). "
         "概算は 1.3, 1.7", "測定のみ"],
        ["V5 計算時間", f"3相/2相 = {t3 / t2:.2f} 倍 (③, 既存の GTH. 目安 3.4)", "測定のみ"],
        ["V6 事前セットアップの整合性", "③ の 2→1 で Δ > 0 の確率は"
         + ("すべて 0" if ok6 else "0 でない点がある"), ok(ok6)],
        ["追加 block_gth と既存の GTH", f"定常分布の全成分の相対誤差の最大 {e(max0)}", ok(max0 <= 1e-10)]])

    L += ["## V1 修論の再現", "",
          "p_MD = 1 として F = 2 を除いた 2 相で計算し, 実験 5 (`results/compare_map/`) と実験 6 "
          "(`results/robustness_misspec.csv`, ずれなしの点) の CSV と比べた. (β0, β1) = (γβ, β). "
          "① の行の ③ は n_target = 0, β0 = β1 で, 新しい生成行列がベースモデルに一致することの確認である.", ""]
    L += table(["設定", "比べた CSV", "モデル", "解き方", "(β0, β1, n_target)"]
               + [NAME[k] + " の相対誤差" for k in METRICS4],
               [[r["label"], r["source"] + (" 提案" if r["reference"] == "proposed" else " ベース"),
                 MODEL_NAME[r["model"]], r["solver"], setting(r)]
                + [e(r["relerr_" + k]) for k in METRICS4] for r in v1r])

    L += ["## V2 恒等式", "", "T1 の ρB, r1 で計算した. 流量は bμE[B] と λ_eff の相対誤差, 他は絶対誤差である. "
          "確率の合計は正規化した後の値なので, 独立した検査になるのは流量とフェーズの周辺分布である.", "",
          "フェーズの周辺分布は, フェーズの遷移率だけから有理数で計算した定常分布と比べた. 最後の列は既存の "
          "`ModelParameters.phase_stationary` との差で, 1e-12 を超えるが, これは phase_stationary の側の誤差である "
          "(C0 + C1 の対角で到着率を足し引きするときの桁落ち).", ""]
    L += table(["モデル", "r_W", "p_FA", "p_MD", "(β0, β1, n_target)", "確率の合計", "流量", "フェーズの周辺分布",
                "(参考) phase_stationary との差"],
               [[MODEL_NAME[r["model"]], g(r["r_W"]), g(r["p_FA"]), g(r["p_MD"]), setting(r), e(r["err_sum"]),
                 e(r["relerr_flow"]), e(r["err_phase"]), e(r["err_phase_vs_existing"])] for r in v2r])

    r = v3r[0]
    L += ["## V3 シミュレーションとの照合", "",
          f"T1 の ρB, r1, p_FA = {g(r['p_FA'])}, p_MD = {g(r['p_MD'])}. 方法は実験 0 と同じ独立レプリケーション法で, "
          f"{r['n_reps']} 回, ウォームアップ {int(r['warmup_events']):,} イベント, 計測 {int(r['measure_events']):,} "
          "イベントである. 依頼の ① と ③ に加えて, 新しく実装した ② も比べた.", "",
          "- 実験 0 の条件 (r1 = 1) では r_W = 1, 4 が r_W の上限を超えるので, T1 の条件を使った.",
          "- T1 の条件では 1 周期が長いので, 計測イベント数を実験 0 の 4,000,000 から増やした. そのため DES の "
          "1 イベントの処理を numba で書き直した (`des.py`). 規則は解析のコードを使わずに書いている.", ""]
    L += table(["モデル", "r_W", "(β0, β1, n_target)", "指標", "解析", "シミュレーション", "95%信頼区間", "区間内"],
               [[MODEL_NAME[r["model"]], g(r["r_W"]), setting(r), r["metric"], g(r["theory"], 5), g(r["sim"], 5),
                 f"[{g(r['ci_lo'], 5)}, {g(r['ci_hi'], 5)}]", "○" if r["in_ci"] == "True" else "×"] for r in v3r])
    if n_in < len(v3r):
        L += [f"{len(v3r)} 個の 95% 信頼区間のうち, 正しい実装でも平均 {0.05 * len(v3r):.1f} 個は外れる.", ""]

    L += ["## V4 ベースモデルが起動を始める速さ", "",
          "2 相のベースモデル, T1, β = 7.70e-4. 電源オンの台数は i + S(i, j) (Idle を含む稼働中 + セットアップ中). "
          "バースト期の開始時にすでに達していれば 0 とし, 達する前にバースト期が終わったものは除いた. "
          "解析値は, 同じモデルの生成行列から初到達時間の線形方程式を解いたものである.", ""]
    L += table(["台数", "対象", "バースト期の数", "開始時に達していた割合", "達しなかった割合", "平均 (標準誤差)",
                "解析の平均", "中央値", "90%点", "99%点"],
               [[r["threshold"], r["condition"], r["n_used"], g(r["frac_at_start"], 3), g(r["frac_not_reached"], 2),
                 f"{g(r['mean'], 4)} ({g(r['se'], 2)})", g(r["exact_mean"], 4) if r["exact_mean"] else "—",
                 g(r["median"], 4), g(r["p90"], 4), g(r["p99"], 4)] for r in v4r])

    L += ["## V5 計算時間", "", "生成行列の構築, 到達できる状態の抽出, GTH, 指標の計算を含む 1 点の時間の中央値. "
          "BLAS は 1 スレッドで, 他の計算を止めて測った.", ""]
    L += table(["モデル", "解き方", "n_target", "到達できる状態の数", "中央値 [秒]", "最小〜最大 [秒]"],
               [[r["model"], r["solver"], r["n_target"], f"{int(r['n_states']):,}", g(r["median_s"], 3),
                 f"{g(r['min_s'], 3)}〜{g(r['max_s'], 3)}"] for r in v5r])
    L += [f"- 3相/2相の比 (n_target = 20, 既存の GTH): ③ で {t3 / t2:.2f} 倍, ② で {p3 / t2:.2f} 倍. block_gth では ③ で {b3 / b2:.2f} 倍.",
          "- 目安の 3.4 倍は, どのフェーズでも状態の数が同じとしたときの値である. 実際には到達できる状態だけを解くので, "
          f"状態の数は 2 相の {n2:,} から ③ の {n3:,} にしか増えない. ③ では F = 1, 2 の間 i + s ≥ n_target が保たれ, "
          "前兆フェーズで増える状態が少ない. ② の前兆フェーズにはこの制約がないので, ③ より状態が多い "
          f"({np3:,}).",
          f"- block_gth は既存の GTH の {t3 / b3:.0f} 分の 1 の時間で済む (③, n_target = 20). 段階 2 はこれで計算する.", "",
          "block_gth (`block_gth.py`) は, 到達できる状態だけのレベルごとのブロックを上のレベルから順に消去する GTH 法である. "
          "軸を率の和で求め, 引き算をしない点は既存の実装と同じである. 既存の GTH との全成分の比較を次に示す.", ""]
    L += table(["比べたもの", "モデル", "r_W", "(β0, β1, n_target)", "定常分布の全成分", "4 指標"],
               [[r["check"], MODEL_NAME[r["model"]], g(r["r_W"]), setting(r),
                 e(r["max_relerr_pi"]) if r["max_relerr_pi"] else "—", e(r["max_relerr_metrics"])] for r in v0r])

    L += ["## V6 事前セットアップの整合性", "",
          "2→1 の遷移の直前の状態で Δ(i, s) > 0 となる確率. 遷移の率は状態によらないので, F = 2 の中の条件付き確率に等しい. "
          "② は前兆フェーズで事前セットアップをしないので正になる (比較用).", ""]
    L += table(["モデル", "p_MD", "p_FA", "r_W", "(β0, β1, n_target)", "Δ > 0 の確率", "確率が正の状態の数"],
               [[MODEL_NAME[r["model"]], g(r["p_MD"]), g(r["p_FA"]), g(r["r_W"]), setting(r),
                 g(r["prob_delta_positive"]), r["n_states"]] for r in v6r])
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("書きました:", REPORT)
    return max1 <= TOL_V1 and max2 <= TOL_V2 and ok6 and max0 <= 1e-10


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=["V1", "V0", "V2", "V6", "V5", "V3", "V4"])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        for name, f in (("V1", v1), ("V0", solver_check), ("V2", v2), ("V6", v6), ("V5", v5)):
            if name in a.only:
                f()
        if {"V3", "V4"} & set(a.only):
            with Pool(2) as pool:
                for name, f in (("V4", v4), ("V3", v3)):
                    if name in a.only:
                        f(pool)
    report()


if __name__ == "__main__":
    main()
