"""①②③ の離散事象シミュレーション (DES).

方式と集計は修論の実験 0 と同じ: 競合レート法 (mmpp_sim.simulator), ウォームアップの後を計測,
独立レプリケーション法による 95% 信頼区間 (mmpp_sim.metrics.SimMetrics / mmpp_predictive_sim).
T1 の条件では 1 周期 (閑散期 + バースト期) が約 7,100 単位時間と長く, 既存の Python の DES では
十分な周期数を計測できないので, 1 イベントの処理だけを numba で書き直した.

解析 (warning_model.generator) の検証用なので, 台数の関数と規則は解析のコードを import せずに書く.
"""
from typing import List, NamedTuple, Tuple

import numpy as np
from numba import njit

from mmpp_sim.metrics import SimMetrics as BaseSimMetrics
from mmpp_sim.stats import SimStats

BASE, PHASE, WARN = 0, 1, 2
POLICY_CODE = {"base": BASE, "phase": PHASE, "warn": WARN}


@njit(cache=True)
def _needed(i, j, b, c):
    """反応的セットアップの台数 S(i, j)."""
    d = min(c, j // b) - i
    return d if d > 0 else 0


@njit(cache=True)
def _run(policy, C0, lam, alpha, beta0, beta1, nt, c, K, b, mu, seed, warmup, measure,
         dur, thr, hit):
    """dur[i, s, j, F] に滞在時間を足す.

    hit[n, m]: 計測中の n 番目のバースト期で, 電源オンの台数 i + s が thr[m] に達するまでの時間
    (達する前にバースト期が終われば nan).
    戻り値: (ウォームアップの時間, 計測時間, 到着数, 棄却数, 滞在時間の和, 退去数, バースト期の数)
    """
    np.random.seed(seed)
    D = lam.shape[0]
    i = s = j = F = 0
    t = 0.0
    fifo = np.zeros(K + 1)
    head = 0
    n_arr = n_blk = n_dep = 0
    soj = 0.0
    n_burst = -1            # 記録中のバースト期の番号 (-1: まだない)
    t_burst = 0.0
    t_warm = 0.0
    for ev in range(warmup + measure):
        if ev == warmup:
            t_warm = t
        rec = ev >= warmup
        busy = min(i, j // b)
        idle = i - busy
        # 方策ごとの規則
        if policy == BASE:
            bF = beta0
            protected = False
        elif policy == PHASE:
            bF = beta1 if F == 1 else beta0
            protected = F == 1 and i + s <= nt
        else:
            bF = beta0 if F == 0 else beta1
            protected = F != 0 and i + s <= nt
        r_off = 0.0 if protected else idle * bF
        r_svc = busy * mu
        r_set = s * alpha
        r_ph = 0.0
        for g in range(D):
            if g != F:
                r_ph += C0[F, g]
        total = lam[F] + r_svc + r_set + r_off + r_ph
        dt = np.random.exponential(1.0 / total)
        t += dt
        if rec:
            dur[i, s, j, F] += dt
        u = np.random.random() * total
        if u < lam[F]:
            if rec:
                n_arr += 1
            if j < K:
                fifo[(head + j) % (K + 1)] = t
                j += 1
                if _needed(i, j, b, c) > s and i + s < c:
                    s += 1
            elif rec:
                n_blk += 1
        elif u < lam[F] + r_svc:
            for _ in range(b):
                if rec:
                    soj += t - fifo[head]
                head = (head + 1) % (K + 1)
            if rec:
                n_dep += b
            j -= b
            if s > _needed(i, j, b, c) and not protected:
                s -= 1
        elif u < lam[F] + r_svc + r_set:
            i += 1
            s -= 1
        elif u < lam[F] + r_svc + r_set + r_off:
            i -= 1
        else:
            v = u - (lam[F] + r_svc + r_set + r_off)
            g_new = -1
            for g in range(D):
                if g != F and C0[F, g] > 0.0:
                    g_new = g
                    if v < C0[F, g]:
                        break
                    v -= C0[F, g]
            old, F = F, g_new
            launch = False
            if policy == PHASE:
                launch = F == 1
            elif policy == WARN:
                launch = F == 1 or (old == 0 and F == 2)
            if launch and i + s < nt:
                s = nt - i
            if F == 1 and rec and n_burst + 1 < hit.shape[0]:
                n_burst += 1
                t_burst = t
        if F == 1 and n_burst >= 0:
            for m in range(thr.shape[0]):
                if np.isnan(hit[n_burst, m]) and i + s >= thr[m]:
                    hit[n_burst, m] = t - t_burst
    return t_warm, t - t_warm, n_arr, n_blk, soj, n_dep, n_burst + 1


class Replication(NamedTuple):
    stats: SimStats
    hit: np.ndarray


def simulate(model: str, C0, C1, alpha, beta0, beta1, nt, c, K, b, mu, seed: int,
             warmup_events: int, measure_events: int, thresholds: Tuple[int, ...] = (),
             max_bursts: int = 0) -> Replication:
    """1 レプリケーション. stats の状態は (i, s, j, F) (① base も s = S(i, j) を入れる)."""
    C0, C1 = np.asarray(C0, float), np.asarray(C1, float)
    dur = np.zeros((c + 1, c + 1, K + 1, C0.shape[0]))
    hit = np.full((max_bursts, max(len(thresholds), 1)), np.nan)
    thr = np.array(thresholds or (10 ** 9,), dtype=np.int64)
    out = _run(POLICY_CODE[model], C0, np.diag(C1).copy(), alpha, beta0, beta1, nt, c, K, b, mu,
               seed, warmup_events, measure_events, dur, thr, hit)
    st = SimStats()
    st.warmup_duration, st.total_duration = out[0], out[1]
    for k in zip(*np.nonzero(dur)):
        st.state_duration[tuple(int(x) for x in k)] = float(dur[k])
    st.arrival_attempts, st.arrival_blocked = out[2], out[3]
    st.departure_sojourn_sum, st.departure_count = out[4], out[5]
    return Replication(st, hit[:out[6]])


class SimMetrics(BaseSimMetrics):
    """既存の SimMetrics (点推定と信頼区間). E[S] だけ, 状態変数 s の時間平均から求める."""

    def _mean_setup(self, stats: SimStats) -> float:
        return self._server_type_mean(stats, lambda st: st[1])


def replicate(task: dict) -> Replication:
    """multiprocessing 用."""
    return simulate(**task)


def replication_tasks(n_reps: int, seed0: int, **kw) -> List[dict]:
    return [dict(seed=seed0 + k, **kw) for k in range(n_reps)]
