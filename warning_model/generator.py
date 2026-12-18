"""② phase と ③ warn の生成行列. 状態は (i, s, j, F), 番号は mmpp_predictive.state_space と同じ j-major.

到着, セットアップ完了, バッチ処理完了, Delayoff の規則と台数の関数は mmpp_predictive のものを使う.
修論の提案モデル (mmpp_predictive.generator) と違うのは, フェーズごとの扱いを表す 3 つの集合だけ:

                      事前セットアップをする遷移    保護 (Pi = 1) のフェーズ   Delayoff 率が beta1 のフェーズ
    ② phase          0->1, 2->1                  {1}                        {1}
    ③ warn           0->2, 0->1, 2->1            {1, 2}                     {1, 2}

2 相 (p_MD = 1) では ② も ③ も修論の提案モデル (保護あり, beta0 = gamma beta, beta1 = beta) になる.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from mmpp.generator import TransitionBuilder, setup_servers as compute_required_s
from mmpp_predictive.state_space import (busy_count, delayoff_blocked, enumerate_is_pairs,
                                         idle_count, is_pair_index, num_is_pairs, num_states,
                                         setup_cancelled, setup_target_delta)

# 方策 -> (事前セットアップをする遷移, 保護と beta1 のフェーズ)
POLICIES = {
    "phase": (frozenset({(0, 1), (2, 1)}), frozenset({1})),
    "warn": (frozenset({(0, 2), (0, 1), (2, 1)}), frozenset({1, 2})),
}


@dataclass
class WarningParameters:
    """②③ のパラメータ. 修論の (beta, n_target, gamma) とは beta0 = gamma beta, beta1 = beta で対応する."""
    policy: str
    C0: np.ndarray
    C1: np.ndarray
    beta0: float
    beta1: float
    n_target: int
    alpha: float
    c: int
    K: int
    b: int
    mu: float

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy = {self.policy!r} は {sorted(POLICIES)} のどれか")
        if not 0 <= self.n_target <= self.c:
            raise ValueError(f"n_target = {self.n_target} は [0, {self.c}] でなければならない")
        if not (self.beta0 > 0 and self.beta1 > 0):
            raise ValueError("beta0, beta1 は正でなければならない")

    @property
    def D_M(self) -> int:
        return self.C0.shape[0]


def build_generator(p: WarningParameters) -> csr_matrix:
    c, K, b, nt, D_M = p.c, p.K, p.b, p.n_target, p.D_M
    presetup, active = POLICIES[p.policy]
    n_is = num_is_pairs(c)

    def idx(i, s, j, F):
        return (j * n_is + is_pair_index(i, s, c)) * D_M + F

    j = np.arange(K + 1)[:, None]
    i, s = np.array(enumerate_is_pairs(c)).T
    s_arrival = s + ((compute_required_s(i, j + 1, b, c) > s) & (s < c - i))
    service_rate = busy_count(i, j, b) * p.mu
    idle = idle_count(i, j, b)
    delta = setup_target_delta(i, s, nt, c)

    builder = TransitionBuilder(num_states(c, K, D_M))
    for F in range(D_M):
        src = idx(i, s, j, F)
        # 既存の関数は「F == 1 のときだけ保護する」と書かれているので, 保護するフェーズを 1, 他を 0 として渡す
        F_role = 1 if F in active else 0
        beta_F = p.beta1 if F in active else p.beta0

        # 到着 (C1 は対角なので位相は変わらない. j = K では棄却で, 状態は変わらない)
        builder.add(src, np.where(j < K, idx(i, s_arrival, j + 1, F), src), p.C1[F, F])
        # セットアップ完了
        builder.add(src, idx(i + 1, s - 1, j, F), s * p.alpha)
        # バッチ処理完了 (kappa 台の取り消し. 保護中は 0)
        cancelled = setup_cancelled(i, s, j - b, F_role, b, c, nt, protect_presetup=True)
        builder.add(src, idx(i, s - cancelled, j - b, F), service_rate)
        # Delayoff (保護中は 0)
        blocked = delayoff_blocked(i, s, F_role, nt, protect_delayoff=True)
        builder.add(src, idx(i - 1, s, j, F), np.where(blocked, 0.0, idle * beta_F))
        # フェーズの遷移
        for Fp in range(D_M):
            if Fp != F:
                d = delta if (F, Fp) in presetup else 0
                builder.add(src, idx(i, s + d, j, Fp), p.C0[F, Fp])
    return builder.to_csr()
