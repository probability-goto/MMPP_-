"""Predictive モデルの生成行列 Q の構築.

遷移の種類ごとに, 全状態 (i, s, j, F) からの遷移先と率を配列でまとめて計算し,
疎行列を組み立てる (ベースの mmpp/generator.py と同じ COO -> CSR の組み立て方針).

遷移の分類:
    1. 到着 (j < K):         (i, s, j, F) -> (i, s', j+1, F')  率 C1[F, F']
                              j = K では到着ブロック (F' != F の位相遷移のみ残る).
                              s' はベースモデルと同じ反応的セットアップ判定
                              (compute_required_s) で j の増加に追従して
                              最大 1 だけ増える.
    2. セットアップ完了:      (i, s, j, F) -> (i+1, s-1, j, F)   率 s * alpha
    3. バッチサービス完了:    (i, s, j, F) -> (i, s'', j-b, F)   率 B(i,j) * mu
                              s'' は 1. と対称に, j の減少に追従して
                              最大 1 だけ減る (compute_required_s が
                              下がった分だけベースモデルと同じく「不要になった
                              反応的セットアップ」を 1 単位取り消す).
                              protect_presetup=True なら F=1 かつ
                              i+s <= n_target の間は取り消さない
                              (setup_cancelled). never_cancel_setup=True
                              なら位相によらず取り消さない.
    4. Delayoff:              (i, s, j, F) -> (i-1, s, j, F)     率 I(i,j) * beta_F
                              beta_F は F=0 (通常位相) で gamma 倍に加速.
                              protect_delayoff=True なら F=1 かつ
                              i+s <= n_target の間は起こさない
                              (delayoff_blocked).
    5. MMPP 位相遷移 (F=0 以外の宛先, または F=0 -> F=1 以外):
                              (i, s, j, F) -> (i, s, j, F')      率 C0[F, F']
    6. MMPP 位相遷移 (F=0 -> F=1, 事前セットアップ):
                              (i, s, j, 0) -> (i, s+Delta_eff, j, 1)  率 C0[0, 1]

n_target=0 のとき Delta_eff は常に 0 になり, かつ 1. と 3. の s
反応的増減はベースモデルの S(i,j) = compute_required_s(i,j,b,c) に
帰納的に一致し続けるため (s は常に compute_required_s(i,j,b,c) と
一致する), Predictive モデルはベースモデルに厳密に一致する
(tests/test_predictive_baseline_consistency.py で検証).
protect_presetup=True でも n_target=0 なら保護の条件 i+s <= 0 は
s=0 の状態でしか成り立たず, s=0 では取り消しがもともと起こらないので,
同じくベースモデルに一致する. protect_delayoff=True でも n_target=0 なら
保護の条件 i+s <= 0 は i=0 でしか成り立たず, i=0 では Delayoff は
もともと起こらないので, やはりベースモデルに一致する.
"""
import numpy as np
from scipy.sparse import csr_matrix

from mmpp.generator import TransitionBuilder, setup_servers as compute_required_s

from mmpp_predictive.model import PredictiveModelParameters
from mmpp_predictive.state_space import (
    busy_count,
    delayoff_rate,
    enumerate_is_pairs,
    is_pair_index,
    num_is_pairs,
    num_states,
    setup_cancelled,
    setup_target_delta,
)


def build_generator(params: PredictiveModelParameters) -> csr_matrix:
    """Predictive モデルの生成行列 Q を構築する (疎行列).

    Returns:
        Q: N x N の scipy.sparse.csr_matrix 形式の生成行列.
            各行の和は 0. 非対角成分は非負, 対角成分は非正.
    """
    c, K, b = params.c, params.K, params.b
    n_target = params.n_target
    C0, C1 = params.C0, params.C1
    D_M = params.D_M
    n_is = num_is_pairs(c)

    def idx(i, s, j, F):
        """state_to_idx と同じ j-major の番号 (配列用. 範囲は調べない)."""
        return (j * n_is + is_pair_index(i, s, c)) * D_M + F

    # 全 (j, (i, s)) の格子: j は列ベクトル, i と s は行ベクトル
    j = np.arange(K + 1)[:, None]
    i, s = np.array(enumerate_is_pairs(c)).T

    # 到着後の s: 需要 S(i, j+1) が s を上回り, オフのサーバーがあれば 1 台増やす
    s_arrival = s + ((compute_required_s(i, j + 1, b, c) > s) & (s < c - i))
    service_rate = busy_count(i, j, b) * params.mu

    # 率が 0 の遷移 (起こらない遷移) と自己ループは builder.add が捨てる
    builder = TransitionBuilder(num_states(c, K, D_M))
    for F in range(D_M):
        src = idx(i, s, j, F)

        # --- 1. 到着 (j = K では到着ブロックで, 位相遷移を伴う到着だけが残る) ---
        for Fp in range(D_M):
            dst = np.where(j < K, idx(i, s_arrival, j + 1, Fp), idx(i, s, j, Fp))
            builder.add(src, dst, C1[F, Fp])

        # --- 2. セットアップ完了 ---
        builder.add(src, idx(i + 1, s - 1, j, F), s * params.alpha)

        # --- 3. バッチサービス完了 (B > 0 なら j >= b) ---
        cancelled = setup_cancelled(i, s, j - b, F, b, c, n_target,
                                    params.protect_presetup, params.never_cancel_setup)
        builder.add(src, idx(i, s - cancelled, j - b, F), service_rate)

        # --- 4. Delayoff ---
        builder.add(src, idx(i - 1, s, j, F), delayoff_rate(i, s, j, F, params))

        # --- 5, 6. MMPP 位相遷移 (0 -> 1 は事前セットアップを伴う) ---
        for Fp in range(D_M):
            if Fp == F:
                continue
            delta = setup_target_delta(i, s, n_target, c) if (F, Fp) == (0, 1) else 0
            builder.add(src, idx(i, s + delta, j, Fp), C0[F, Fp])

    return builder.to_csr()
