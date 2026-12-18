"""レベル j のブロック帯構造を使う GTH 法.

mmpp.gth_solver は最大の帯幅を全状態に使う帯格納で, 消去を 1 行ずつ行う. このモデルでは
    - 到着は 1 レベル上, バッチ処理完了は b レベル下, その他は同じレベルの中で起こる
    - 到達できる状態の数はレベルによって大きく違う (j >= cb では i + s = c だけが残る)
ので, 到達できる状態だけのブロックを作り, 最上位のレベル K から 1 レベルずつ消去すると計算量が減る.
消去するブロックの中と, ブロックどうしの積は行列演算 (BLAS) でまとめて計算する.

O'Cinneide の GTH 法と同じく引き算をしない:
    - 消去の軸 (対角成分) は, 残っている状態への率の和として求める (1 - x の形を使わない).
    - 非対角成分の更新と三角行列の求解は, 非負の数の積和だけになる (M 行列の LU 分解の因子は
      対角が正, 非対角が負なので, BLAS の b -= a x は足し算になる).

記号 (レベル j の打ち切り連鎖):
    U_j = Q_{j,j} + R_{j+1} ... R_{j+b} Q_{j+b,j},   R_j = Q_{j-1,j} (-U_j)^{-1},   pi_j = pi_{j-1} R_j
"""
import numpy as np
from numba import njit
from scipy.linalg.blas import dgemm, dtrsm
from scipy.sparse import csr_matrix

_NB = 48


@njit(cache=True)
def _eliminate_panel(U, r, k0, k1):
    """状態 k0..k1-1 を消去する. 行と列の更新は, この幅の中の軸によるものだけを先に済ませる.

    U は F 順. 終わったとき U の対角に軸, 上側に u_kc, 下側に u_rk / 軸 が入る (符号は正のまま).
    右下 (k1 以降の行と列) の更新は呼び出し側で行う. r は下のレベルへ出る率の和.
    """
    D = U.shape[0]
    for k in range(k0, k1):
        # 行 k (列 k+1 以降) と列 k (行 k+1 以降) を, この幅の前の軸 m で更新する
        for m in range(k0, k):
            ukm = U[k, m]
            if ukm != 0.0:
                r[k] += ukm * r[m]
                for col in range(k + 1, D):
                    U[k, col] += ukm * U[m, col]
        for m in range(k0, k):
            umk = U[m, k]
            if umk != 0.0:
                for row in range(k + 1, D):
                    U[row, k] += U[row, m] * umk
        piv = r[k]
        for col in range(k + 1, D):
            piv += U[k, col]
        U[k, k] = piv
        if piv > 0.0:
            for row in range(k + 1, D):
                U[row, k] /= piv
    # 残りの行の r を更新する
    for m in range(k0, k1):
        for row in range(k1, D):
            r[row] += U[row, m] * r[m]


def _gth_lu(U: np.ndarray, r: np.ndarray) -> np.ndarray:
    """-U = L W (L は単位下三角, W は上三角) の因子を 1 つの配列に入れて返す (標準の LU の符号)."""
    D = U.shape[0]
    np.fill_diagonal(U, 0.0)
    for k0 in range(0, D, _NB):
        k1 = min(k0 + _NB, D)
        _eliminate_panel(U, r, k0, k1)
        if k1 < D:
            U[k1:, k1:] += dgemm(1.0, U[k1:, k0:k1], U[k0:k1, k1:])
            # 対角は使わない (軸は率の和から求める)
    diag = U.diagonal().copy()
    np.negative(U, out=U)
    np.fill_diagonal(U, diag)
    return U


def _right_solve(A: np.ndarray, LU: np.ndarray) -> np.ndarray:
    """X (L W) = A を解く."""
    Y = dtrsm(1.0, LU, A, side=1, lower=0, diag=0)
    return dtrsm(1.0, LU, Y, side=1, lower=1, diag=1, overwrite_b=1)


def solve_block_gth(Q: csr_matrix, level: np.ndarray, b: int) -> np.ndarray:
    """既約な生成行列 Q の定常分布. level[k] は状態 k のレベル j (昇順に並んでいること)."""
    K = int(level[-1])
    off = np.searchsorted(level, np.arange(K + 2))
    Q = Q.tocsr()
    coo = Q.tocoo()
    jump = level[coo.col] - level[coo.row]
    nz = (coo.data != 0) & (coo.row != coo.col)
    if not np.isin(jump[nz], (0, 1, -b)).all():
        raise ValueError("レベルの変化は 0, +1, -b だけでなければならない")

    def block(j, jp):
        return Q[off[j]:off[j + 1], off[jp]:off[jp + 1]]

    R, S, down, Z = {}, {}, {}, {}
    lu0 = None
    for j in range(K, -1, -1):
        down[j] = (np.asarray(block(j, j - b).sum(axis=1)).ravel() if j >= b
                   else np.zeros(off[j + 1] - off[j]))
        U = np.array(block(j, j).toarray(), order="F")
        if j + b <= K:
            # R_{j+1} ... R_{j+b-1} (R_{j+b} Q_{j+b,j}). S_l = R_{l+1} R_{l+2} を使い回す
            W = Z.pop(j + b)
            l = j + b - 1
            while l > j:
                if l - 1 > j:
                    if l - 2 not in S:
                        S[l - 2] = dgemm(1.0, R[l - 1], R[l])
                    W = dgemm(1.0, S[l - 2], W)
                    l -= 2
                else:
                    W = dgemm(1.0, R[l], W)
                    l -= 1
            U += W
            S.pop(j + b - 2, None)
        # 下のレベルへ出る率の和 (上のレベルを回って戻る分を含む)
        h = np.zeros(0)
        for l in range(min(j + b - 1, K), j, -1):
            h = R[l] @ (down[l] + h if h.size else down[l])
        r = down[j] + h if h.size else down[j].copy()
        LU = _gth_lu(U, r)
        if j > 0:
            R[j] = _right_solve(np.array(block(j - 1, j).toarray(), order="F"), LU)
            if j >= b:
                # R_j Q_{j,j-b} (疎行列との積)
                Z[j] = np.asfortranarray((block(j, j - b).T @ R[j].T).T)
        else:
            lu0 = LU

    # レベル 0: x (-U_0) = 0. 最後の状態の軸は 0 なので x L = e_last
    D0 = off[1]
    e = np.zeros((1, D0), order="F")
    e[0, -1] = 1.0
    x = np.empty(Q.shape[0])
    x[:D0] = dtrsm(1.0, lu0, e, side=1, lower=1, diag=1)[0]
    for j in range(1, K + 1):
        x[off[j]:off[j + 1]] = x[off[j - 1]:off[j]] @ R[j]
    return x / x.sum()
