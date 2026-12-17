"""生成行列 Q の構築.

遷移の種類ごとに, 全状態 (i, j, F) からの遷移先と率を配列でまとめて計算し, 疎行列を組み立てる.
COO 形式で組んでから CSR に変換 (scipy.sparse の推奨方法).

遷移の分類:
    1. 到着 (j < K):        (i, j, F) -> (i, j+1, F')  率 C1[F, F']
                             (j = K では到着ブロック. C1 の F'≠F 位相遷移のみ保持)
    2. バッチサービス完了:   (i, j, F) -> (i, j-b, F)   率 B(i,j) * mu
    3. セットアップ完了:     (i, j, F) -> (i+1, j, F)   率 S(i,j) * alpha
    4. Delayoff タイムアウト: (i, j, F) -> (i-1, j, F)   率 I(i,j) * beta
    5. MMPP 内部遷移:        (i, j, F) -> (i, j, F')    率 C0[F, F'] (F' != F)
"""
import numpy as np
from scipy.sparse import csr_matrix


# ============================================================
# 補助関数 (Busy/Idle/Setup/Off サーバー数)
#
# i, j は整数でも numpy の整数配列でもよい (配列なら要素ごとに計算する).
# ============================================================

def busy_servers(i: int, j: int, b: int) -> int:
    """処理中サーバー数 B(i,j) = min(i, floor(j/b)).

    バッチを持っているサーバーの数. フルバッチ方式のため
    floor(j/b) 個の完全なバッチが待機中. それを処理できるサーバーは
    アクティブサーバー i 個までに制限される.
    """
    return np.minimum(i, j // b)


def idle_servers(i: int, j: int, b: int) -> int:
    """アイドル (Delayoff 中) サーバー数 I(i,j) = i - B(i,j).

    アクティブだがバッチを持っていないサーバー.
    Delayoff タイマーが動作中.
    """
    return i - busy_servers(i, j, b)


def setup_servers(i: int, j: int, b: int, c: int) -> int:
    """セットアップ中サーバー数 S(i,j) = max(0, min(c, floor(j/b)) - i).

    現在の待機バッチ数 floor(j/b) を処理するために必要なサーバー数と
    現在アクティブな i を比較. 不足分をセットアップ中とする.
    ただしサーバー総数 c を超えない.
    """
    target = np.minimum(c, j // b)
    return np.maximum(0, target - i)


def off_servers(i: int, j: int, b: int, c: int) -> int:
    """オフサーバー数 = c - i - S(i,j).

    完全にオフ (電源断) のサーバー数.
    """
    return c - i - setup_servers(i, j, b, c)


class TransitionBuilder:
    """生成行列の非対角成分を COO 形式 (行, 列, 値の配列) で積み, CSR にする.

    add(src, dst, rate) で遷移 src -> dst をまとめて追加する. 対角成分は to_csr() で
    行ごとの率の和の符号を変えたものにする. 同じ (行, 列) への重複は足し合わせる.
    ベースモデルと Predictive (mmpp_predictive.generator) の両方の生成行列で使う.
    """

    def __init__(self, N: int):
        self.N = N
        self.rows = []
        self.cols = []
        self.vals = []

    def add(self, src, dst, rate) -> None:
        """遷移 src -> dst (率 rate) を追加. 引数は互いにブロードキャストできる配列かスカラー.

        率が 0 以下か src == dst の要素は捨てる. 起こらない遷移は率を 0 にして渡せばよく,
        そのときの dst は範囲外でもよい.
        """
        src, dst, rate = np.broadcast_arrays(src, dst, rate)
        keep = (rate > 0) & (src != dst)
        self.rows.append(src[keep])
        self.cols.append(dst[keep])
        self.vals.append(rate[keep])

    def to_csr(self) -> csr_matrix:
        """COO -> CSR (同一 (row, col) への重複エントリを集約)."""
        rows = np.concatenate(self.rows)
        cols = np.concatenate(self.cols)
        vals = np.concatenate(self.vals).astype(float)
        exit_rate = np.bincount(rows, weights=vals, minlength=self.N)
        diag = np.flatnonzero(exit_rate)
        Q = csr_matrix(
            (np.concatenate([vals, -exit_rate[diag]]),
             (np.concatenate([rows, diag]), np.concatenate([cols, diag]))),
            shape=(self.N, self.N),
        )
        Q.sum_duplicates()
        return Q


# ============================================================
# Q 行列構築 (メイン関数)
# ============================================================

def build_generator(params) -> csr_matrix:
    """MMPP/M/c/SET-BATCH/delayoff の生成行列 Q を疎行列として構築.

    Args:
        params: ModelParameters インスタンス.

    Returns:
        Q: (N, N) の scipy.sparse.csr_matrix 形式の生成行列.

    Notes:
        - 各行の和は 0 (生成行列の性質).
        - 非対角成分は非負, 対角成分は非正.
        - ブロック帯構造 (帯幅 (b+1) * D).
    """
    D, D_M = params.D, params.D_M
    c, K, b = params.c, params.K, params.b
    C0, C1 = params.C0, params.C1

    def idx(i, j, F):
        """StateSpace.index と同じ j-major の番号 (配列用. 範囲は調べない)."""
        return j * D + i * D_M + F

    # 全 (j, i) の格子
    j, i = np.ogrid[:K + 1, :c + 1]
    B = busy_servers(i, j, b)
    I = idle_servers(i, j, b)
    S = setup_servers(i, j, b, c)

    builder = TransitionBuilder(params.N)
    for F in range(D_M):
        src = idx(i, j, F)

        # --- 1. 到着: (i, j, F) -> (i, j+1, F') ---
        # j = K では到着ブロック. C1 の非対角成分 (F' != F) は "位相遷移を伴う到着 attempt"
        # として位相のみ更新する遷移を残す. C1[F, F] (位相不変の到着) は自己ループとなり,
        # builder.add が捨てる.
        for Fp in range(D_M):
            builder.add(src, idx(i, np.minimum(j + 1, K), Fp), C1[F, Fp])

        # --- 2. バッチサービス完了 (B > 0 なら j >= b) ---
        builder.add(src, idx(i, j - b, F), B * params.mu)

        # --- 3. セットアップ完了 (S > 0 なら i < c) ---
        builder.add(src, idx(i + 1, j, F), S * params.alpha)

        # --- 4. Delayoff タイムアウト (I > 0 なら i > 0) ---
        builder.add(src, idx(i - 1, j, F), I * params.beta)

        # --- 5. MMPP 内部遷移 (F' != F) ---
        for Fp in range(D_M):
            if Fp != F:
                builder.add(src, idx(i, j, Fp), C0[F, Fp])

    return builder.to_csr()
