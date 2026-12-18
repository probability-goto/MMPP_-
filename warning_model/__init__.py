"""前兆フェーズ W を加えた 3 相 MMPP のモデル (段階 1: 実装と検証, 段階 2: 試験計算).

フェーズ: F = 0 (閑散期), 1 (バースト期), 2 (前兆フェーズ W). p_MD = 1 のときは F = 2 を除いた 2 相.

モジュール:
    arrival:    3 相 MMPP (C0, C1) の構築
    generator:  ② phase と ③ warn の生成行列 (① base は既存の mmpp をそのまま使う)
    block_gth:  レベル j のブロック帯構造を使う GTH 法 (引き算なし)
    evaluate:   ①②③ の 1 点の計算 (性能指標は既存の Metrics)
    des:        離散事象シミュレーション (解析とは独立に規則を書いたもの)
    verify:     段階 1 の検証 V1〜V6   -> verification.md
    pilot:      段階 2 の試験計算      -> pilot_raw.csv
    polish:     探索の確認 (補助計算)  -> pilot_polish.csv
    recheck:    最良点を既存の GTH で解き直す -> verification/pilot_recheck.csv
    summarize:  段階 2 の集計          -> pilot_best.csv, pilot_summary.md
    plot_pilot: 段階 2 の図            -> figures/

リポジトリの直下で python -m warning_model.<モジュール> として, 上の順に実行する.
計算 (pilot, polish) は 1 点ごとに CSV に追記し, 計算済みの点を飛ばして再開する.
図だけを作り直すときは plot_pilot を実行する (pilot_best.csv だけを読む).
"""
