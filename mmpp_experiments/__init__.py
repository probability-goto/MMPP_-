"""数値実験のスクリプト (scripts/) で共通に使う部品.

モジュール:
    params:   共通のシステム規模, 対称 2 位相 MMPP の構築
    evaluate: ベースモデル / Predictive の 1 点を解き, 標準の列名の指標にする
    checks:   1 点の検査 (保存則, 流量バランス, 非負性) と DES のウォームアップの診断
    csvio:    CSV の読み書き (途中再開用の追記) と進捗ログ
    design:   実験 1〜4 で共通の設計
    map_point: 比較の地図 (実験 5) と実験 6 で共通の 1 点の計算と beta の格子
    irreducibility: 生成行列の既約性の確認
    plotting: 図の軸の書き方と 4 指標の図
"""
