"""既存の結果 CSV から実験 1〜4 の図だけを描き直す (定常分布の再計算はしない).

各実験スクリプト (experiment_*.py) の描画関数をそのまま呼び出し, CSV の行を渡す.
図の見た目だけを変えたときの再描画に使う. 実験 5・6 の図は, 各スクリプトのオプションで
CSV から描き直せる (compare_map.py --report, compare_map_mechanism.py --plot-only,
robustness_misspec_improve.py).

使用例:
    python scripts/replot_from_csv.py
    python scripts/replot_from_csv.py --csv-dir results --out-dir figures
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import experiment_1_traffic as e1  # noqa: E402
import experiment_2_delayoff as e2  # noqa: E402
import experiment_3_burstiness as e3  # noqa: E402
import experiment_4_K_sensitivity as e4  # noqa: E402

from mmpp_experiments.csvio import read_rows  # noqa: E402


def replot_exp1(csv_dir, out_dir):
    e1.plot(read_rows(os.path.join(csv_dir, e1.CSV_NAME)), out_dir)


def replot_exp2(csv_dir, out_dir):
    e2.plot(read_rows(os.path.join(csv_dir, e2.CSV_A)), out_dir)


def replot_exp3(csv_dir, out_dir):
    e3.plot_delta(read_rows(os.path.join(csv_dir, "experiment_3_delta.csv")), out_dir)
    e3.plot_r1(read_rows(os.path.join(csv_dir, "experiment_3_r1.csv")), out_dir)


def replot_exp4(csv_dir, out_dir):
    for phase in e4.PHASES:
        e4.plot(phase, read_rows(os.path.join(csv_dir, f"experiment_4_{phase}.csv")), out_dir)


REPLOTTERS = [replot_exp1, replot_exp2, replot_exp3, replot_exp4]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv-dir", default="results", help="読み込む CSV のディレクトリ")
    parser.add_argument("--out-dir", default="figures", help="図の出力ディレクトリ")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for fn in REPLOTTERS:
        print(f"\n##### {fn.__name__} #####")
        fn(args.csv_dir, args.out_dir)


if __name__ == "__main__":
    main()
