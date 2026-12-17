"""CSV の読み書きと進捗ログ.

長い実験は 1 点ごとに CSV へ追記し, 中断しても計算済みの点を飛ばして再開できるようにする.
"""
import csv
import os
from datetime import datetime
from typing import Iterable, List, Sequence


def read_rows(path: str) -> List[dict]:
    """CSV を辞書のリストで読む (ファイルがなければ空)."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(path: str, fieldnames: Sequence[str], row: dict,
               extrasaction: str = "raise") -> None:
    """CSV に 1 行追記する (ファイルがなければヘッダも書く)."""
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction=extrasaction)
        if new:
            w.writeheader()
        w.writerow(row)


def write_csv(path: str, fieldnames: Sequence[str], rows: Iterable[dict],
              extrasaction: str = "raise") -> None:
    """ヘッダと全行を書く (既存のファイルは置き換える). 行にない列は空欄にする."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction=extrasaction)
        w.writeheader()
        w.writerows(rows)


def log_line(path: str, msg: str) -> None:
    """時刻を付けた 1 行をログファイルに追記し, 標準出力にも出す."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)
