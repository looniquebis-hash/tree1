"""Подготовка набора данных: python src/download_data.py --variant V3 --source <путь или URL>.

Набор данных скачивается вручную со страницы Kaggle (адрес указан в VARIANTS), затем скрипт
кладёт его в data/ и проверяет размер таблицы и наличие целевой переменной.
"""
import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
VARIANTS = {"V3": {"file": "credit_card_fraud_2026.csv", "shape": (20000, 26), "target": "is_fraud",
                   "page": "https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026"}}


def check(path, shape, target):
    df = pd.read_csv(path)
    if df.shape != shape or target not in df:
        raise ValueError(f"Неожиданный файл: размер {df.shape}, ожидался {shape}, цель {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="V3", choices=VARIANTS)
    parser.add_argument("--source", help="путь к CSV или прямая ссылка на него")
    args = parser.parse_args()
    spec = VARIANTS[args.variant]
    target = DATA / spec["file"]
    if args.source:
        if args.source.startswith(("http://", "https://")):
            urllib.request.urlretrieve(args.source, target)
        else:
            shutil.copy(args.source, target)
    if not target.exists():
        sys.exit(f"Файла {target} нет.\nСкачайте его: {spec['page']}\n"
                 f"и запустите скрипт с --source <путь к {spec['file']}>")
    check(target, spec["shape"], spec["target"])
    print(f"Готово: {target}")


if __name__ == "__main__":
    main()
