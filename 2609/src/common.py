"""全モデルで共通の定数と、データの読み込み・fold の分け方。

ここを 1 か所にしておくことで、「すべてのモデルが同じ行・同じ fold で学習・評価している」ことを保証する。
アンサンブル(06)と DeLong 検定(07)は、この前提がそろっていないと成り立たない。

`01_eda.py` と `02_baseline_*.py` は、1 ファイルだけで読めるように、ここを使わず書いている。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ID = "id"
TARGET = "Will_Buy_EV"

# 元のデータの 13 列。並び順は学習結果に影響するので変えないこと
NUMERIC_COLS = [
    "Age",
    "Annual_Income_USD",
    "Daily_Commute_km",
    "Number_of_Cars_Owned",
    "Charging_Stations_Near_Home",
    "Charging_Stations_Near_Work",
    "Environmental_Concern_Level",
]
CATEGORICAL_COLS = [
    "Gender",
    "City_Type",
    "Current_Car_Type",
    "Home_Charging_Possible",
    "Subsidy_Available",
    "Range_Anxiety_Level",
]

# fold の分け方。全モデル共通で、変更禁止
N_SPLITS = 5
SEED = 42

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


# train.csv と test.csv を読み込む
def load_data():
    return pd.read_csv(os.path.join(DATA_DIR, "train.csv")), pd.read_csv(os.path.join(DATA_DIR, "test.csv"))


# 目的変数の Yes / No を 1 / 0 にする
def encode_target(train: pd.DataFrame) -> pd.Series:
    return (train[TARGET] == "Yes").astype(int)


# 目的変数だけを読み込む(保存済みの予測を評価するとき用)
def load_target() -> np.ndarray:
    return encode_target(pd.read_csv(os.path.join(DATA_DIR, "train.csv"), usecols=[TARGET])).to_numpy()


# 5 つの fold の (学習行の番号, 検証行の番号) を返す
def make_folds(y) -> list[tuple[np.ndarray, np.ndarray]]:
    """購入率が各 fold でそろうように分ける。分け方は y の並びだけで決まる。"""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), y))
