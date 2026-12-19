"""全モデルで共通の定数と、データの読み込み・fold の分け方・結果の保存。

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


# OOF 予測・test 予測・提出ファイルを保存する
def save_predictions(name: str, test_id, oof, test_pred) -> None:
    """oof/oof_<name>.npy・oof/pred_<name>.npy・submit/submission_<name>.csv に書く。"""
    for d in ("oof", "submit"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    np.save(os.path.join(ROOT, "oof", f"oof_{name}.npy"), oof)
    np.save(os.path.join(ROOT, "oof", f"pred_{name}.npy"), test_pred)
    pd.DataFrame({ID: test_id, TARGET: test_pred}).to_csv(
        os.path.join(ROOT, "submit", f"submission_{name}.csv"), index=False)
    print(f"saved oof/oof_{name}.npy, oof/pred_{name}.npy, submit/submission_{name}.csv", flush=True)


# 特徴量の重要度を、全列の CSV と上位 40 列の棒グラフにして保存する
def save_importance(name: str, columns, values, title: str, xlabel: str) -> None:
    """importance/importance_<name>.csv・.png に書く。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.join(ROOT, "importance"), exist_ok=True)
    imp = pd.Series(values, index=columns).sort_values(ascending=False)
    imp.to_csv(os.path.join(ROOT, "importance", f"importance_{name}.csv"))

    top = imp.head(40)[::-1]   # 棒グラフは下から描くので、小さい順に並べ直す
    fig, ax = plt.subplots(figsize=(10, max(5, 0.28 * len(top))))
    ax.barh(top.index, top.to_numpy(), color="#2f7ed8")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "importance", f"importance_{name}.png"), dpi=130)
    plt.close(fig)
    print(f"saved importance/importance_{name}.csv, importance/importance_{name}.png", flush=True)
