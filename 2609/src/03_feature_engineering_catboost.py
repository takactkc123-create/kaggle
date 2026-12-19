"""CatBoost 用の特徴量を作る関数。

ここには関数と定数だけを置く。実行は `04_model_train_and_evaluate_catboost.py` が行う。

- Target Encoding は必ず fold の中で作る。検証行・test には学習行すべての集計を当て、
  学習行自身の値は、内側の分割で自分を含まない行から集計する
- 数値列も丸めず、値そのものをキーにする(厳密値 Target Encoding)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import CATEGORICAL_COLS, NUMERIC_COLS

# 値の種類が少ない数値列。文字列にしてカテゴリとして渡す(catify)
LOWCARD_NUM_COLS = [
    "Age",
    "Number_of_Cars_Owned",
    "Charging_Stations_Near_Home",
    "Charging_Stations_Near_Work",
    "Environmental_Concern_Level",
]

HIGHCARD_NUM_COLS = ["Annual_Income_USD", "Daily_Commute_km"]

# ---------------------------------------------------------------------------
# 1. digit features(数値を桁ごとの列にばらす)
# ---------------------------------------------------------------------------

DIGIT_KS = list(range(-4, 4))  # 10^-4 .. 10^3


def add_digits(
    df: pd.DataFrame, cols: list[str] | None = None, ks: list[int] | None = None
) -> list[str]:
    """数値列を桁ごとの列(digit features)にして df に追加し、列名を返す。

    小数の誤差で桁がずれないよう、1 万倍して整数にしてから計算する。
    `cast_to_str` で文字列になる前に呼ぶこと。
    """
    cols = NUMERIC_COLS if cols is None else cols
    ks = DIGIT_KS if ks is None else ks
    new: list[str] = []
    for col in cols:
        x = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
        scaled = np.rint(x * 10_000).astype(np.int64)  # 小数第4位までを整数で持つ
        for k in ks:
            name = f"{col}_d{k}"
            df[name] = ((scaled // (10 ** (k + 4))) % 10).astype("int8")
            new.append(name)
    return new


def drop_constant(frames: list[pd.DataFrame], cols: list[str]) -> list[str]:
    """すべてのフレームで値が一定の列を落とし、残った列名を返す。"""
    kept: list[str] = []
    for col in cols:
        if any(frame[col].nunique(dropna=False) > 1 for frame in frames):
            kept.append(col)
        else:
            for frame in frames:
                frame.drop(columns=[col], inplace=True)
    return kept


# ---------------------------------------------------------------------------
# 2. Smooth Keys(数値を粗く丸めたキー)
# ---------------------------------------------------------------------------

SMOOTH_KEY_SPECS = [
    ("sk_inc_1", "Annual_Income_USD", 1.0),
    ("sk_inc_100", "Annual_Income_USD", 100.0),
    ("sk_inc_1000", "Annual_Income_USD", 1000.0),
    ("sk_com_1", "Daily_Commute_km", 1.0),
]


def add_smooth_keys(df: pd.DataFrame, specs=None) -> list[str]:
    """年収・通勤距離を粗く丸めたキー(Smooth Keys)を df に追加し、列名を返す。"""
    new: list[str] = []
    for name, src, scale in (SMOOTH_KEY_SPECS if specs is None else specs):
        x = pd.to_numeric(df[src], errors="coerce").fillna(0.0)
        df[name] = np.floor(x / scale).astype("int64")
        new.append(name)
    return new


# ---------------------------------------------------------------------------
# 3. Target Encoding(fold の学習行だけで作る)
# ---------------------------------------------------------------------------

def _te_agg(keys: pd.Series, y: np.ndarray) -> pd.DataFrame:
    """キーごとの購入者数と行数を集計する。平滑化の強さによらないので使い回す。"""
    return pd.DataFrame({"k": keys.to_numpy(), "y": y}).groupby("k")["y"].agg(
        ["sum", "count"]
    )


def _smooth_tag(smooth: float) -> str:
    """平滑化の強さを列名用の文字列にする。"""
    return f"{smooth:g}".replace(".", "p")


def target_encode(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    y_tr: np.ndarray,
    cols: list[str],
    smooth: float = 20.0,
    smooths: list[float] | None = None,
    n_inner: int = 5,
    seed: int = 42,
    drop_source: bool = False,
    always_tag: bool = False,
) -> list[str]:
    """fold 内で Target Encoding の列を作って 3 つのフレームに追加し、列名を返す。

    tr は自分を含まない行の集計(Out-of-Fold)、va・te は tr 全体の集計から作る。
    例外は寄せる先の全体平均(prior)で、tr 全体から計算する。
    `smooths` に複数の強さを渡すと、強さごとに 1 列ずつ作る。
    """
    levels = [smooth] if not smooths else list(smooths)
    prior = float(y_tr.mean())
    new: list[str] = []

    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_splits = list(inner.split(np.zeros(len(tr)), y_tr))

    for col in cols:
        keys_tr = tr[col].astype(str)
        keys_va = va[col].astype(str)
        keys_te = te[col].astype(str)
        names = [
            f"te_{col}" if len(levels) == 1 and not always_tag else f"te{_smooth_tag(s)}_{col}"
            for s in levels
        ]

        # --- 検証行・test: 学習行すべての集計を当てる
        full_agg = _te_agg(keys_tr, y_tr)
        for s, name in zip(levels, names):
            m = (full_agg["sum"] + prior * s) / (full_agg["count"] + s)
            va[name] = keys_va.map(m).astype("float64").fillna(prior)
            te[name] = keys_te.map(m).astype("float64").fillna(prior)

        # --- 学習行: 内側の分割で、自分を含まない行から作る
        oof = {name: np.full(len(tr), prior, dtype="float64") for name in names}
        for in_idx, out_idx in inner_splits:
            agg = _te_agg(keys_tr.iloc[in_idx], y_tr[in_idx])
            keys_out = keys_tr.iloc[out_idx]
            for s, name in zip(levels, names):
                m = (agg["sum"] + prior * s) / (agg["count"] + s)
                vals = keys_out.map(m).astype("float64").to_numpy()
                oof[name][out_idx] = np.where(np.isnan(vals), prior, vals)
        for name in names:
            tr[name] = oof[name]
        new += names

    if drop_source:
        for col in cols:
            for frame in (tr, va, te):
                frame.drop(columns=[col], inplace=True)

    return new


# ---------------------------------------------------------------------------
# 4. catify(値の種類が少ない数値列をカテゴリにする)
# ---------------------------------------------------------------------------

def cast_to_str(frames: list[pd.DataFrame], cols: list[str]) -> None:
    """列を文字列にして、cat_features に渡せる形にする(catify)。"""
    for frame in frames:
        for col in cols:
            frame[col] = frame[col].astype(str)


# ---------------------------------------------------------------------------
# 本番の構成(作る列の設計)
# ---------------------------------------------------------------------------
TRIPLE_SMOOTHS = [10.0, 20.0, 100.0]
# digit を作る列。保有台数・環境意識は 1 の位だけになる(catify した元の列を、数値として見る唯一の列)
DIGIT_COLS = HIGHCARD_NUM_COLS + ["Number_of_Cars_Owned", "Environmental_Concern_Level"]
# Smooth Keys。年収 /1 は年収そのものと同じキーになるので作らない
PROD_SMOOTH_KEY_SPECS = [spec for spec in SMOOTH_KEY_SPECS if spec[0] != "sk_inc_1"]


def te_plan(smooth_key_names):
    """本番で作る Target Encoding の (キー, 平滑化) の一覧を返す。

    カテゴリ列には作らない(CatBoost が cat_features の購入率を内部で計算するため)。
    この順番が列の並び順になり、学習結果に影響する(ビン数を列の位置で指定する)ので変えないこと。
    """
    plan = [(c, TRIPLE_SMOOTHS if c in HIGHCARD_NUM_COLS else [20.0]) for c in NUMERIC_COLS]
    plan += [(k, TRIPLE_SMOOTHS) for k in smooth_key_names]
    return plan


def target_encode_plan(tr, va, te, y_tr, plan, n_inner: int = 5, seed: int = 42) -> list[str]:
    """te_plan() の順に Target Encoding を作る。値は target_encode と同じ。"""
    new: list[str] = []
    for col, smooths in plan:
        new += target_encode(tr, va, te, y_tr, [col], smooths=list(smooths), n_inner=n_inner, seed=seed,
                             always_tag=True)
    return new
