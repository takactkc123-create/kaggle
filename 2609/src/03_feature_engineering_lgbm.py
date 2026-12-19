"""LightGBM 用の特徴量を作る関数。

ここには関数と定数だけを置く。実行は `04_model_train_and_evaluate_lgbm.py` が行う。

- Target Encoding は fold の学習行だけで作る(`target_encode_fold`)。学習行自身の値も、
  内側の分割で自分を含まない行から集計する
- Count Encoding は目的変数を使わないので、fold の前に train と test を合わせて数える
- キー用のフレーム(`make_key_frame`)では、集計を速くするためカテゴリ列を整数コードにする。
  モデルに渡すカテゴリ列は category 型のまま
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TARGET = "Will_Buy_EV"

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

# --------------------------------------------------------------------------
# 1. 読み込みと型の変換
# --------------------------------------------------------------------------
# train.csv と test.csv を読み込む
def load_data(data_dir: str = "data"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    return train, test


# カテゴリ列を train・test 共通の水準で category 型にする
def make_categorical(train: pd.DataFrame, test: pd.DataFrame, cols=None):
    cols = CATEGORICAL_COLS if cols is None else cols
    train = train.copy()
    test = test.copy()
    for c in cols:
        categories = pd.concat([train[c], test[c]]).astype("category").cat.categories
        train[c] = pd.Categorical(train[c], categories=categories)
        test[c] = pd.Categorical(test[c], categories=categories)
    return train, test


# 13 列すべてを値のまま整数キーにしたフレームを作る
def make_key_frame(train: pd.DataFrame, test: pd.DataFrame):
    """数値列は丸めず、値そのものをキーにする(厳密値 Target Encoding のため)。カテゴリ列は整数コードにする。"""
    keys_tr = pd.DataFrame(index=train.index)
    keys_te = pd.DataFrame(index=test.index)
    for c in NUMERIC_COLS:
        keys_tr[c] = train[c].to_numpy()
        keys_te[c] = test[c].to_numpy()
    for c in CATEGORICAL_COLS:
        cats = pd.concat([train[c], test[c]]).astype("category").cat.categories
        keys_tr[c] = pd.Categorical(train[c], categories=cats).codes.astype("int16")
        keys_te[c] = pd.Categorical(test[c], categories=cats).codes.astype("int16")
    return keys_tr, keys_te


# --------------------------------------------------------------------------
# 1b. digit features(数値を桁ごとの列にばらす)
# --------------------------------------------------------------------------
DIGIT_K = list(range(-4, 4))  # 10^-4 .. 10^3


# 数値列を桁ごとの列(digit features)にばらす
def add_digit_features(
    df: pd.DataFrame, cols=None, ks=None, keep: list | None = None
) -> pd.DataFrame:
    """数値列ごとに、桁 k の数字 `(x // 10**k) % 10` を int8 の列にする。

    既定のビン数(255)では、年収の約 13,000 種類の値が 1 区間に約 52 種類ずつまとめられ、値ごとの違いが見えない。
    桁を別の列にすると、木は値を細かく見分けられる。

    値が一定の桁(整数の列の小数第4位など)は落とす。`keep` に列名を渡すと、その列だけを作る
    (train と test で同じ列にそろえるため)。
    """
    cols = NUMERIC_COLS if cols is None else cols
    ks = DIGIT_K if ks is None else ks
    out = {}
    for c in cols:
        x = df[c].fillna(0).to_numpy(dtype="float64")
        for k in ks:
            name = f"{c}_digit{k}"
            if keep is not None and name not in keep:
                continue
            scaled = x * (10.0 ** (-k))
            arr = np.mod(np.floor(scaled + 1e-9), 10.0).astype("int8")
            if keep is None and arr.min() == arr.max():  # 値が一定の桁は役に立たない
                continue
            out[name] = arr
    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------
# 1c. Smooth Keys(数値を粗く丸めたキー)
# --------------------------------------------------------------------------
# 年収・通勤距離を粗く丸めたキー(Smooth Keys)を追加する
def add_smooth_keys(keys: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """丸めない値のキーはそのまま残し、人数が多く購入率が安定する粗いキーを加える。

    年収は整数なので、1 刻みで丸めても値そのもののキーと同じになる。そのため 10 刻みから作る。
    """
    keys = keys.copy()
    inc = df["Annual_Income_USD"].fillna(0).to_numpy(dtype="float64")
    km = df["Daily_Commute_km"].fillna(0).to_numpy(dtype="float64")
    keys["sk_inc10"] = np.floor(inc / 10.0).astype("int32")
    keys["sk_inc100"] = np.floor(inc / 100.0).astype("int32")
    keys["sk_inc1000"] = np.floor(inc / 1000.0).astype("int32")
    keys["sk_commute"] = np.floor(km).astype("int32")
    return keys


SMOOTH_KEYS = ["sk_inc10", "sk_inc100", "sk_inc1000", "sk_commute"]


# --------------------------------------------------------------------------
# 2. Count Encoding(目的変数を使わないので train + test で数える)
# --------------------------------------------------------------------------
# 1 列または複数列のキーを 1 本の系列にする
def _key_series(frame: pd.DataFrame, key):
    if isinstance(key, str):
        return frame[key]
    codes = None
    for c in key:
        v = frame[c]
        codes = v.astype(str) if codes is None else codes + "_" + v.astype(str)
    return codes


# キーの値ごとの出現回数を列にする(train と test をまとめて数える)
def count_encode(keys_tr: pd.DataFrame, keys_te: pd.DataFrame, keys, freq: bool = True):
    """(train 用, test 用)の DataFrame を返す。freq=True なら、回数ではなく全体に対する割合にする。"""
    out_tr = pd.DataFrame(index=keys_tr.index)
    out_te = pd.DataFrame(index=keys_te.index)
    n_total = len(keys_tr) + len(keys_te)
    for key in keys:
        name = key if isinstance(key, str) else "X".join(key)
        s_tr = _key_series(keys_tr, key)
        s_te = _key_series(keys_te, key)
        vc = pd.concat([s_tr, s_te], ignore_index=True).value_counts()
        col = f"cnt_{name}"
        a = s_tr.map(vc).astype("float32")
        b = s_te.map(vc).astype("float32")
        if freq:
            a = a / n_total
            b = b / n_total
        out_tr[col] = a.to_numpy()
        out_te[col] = b.to_numpy()
    return out_tr, out_te


# --------------------------------------------------------------------------
# 3. Target Encoding(fold の学習行だけで作る)
# --------------------------------------------------------------------------
# キーごとの購入者数と行数を集計する
def _te_agg(key_s: pd.Series, y: np.ndarray):
    """平滑化の強さによらない部分なので、1 度だけ計算して使い回す。"""
    g = pd.DataFrame({"k": key_s.to_numpy(), "y": y}).groupby("k", observed=True)["y"]
    return g.agg(["sum", "count"])


# 集計から平滑化した購入率の対応表を作る
def _te_map_from_agg(agg: pd.DataFrame, prior: float, smooth):
    """キーごとの購入率を、人数が少ないほど全体の平均(prior)に寄せる。

    `smooth` が数値なら (購入者数 + prior * m) / (人数 + m)。大きいほど強く寄せる。
    `smooth="auto"` は sklearn の `TargetEncoder(smooth="auto")` と同じ決め方で、
    m = p_i(1 - p_i) / (p(1 - p))(p_i はキーの購入率、p は全体の購入率)。
    購入率が 0% や 100% に近いキーはほとんど寄せず、50% に近いキーほど寄せる。
    """
    cnt = agg["count"].to_numpy(dtype="float64")
    s = agg["sum"].to_numpy(dtype="float64")
    if isinstance(smooth, str):  # "auto"
        p_i = s / cnt
        var_i = p_i * (1.0 - p_i)
        var_y = prior * (1.0 - prior)
        m = var_i / var_y
    else:
        m = float(smooth)
    vals = (s + prior * m) / (cnt + m)
    return pd.Series(vals, index=agg.index)


# 平滑化の強さを列名用の文字列にする
def _smooth_tag(smooth) -> str:
    if isinstance(smooth, str):
        return smooth
    f = float(smooth)
    return str(int(f)) if f == int(f) else str(f)


# fold 内で Out-of-Fold の Target Encoding を作る
def target_encode_fold(
    keys_train_fold: pd.DataFrame,
    y_train_fold: np.ndarray,
    other_frames: list[pd.DataFrame],
    keys,
    smooth=20.0,
    n_inner: int = 5,
    seed: int = 42,
    suffix: bool | None = None,
):
    """学習行の値は、自分を含まない行の集計から作る。

    例外は寄せる先の全体の平均(prior)で、これだけは学習行すべてから計算する。

    keys_train_fold : 外側の fold の学習行のキー
    y_train_fold    : その行の目的変数(0/1)
    other_frames    : 学習行すべての集計を当てるフレーム(通常は [検証行, test])
    keys            : キーの列名。複数列の組み合わせはタプルで渡す

    返り値は (学習行の DataFrame, [other_frames ごとの DataFrame])。
    """
    smooths = smooth if isinstance(smooth, (list, tuple)) else [smooth]
    # 列名に平滑化の接尾辞(_sauto など)を付けるか。既定は平滑化が複数のときだけ
    multi = len(smooths) > 1 if suffix is None else suffix
    prior = float(y_train_fold.mean())
    te_tr = pd.DataFrame(index=keys_train_fold.index)
    te_others = [pd.DataFrame(index=f.index) for f in other_frames]

    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_splits = list(inner.split(np.zeros(len(y_train_fold)), y_train_fold))

    for key in keys:
        name = key if isinstance(key, str) else "X".join(key)
        s_fit = _key_series(keys_train_fold, key)
        arr = s_fit.to_numpy()
        cols = {
            sm: (f"te_{name}_s{_smooth_tag(sm)}" if multi else f"te_{name}")
            for sm in smooths
        }

        # --- 学習行: 内側の分割で、自分を含まない行から作る ---------------
        # 時間がかかるのは集計なので、内側の fold ごとに 1 度だけ行い、平滑化の各強さで使い回す
        vals = {sm: np.full(len(arr), prior, dtype="float32") for sm in smooths}
        for in_idx, out_idx in inner_splits:
            agg = _te_agg(pd.Series(arr[in_idx]), y_train_fold[in_idx])
            s_out = pd.Series(arr[out_idx])
            for sm in smooths:
                m = _te_map_from_agg(agg, prior, sm)
                vals[sm][out_idx] = (
                    s_out.map(m).fillna(prior).to_numpy(dtype="float32")
                )
        for sm in smooths:
            te_tr[cols[sm]] = vals[sm]

        # --- 検証行・test: 学習行すべての集計を当てる ---------------------
        agg_full = _te_agg(s_fit, y_train_fold)
        others_s = [_key_series(frame, key) for frame in other_frames]
        for sm in smooths:
            m_full = _te_map_from_agg(agg_full, prior, sm)
            for s, out in zip(others_s, te_others):
                out[cols[sm]] = s.map(m_full).fillna(prior).to_numpy(dtype="float32")

    return te_tr, te_others


# --------------------------------------------------------------------------
# 本番の構成(作る列の設計)
# --------------------------------------------------------------------------
# 値の種類（ユニーク値）が多い数値列。digit・Count・平滑化3種の Target Encoding はこの2列だけに作る
HIGH_CARD_NUMERIC = ["Annual_Income_USD", "Daily_Commute_km"]
TRIPLE_SMOOTHS = ["auto", 10.0, 100.0]
# EDA で見つかった唯一の交互作用: 自宅充電の可否 × 自宅近くの充電スタンド数
HOME_PAIR = ("Home_Charging_Possible", "Charging_Stations_Near_Home")


# 本番で作る Target Encoding の (キー, 平滑化) の一覧を返す。この順番がそのまま列の並び順になる
def te_plan():
    """数値列の順(値の種類が多い2列は平滑化3種、少ない5列は auto だけ)→ Smooth Keys 4本(3種)→ 組み合わせ1組(auto)。

    カテゴリ列には作らない(LightGBM はカテゴリのまま好きな組に分けられる)。
    列の並び順は学習結果に影響する(列サンプリングが列の位置で決まる)ので変えないこと。
    """
    plan = [(c, TRIPLE_SMOOTHS if c in HIGH_CARD_NUMERIC else ["auto"]) for c in NUMERIC_COLS]
    plan += [(k, TRIPLE_SMOOTHS) for k in SMOOTH_KEYS]
    plan.append((HOME_PAIR, ["auto"]))
    return plan


# キーごとに平滑化を変えて、fold 内で Out-of-Fold の Target Encoding を作る(plan の順に列を並べる)
def target_encode_plan(keys_train_fold, y_train_fold, other_frames, plan, n_inner: int = 5, seed: int = 42):
    """te_plan() のとおりに Target Encoding を作る。値は target_encode_fold と同じ(キーごとに独立に計算するため)。"""
    parts_fit, parts_other = [], [[] for _ in other_frames]
    for key, smooths in plan:
        a, bs = target_encode_fold(keys_train_fold, y_train_fold, other_frames, [key], smooth=list(smooths),
                                   n_inner=n_inner, seed=seed, suffix=True)
        parts_fit.append(a)
        for lst, b in zip(parts_other, bs):
            lst.append(b)
    return pd.concat(parts_fit, axis=1), [pd.concat(lst, axis=1) for lst in parts_other]
