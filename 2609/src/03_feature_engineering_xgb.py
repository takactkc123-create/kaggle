"""XGBoost 用の特徴量を作る関数。

ここには関数と定数だけを置く。実行は `04_model_train_and_evaluate_xgb.py` が行う。

1. fold によらないもの(digit・Count Encoding・Smooth Keys・カテゴリの整数コード化)
   目的変数を使わないので、fold の前に作ってよい
2. fold ごとに作るもの(Target Encoding: `fit_apply_te_cv_nested_plan`)
   fold の学習行だけで作り、検証行と test に当てる。学習行自身の値も、内側の分割で
   自分を含まない行から作る
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import CATEGORICAL_COLS, NUMERIC_COLS

# ---------------------------------------------------------------------------
# 1. カテゴリ列
# ---------------------------------------------------------------------------


def as_ordinal(tr: pd.DataFrame, te: pd.DataFrame, cols):
    """カテゴリ列を整数コードにする。XGBoost には数値の列として渡す。"""
    tr = tr.copy()
    te = te.copy()
    for c in cols:
        cats = pd.concat([tr[c].astype(str), te[c].astype(str)]).astype("category").cat.categories
        mapping = {v: i for i, v in enumerate(cats)}
        tr[c] = tr[c].astype(str).map(mapping).astype("int16")
        te[c] = te[c].astype(str).map(mapping).astype("int16")
    return tr, te


# ---------------------------------------------------------------------------
# 2. Count Encoding(目的変数を使わないので train + test で数える)
# ---------------------------------------------------------------------------


def add_count_encoding(tr, te, src_tr, src_te, cols, as_frequency=True, suffix="_ce"):
    """値ごとの出現回数(as_frequency=True なら割合)の列を、train と test を合わせて数えて追加する。"""
    tr = tr.copy()
    te = te.copy()
    n_total = len(src_tr) + len(src_te)
    for c in cols:
        both = pd.concat([src_tr[c].astype(str), src_te[c].astype(str)], ignore_index=True)
        counts = both.value_counts()
        if as_frequency:
            counts = counts / n_total
        tr[f"{c}{suffix}"] = src_tr[c].astype(str).map(counts).astype("float32")
        te[f"{c}{suffix}"] = src_te[c].astype(str).map(counts).astype("float32")
    return tr, te


# ---------------------------------------------------------------------------
# 2b. digit features(数値を桁ごとの列にばらす)
# ---------------------------------------------------------------------------

DIGIT_KS = tuple(range(-4, 4))  # 10^-4 〜 10^3 の 8 桁


def digit_block(df: pd.DataFrame, cols, ks=DIGIT_KS) -> pd.DataFrame:
    """列ごとに、桁 k の数字 `(x // 10**k) % 10` を作る。

    小数の誤差で桁がずれないよう、1 万倍して整数にしてから計算する。
    """
    out = {}
    for c in cols:
        iv = np.rint(df[c].fillna(0).astype("float64").values * 10_000).astype("int64")
        for k in ks:
            out[f"{c}_d{k}"] = (iv // (10 ** (k + 4))) % 10
    return pd.DataFrame(out, index=df.index).astype("int8")


def add_digit_features(tr, te, src_tr, src_te, cols=None, ks=DIGIT_KS, drop_constant=True):
    """数値列を桁ごとの列(digit features)にして追加する。値が一定の桁は既定で落とす。"""
    cols = NUMERIC_COLS if cols is None else cols
    dtr = digit_block(src_tr, cols, ks)
    dte = digit_block(src_te, cols, ks)
    if drop_constant:
        keep = [c for c in dtr.columns if dtr[c].nunique() > 1 or dte[c].nunique() > 1]
        dtr, dte = dtr[keep], dte[keep]
    return (
        pd.concat([tr.reset_index(drop=True), dtr.reset_index(drop=True)], axis=1),
        pd.concat([te.reset_index(drop=True), dte.reset_index(drop=True)], axis=1),
    )


# ---------------------------------------------------------------------------
# 2c. Smooth Keys(数値を粗く丸めたキー)
# ---------------------------------------------------------------------------

# 年収は整数なので、1 刻みで丸めると値そのもののキーと同じになる。そのため 100 刻みから作る
SMOOTH_KEY_SPECS = (
    # (キーの名前, 元の列, 刻み)
    ("inc_f100", "Annual_Income_USD", 100),
    ("inc_f1000", "Annual_Income_USD", 1000),
    ("inc_f10000", "Annual_Income_USD", 10000),
    ("commute_f1", "Daily_Commute_km", 1),  # floor(commute)
)


def _smooth_key_block(src: pd.DataFrame, specs) -> pd.DataFrame:
    """1 列を指定の刻みで丸めたキーを作る。"""
    out = {}
    for name, col, div in specs:
        v = src[col].astype("float64").values
        out[name] = np.floor(v / div).astype("int64")
    return pd.DataFrame(out, index=src.index)


def make_smooth_keys(src_tr, src_te, specs=SMOOTH_KEY_SPECS):
    """年収・通勤距離を粗く丸めたキー(Smooth Keys)を、モデルに渡す列とは別のフレームで返す。"""
    return _smooth_key_block(src_tr, specs), _smooth_key_block(src_te, specs)


# ---------------------------------------------------------------------------
# 3. Target Encoding(平滑化の強さごとに別の列にする)
# ---------------------------------------------------------------------------


def _smooth_tag(sm):
    """平滑化の強さを列名用の文字列にする。"""
    if sm == "auto":
        return "a"
    f = float(sm)
    return str(int(f)) if f == int(f) else str(f).replace(".", "p")


def prepare_te_codes(src_tr, src_te, cols):
    """Target Encoding のキー列を、train・test 共通の整数コードにする。

    fold ごとの集計が numpy だけで済み、groupby や map の繰り返しより約 30 倍速い。
    目的変数を使わないのでリークしない。
    """
    n_tr = len(src_tr)
    codes_tr, codes_te, ncats = {}, {}, {}
    for c in cols:
        both = pd.concat([src_tr[c], src_te[c]], ignore_index=True)
        codes, uniques = pd.factorize(both, sort=False)
        codes = codes.astype("int32")
        codes_tr[c] = codes[:n_tr]
        codes_te[c] = codes[n_tr:]
        ncats[c] = len(uniques)
    return codes_tr, codes_te, ncats


def _encode_one_column(codes, y, ncat, smoothings, prior, y_var, min_samples):
    """1 列について、平滑化ごとの購入率の配列(添字はコード)を作る。学習行にないコードは全体平均にする。"""
    cnt = np.bincount(codes, minlength=ncat).astype("float64")
    s = np.bincount(codes, weights=y, minlength=ncat)
    safe_cnt = np.maximum(cnt, 1.0)
    mean_cat = s / safe_cnt
    seen = cnt > 0
    out = []
    for sm in smoothings:
        if sm == "auto":
            var_cat = mean_cat * (1.0 - mean_cat)
            denom = y_var * cnt + var_cat
            lam = np.where(denom > 0, (y_var * cnt) / np.where(denom > 0, denom, 1.0), 0.0)
            enc = lam * mean_cat + (1.0 - lam) * prior
        else:
            m = float(sm)
            enc = (s + prior * m) / (cnt + m)
        enc = np.where(seen, enc, prior)
        if min_samples > 1:
            enc = np.where(cnt >= min_samples, enc, prior)
        out.append(enc.astype("float32"))
    return out


def fit_apply_te_cv_nested_multi(
    codes_tr,
    codes_te,
    ncats,
    y,
    cols,
    train_idx,
    valid_idx,
    smoothings=(20.0,),
    min_samples=1,
    n_inner=5,
    seed=42,
):
    """fold 内で Target Encoding を作り、(学習行, 検証行, test) を返す。

    学習行は自分を含まない行の集計(Out-of-Fold)、検証行・test は学習行すべての集計から作る。
    `codes_tr` などは `prepare_te_codes` が作った整数コード。
    """
    from sklearn.model_selection import StratifiedKFold

    y_arr = np.asarray(y, dtype="float64")
    fit_y = y_arr[train_idx]
    n_fit = len(train_idx)
    n_out = len(cols) * len(smoothings)
    out_names = [f"{c}_te{_smooth_tag(sm)}" for c in cols for sm in smoothings]

    fit_codes = {c: codes_tr[c][train_idx] for c in cols}
    va_codes = {c: codes_tr[c][valid_idx] for c in cols}

    te_train = np.zeros((n_fit, n_out), dtype="float32")
    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    for in_tr, in_va in inner.split(np.zeros((n_fit, 1)), fit_y):
        y_in = fit_y[in_tr]
        prior = float(y_in.mean())
        y_var = float(y_in.var())
        j = 0
        for c in cols:
            cc = fit_codes[c]
            for arr in _encode_one_column(
                cc[in_tr], y_in, ncats[c], smoothings, prior, y_var, min_samples
            ):
                te_train[in_va, j] = arr[cc[in_va]]
                j += 1

    prior = float(fit_y.mean())
    y_var = float(fit_y.var())
    te_valid = np.zeros((len(valid_idx), n_out), dtype="float32")
    te_test = np.zeros((len(codes_te[cols[0]]), n_out), dtype="float32")
    j = 0
    for c in cols:
        for arr in _encode_one_column(
            fit_codes[c], fit_y, ncats[c], smoothings, prior, y_var, min_samples
        ):
            te_valid[:, j] = arr[va_codes[c]]
            te_test[:, j] = arr[codes_te[c]]
            j += 1

    return (
        pd.DataFrame(te_train, columns=out_names),
        pd.DataFrame(te_valid, columns=out_names),
        pd.DataFrame(te_test, columns=out_names),
    )


# ---------------------------------------------------------------------------
# 本番の構成(作る列の設計)
# ---------------------------------------------------------------------------
ALL_COLS = NUMERIC_COLS + CATEGORICAL_COLS
# 値の種類（ユニーク値）が多い数値列。平滑化3種の Target Encoding はこの2列と Smooth Keys だけに作る
HIGH_CARD_NUMERIC = ["Annual_Income_USD", "Daily_Commute_km"]
TRIPLE_SMOOTHS = ("auto", 10.0, 100.0)
# digit を作る列。保有台数・環境意識は値が 0〜9 なので 1 の位が値そのものになり、作らない
DIGIT_COLS = [c for c in NUMERIC_COLS if c not in ("Number_of_Cars_Owned", "Environmental_Concern_Level")]


def te_plan(smooth_key_names):
    """本番で作る Target Encoding の (キー, 平滑化) の一覧を返す。

    カテゴリ列にも作る(XGBoost には整数コードで渡すので、購入率の列が役に立つ)。
    この順番が列の並び順になり、学習結果に影響するので変えないこと。
    """
    plan = [(k, TRIPLE_SMOOTHS) for k in smooth_key_names]
    plan += [(c, TRIPLE_SMOOTHS if c in HIGH_CARD_NUMERIC else ("auto",)) for c in ALL_COLS]
    return plan


def fit_apply_te_cv_nested_plan(codes_tr, codes_te, ncats, y, plan, train_idx, valid_idx, n_inner=5, seed=42):
    """te_plan() の順に Target Encoding を作る。値は fit_apply_te_cv_nested_multi と同じ。"""
    parts = [fit_apply_te_cv_nested_multi(codes_tr, codes_te, ncats, y, [c], train_idx, valid_idx, tuple(sm),
                                          n_inner=n_inner, seed=seed) for c, sm in plan]
    return tuple(pd.concat([p[i] for p in parts], axis=1) for i in range(3))
