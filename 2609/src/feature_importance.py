"""Feature importance(特徴量の重要度)を確かめる補助スクリプト。

本番と同じ特徴量(04 の prepare / fold_matrices)とモデル(04 の make_model に 05 の FIXED を渡す)で **fold 1 だけ**を学習し直し、
重要度の上位の列を print する。本番の fold 1 のモデルと同じものができる(学習の手順・乱数の種が同じため)。

- 重要度は gain(その列での分割が、損失をどれだけ減らしたか)の割合(%)。CatBoost は同じ考え方の
  PredictionValuesChange(その列で予測がどれだけ動いたか)
- 本番の成果物(oof/・submit/)には書き込まない。全列の値は importance/feature_importance_<model>.csv に保存する
- RealMLP(ニューラルネットワーク)は、木のモデルのような重要度を持たないので対象外

使い方:
    uv run src/feature_importance.py                  # LightGBM・XGBoost・CatBoost(約 7 分)
    uv run src/feature_importance.py lgbm --top 20    # モデルと表示する列数を指定
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import encode_target, load_data, make_folds

# LightGBM の「eval_set 引数は将来廃止予定」という通知は動作に影響しないので表示しない
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
MODELS = ("lgbm", "xgb", "catboost")


def fold1_matrices(model, train, test, y, tr_idx, va_idx):
    """fold 1 の学習行・検証行の行列を、本番(04)と同じ関数で作る。"""
    m04 = importlib.import_module(f"04_model_train_and_evaluate_{model}")
    if model == "lgbm":
        X_tr, X_va, _ = m04.fold_matrices(m04.prepare(train, test), y, tr_idx, va_idx)
        return X_tr, X_va, None
    if model == "xgb":
        X_tr, X_va, _ = m04.fold_matrices(m04.prepare(train, test), pd.Series(y), tr_idx, va_idx)
        return X_tr, X_va, None
    X_tr, X_va, _, feats, cats = m04.fold_matrices(m04.prepare(train, test), y, tr_idx, va_idx)
    return X_tr, X_va, cats


def importance_of(model, X_tr, y_tr, X_va, y_va, cats):
    """fold 1 を本番と同じ設定で学習し、列ごとの重要度(割合)を返す。"""
    m04 = importlib.import_module(f"04_model_train_and_evaluate_{model}")
    args = m04.build_parser().parse_args(importlib.import_module("05_hyperparameter_tuning").FIXED[model])
    cols = list(X_tr.columns)
    if model == "lgbm":
        from lightgbm import early_stopping, log_evaluation
        clf = m04.make_model(args, cols).set_params(importance_type="gain")   # 既定は分割に使われた回数
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
                callbacks=[early_stopping(args.early_stopping, verbose=False), log_evaluation(0)])
        imp = clf.feature_importances_
    elif model == "xgb":
        clf = m04.make_model(args)   # 重要度の既定が gain
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        imp = clf.feature_importances_
    else:
        clf = m04.make_model(args, cols, cats)
        clf.fit(X_tr, y_tr, cat_features=cats)
        imp = clf.get_feature_importance()
    auc = roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1])
    share = pd.Series(np.asarray(imp, dtype="float64"), index=cols)
    return (share / share.sum() * 100).sort_values(ascending=False), auc


def kind_of(col: str) -> str:
    """列の種類(元の列・Target Encoding・Count・digit など)を返す。"""
    if "_sk_" in col or col.startswith(("te_sk_", "inc_f", "commute_f")) or "_sk" in col:
        return "Smooth Keys の Target Encoding"
    if col.startswith("te") or col.endswith(("_tea", "_te10", "_te100")):
        return "Target Encoding"
    if col.startswith("cnt_") or col.endswith("_ce"):
        return "Count"
    if re.search(r"_(digit|d)-?\d+_?$", col):
        return "digit"
    return "元の列"


def main():
    """GBDT 3 種の重要度を求めて保存する。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS), choices=MODELS)
    ap.add_argument("--top", type=int, default=10, help="表示する列の数")
    args = ap.parse_args()

    train, test = load_data()
    y = encode_target(train).to_numpy()
    tr_idx, va_idx = make_folds(y)[0]
    os.makedirs("importance", exist_ok=True)

    for model in args.models:
        t0 = time.time()
        X_tr, X_va, cats = fold1_matrices(model, train, test, y, tr_idx, va_idx)
        share, auc = importance_of(model, X_tr, y[tr_idx], X_va, y[va_idx], cats)
        share.rename("share_pct").to_csv(f"importance/feature_importance_{model}.csv")

        print(f"\n{model}: fold 1 の AUC {auc:.5f} / 全 {len(share)} 列 / {time.time() - t0:.0f} 秒")
        print(f"  順位  {'列':<46s} {'割合':>7s}  種類")
        for rank, (col, pct) in enumerate(share.head(args.top).items(), 1):
            print(f"  {rank:>3d}  {col:<46s} {pct:6.2f}%  {kind_of(col)}")
        print(f"  上位 {args.top} 列の合計 {share.head(args.top).sum():.1f}% / 残り {len(share) - args.top} 列で "
              f"{share.iloc[args.top:].sum():.1f}%")


if __name__ == "__main__":
    main()
