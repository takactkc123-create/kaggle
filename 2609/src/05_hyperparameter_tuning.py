"""⑤ Hyperparameter Tuning — ハイパーパラメータ探索のフレーム。

設計方針:
- **学習コードは書かない。** 既存の `04_model_train_and_evaluate_<model>.py` を引数違いで呼ぶだけにする。
  収束設定(lr 引き下げ + early stopping)や FE 構成を本番とズラさないため。
- **1本ずつ順番に実行する。** 8コア環境で並列にすると CPU を取り合って完走しない。
- **実行前に必ず所要時間を見積もる。** `--estimate` で試行数 × 実測の1本あたり時間を出す。
- 判定は AUC の目視ではなく **paired DeLong 検定**(`07_compare_predictions.py`)で行う。

使い方:
    uv run src/05_hyperparameter_tuning.py lgbm --estimate          # 試行一覧と所要時間の見積もりだけ表示
    uv run src/05_hyperparameter_tuning.py lgbm                     # 実行(1本ずつ順番に)
    uv run src/05_hyperparameter_tuning.py lgbm --only num_leaves   # 特定の軸だけ
    uv run src/05_hyperparameter_tuning.py --report                 # これまでの結果を表で表示

結果は `docs/hyperparameter_tuning_results.csv` に追記される(リポジトリのルートで実行すること)。
"""

import argparse
import csv
import datetime
import os
import re
import subprocess
import time

RESULTS = "docs/hyperparameter_tuning_results.csv"

# 1本あたりの実測時間(秒)。フル5-fold・7スレッド。見積もりに使う。
RUNTIME = {"lgbm": 250, "xgb": 650, "catboost": 1500}   # catboost は本番設定(iters=1000+fast)の実測。depth を上げる試行は 1.5〜2倍かかる

# 各モデルの現行ベスト(比較の基準)。07_compare_predictions.py に渡す OOF 名も兼ねる。
BASELINE = {"lgbm": 0.946200, "xgb": 0.946087, "catboost": 0.945924, "realmlp": 0.946025}

# 本番構成の固定部分。ここは探索対象ではない(収束設定など。作る列は 04 が te_plan() どおりに決める)。
# 値の根拠は notebooks/05_hyperparameter_tuning.ipynb の 05-10 章。ここにない値は 04 の引数の既定値
# (LightGBM の num_leaves=31、CatBoost の depth=6 など)。RealMLP は対象外で、値は 04_model_train_and_evaluate_realmlp.py の make_config() にある。
FIXED = {
    "lgbm": [
        "--max_bin", "1024",                                   # 年収の細かい値をビンで潰さない(特徴量の工程で採用)
        "--feature_fraction", "0.3", "--max_depth", "5",       # 列サブサンプリング(外部ノートブックの調査で見つけた見落とし。+0.0002)
        "--folds", "5",
        "--learning_rate", "0.03", "--n_estimators", "8000",   # 収束の確認(既定の 100 本では学習しきれていなかった。+0.00026)
        "--early_stopping", "200",                             # 同上。木の本数は early stopping で決める
        "--n_jobs", "7",                                       # 8 コアのうち 1 つを空ける(精度には関係しない)
        "--interaction", "income",                             # 交互作用の制約(Feature Importance から立てた仮説。単体 +0.000091)
        "--save",
    ],
    "xgb": [
        "--max-bin", "1024",                                   # LightGBM と同じ
        "--set-param", "colsample_bytree=0.3", "--set-param", "max_depth=5",   # LightGBM と同じ(+0.000163)
        "--folds", "5",
        "--learning-rate", "0.03", "--n-estimators", "8000",   # 収束の確認(LightGBM と同じ)
        "--early-stopping", "200",
        "--n-jobs", "7",
        "--save",
    ],
    "catboost": [
        "--folds", "5",
        "--iters", "1000", "--lr", "0.06",                     # 既定の 1000 本のまま学習率を指定(収束の確認以降の設定)
        "--fast",                                              # 実行時間を抑える設定(Plain・組み合わせの統計なし・border 64)
        "--border", "64", "--hc-border", "1024",               # 年収など値の種類が多い列だけビンを 1024 に(特徴量の工程で採用)
        "--threads", "7",
    ],
}

SCRIPT = {
    "lgbm": "src/04_model_train_and_evaluate_lgbm.py",
    "xgb": "src/04_model_train_and_evaluate_xgb.py",
    "catboost": "src/04_model_train_and_evaluate_catboost.py",
}

# ── 探索空間 ────────────────────────────────────────────────────────────────
# {軸の名前: [(試行名, 上書きする引数), ...]}
# 現行ベストと同じ値は含めない(基準は BASELINE 側に持っているため)。
SPACE = {
    "lgbm": {
        # 葉の数。max_depth=5(葉は最大 32)が先に効くため、どの値も誤差だった
        "num_leaves": [
            ("nl15", ["--num_leaves", "15"]),
            ("nl63", ["--num_leaves", "63"]),
            ("nl127", ["--num_leaves", "127"]),
        ],
        # 列サンプリングの比率。0.3 が最良かどうかの確認
        "feature_fraction": [
            ("ff02", ["--feature_fraction", "0.2"]),
            ("ff04", ["--feature_fraction", "0.4"]),
            ("ff05", ["--feature_fraction", "0.5"]),
        ],
        # 木の深さ。5 が最良かどうかの確認
        "max_depth": [
            ("d4", ["--max_depth", "4"]),
            ("d6", ["--max_depth", "6"]),
            ("d7", ["--max_depth", "7"]),
        ],
    },
    "xgb": {
        "max_depth": [
            ("d4", ["--set-param", "max_depth=4"]),
            ("d6", ["--set-param", "max_depth=6"]),
            ("d7", ["--set-param", "max_depth=7"]),
        ],
        "colsample": [
            ("cs02", ["--set-param", "colsample_bytree=0.2"]),
            ("cs04", ["--set-param", "colsample_bytree=0.4"]),
            ("cs05", ["--set-param", "colsample_bytree=0.5"]),
        ],
        "min_child_weight": [
            ("mcw5", ["--set-param", "min_child_weight=5"]),
            ("mcw20", ["--set-param", "min_child_weight=20"]),
        ],
        "subsample": [
            ("sub08", ["--set-param", "subsample=0.8"]),
            ("sub06", ["--set-param", "subsample=0.6"]),
        ],
    },
    "catboost": {
        # CatBoost は列サンプリング(rsm)が有害と判明済み。深さと正則化のみ探索する
        "depth": [
            ("d5", ["--depth", "5"]),
            ("d7", ["--depth", "7"]),
            ("d8", ["--depth", "8"]),
        ],
        "one_hot": [
            ("ohms16", ["--one-hot", "16"]),
            ("ohms64", ["--one-hot", "64"]),
        ],
    },
}

OOF_RE = re.compile(r"OOF[_ ]AUC[:=]\s*([0-9.]+)")


# 探索する試行(試行名と上書きする引数)の一覧を作る
def build_trials(model, only=None):
    trials = []
    for axis, items in SPACE[model].items():
        if only and axis != only:
            continue
        for name, extra in items:
            trials.append((axis, f"{model}_hpo_{name}", extra))
    return trials


# 成果物を、本番と別の「試行名」で保存させる引数を返す
def tag_args(model, tag):
    """どのモデルも oof/oof_<試行名>.npy に保存させる(例: oof_xgb_hpo_d4.npy)。試行名のまま 07 に渡せる。"""
    if model == "lgbm":
        return ["--tag", tag]
    suffix = ["--out-suffix", tag.removeprefix(model)]   # 例: xgb_hpo_d4 -> _hpo_d4
    if model == "catboost":
        return ["--tag", tag, "--save"] + suffix
    return suffix


# 試行の一覧と所要時間の見積もりを表示する
def estimate(model, trials):
    per = RUNTIME[model]
    total = per * len(trials)
    print(f"モデル: {model}   試行数: {len(trials)} 本")
    print(f"1本あたり: 約 {per / 60:.1f} 分(フル5-fold・7スレッドの実測値)")
    print(f"**合計見積もり: 約 {total / 3600:.1f} 時間 ({total / 60:.0f} 分)**\n")
    print(f"{'軸':18s} {'試行名':22s} 引数")
    print("-" * 78)
    for axis, tag, extra in trials:
        print(f"{axis:18s} {tag:22s} {' '.join(extra)}")
    print("\n※ 1本ずつ順番に実行する(並列にすると CPU を取り合って完走しない)")
    print(f"※ 判定は実行後に: uv run src/07_compare_predictions.py {model} <試行名>")


# 1 試行の結果を docs/hyperparameter_tuning_results.csv に追記する
def append_result(row):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["日時", "モデル", "軸", "試行名", "OOF_AUC", "基準との差", "秒", "引数"])
        w.writerow(row)


# 試行を 1 本ずつ 04 に渡して実行し、結果を記録する
def run(model, trials):
    """失敗した試行は記録せずに次へ進み、最後に一覧を表示してエラー終了する。"""
    failed = []
    print(f"{len(trials)} 本を順番に実行する。結果は {RESULTS} に追記。\n")
    for i, (axis, tag, extra) in enumerate(trials, 1):
        cmd = ["uv", "run", SCRIPT[model]] + FIXED[model] + extra + tag_args(model, tag)
        print(f"[{i}/{len(trials)}] {tag} ... ", end="", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        sec = time.time() - t0
        m = OOF_RE.search(res.stdout)
        if res.returncode != 0 or m is None:
            print(f"失敗(終了コード {res.returncode})。記録しません")
            print("\n".join((res.stderr or res.stdout).strip().splitlines()[-10:]))
            failed.append(tag)
            continue
        auc = float(m.group(1))
        diff = auc - BASELINE[model]
        print(f"OOF={auc:.6f}  基準差={diff:+.6f}  ({sec / 60:.1f}分)")
        append_result([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), model, axis, tag,
            f"{auc:.6f}", f"{diff:+.6f}", f"{sec:.0f}", " ".join(extra),
        ])
    done = [tag for _, tag, _ in trials if tag not in failed]
    if done:
        print(f"\n次は DeLong 検定で判定する:\n  uv run src/07_compare_predictions.py {model} {' '.join(done)}")
    if failed:
        raise SystemExit(f"\n失敗した試行({len(failed)} 本): {' '.join(failed)}")


# 記録済みの結果を、基準との差の大きい順に表示する
def report():
    if not os.path.exists(RESULTS):
        print(f"{RESULTS} がまだありません(未実行)。")
        return
    import pandas as pd
    df = pd.read_csv(RESULTS)
    print(df.sort_values("基準との差", ascending=False).to_string(index=False))


# 引数に応じて見積もり・実行・結果の表示を行う
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", choices=list(SPACE), help="探索するモデル")
    ap.add_argument("--only", help="特定の軸だけ実行する")
    ap.add_argument("--estimate", action="store_true", help="所要時間の見積もりだけ表示")
    ap.add_argument("--report", action="store_true", help="これまでの結果を表示")
    args = ap.parse_args()

    if args.report:
        report()
        return
    if not args.model:
        ap.error("model を指定するか --report を使ってください")

    trials = build_trials(args.model, args.only)
    if args.estimate:
        estimate(args.model, trials)
    else:
        run(args.model, trials)


if __name__ == "__main__":
    main()
