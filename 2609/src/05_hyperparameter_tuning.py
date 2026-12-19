"""ハイパーパラメータ探索(工程⑤)。

- 学習コードは書かず、`04_model_train_and_evaluate_<model>.py` を引数違いで呼ぶ(本番と設定をずらさないため)
- 1 本ずつ順番に実行する(並列にすると CPU を取り合うため)
- 実行前に `--estimate` で所要時間を見積もる
- 判定は AUC の目視ではなく paired DeLong 検定(`07_compare_predictions.py`)で行う

使い方(リポジトリのルートで実行する):
    uv run src/05_hyperparameter_tuning.py lgbm --estimate          # 試行一覧と所要時間の見積もりだけ表示
    uv run src/05_hyperparameter_tuning.py lgbm                     # 実行
    uv run src/05_hyperparameter_tuning.py lgbm --only num_leaves   # 特定の軸だけ
    uv run src/05_hyperparameter_tuning.py --report                 # 結果を表で表示

結果は `docs/hyperparameter_tuning_results.csv` に追記する。
"""

import argparse
import csv
import datetime
import os
import re
import subprocess
import time

RESULTS = "docs/hyperparameter_tuning_results.csv"

# 1 本あたりの実測時間(秒。5-fold・7 スレッド)
RUNTIME = {"lgbm": 250, "xgb": 650, "catboost": 1500}   # catboost は depth を上げると 1.5〜2 倍かかる

# 各モデルの現行ベスト(比較の基準)。キーは 07 に渡す OOF 名も兼ねる
BASELINE = {"lgbm": 0.946200, "xgb": 0.946087, "catboost": 0.945924, "realmlp": 0.946025}

# 本番の設定。ここにない値は 04 の引数の既定値(LightGBM の num_leaves=31 など)。
# 根拠は notebooks/05_hyperparameter_tuning.ipynb の 05-10 章。RealMLP の設定は 04 の make_config() にある。
FIXED = {
    "lgbm": [
        "--max_bin", "1024",                                   # 年収の細かい値をビンで潰さない
        "--feature_fraction", "0.3", "--max_depth", "5",       # 木ごとに使う列を 3 割に絞り、浅くする
        "--folds", "5",
        "--learning_rate", "0.03", "--n_estimators", "8000",   # 学習率を下げ、十分な本数まで学習する
        "--early_stopping", "200",                             # 木の本数は early stopping で決める
        "--n_jobs", "7",                                       # 8 コアのうち 1 つを空ける
        "--interaction", "income",                             # 年収系の列と他の列を、同じ枝で組み合わせない
        "--save",
    ],
    "xgb": [
        "--max-bin", "1024",                                   # LightGBM と同じ
        "--set-param", "colsample_bytree=0.3", "--set-param", "max_depth=5",   # 同上
        "--folds", "5",
        "--learning-rate", "0.03", "--n-estimators", "8000",   # 同上
        "--early-stopping", "200",
        "--n-jobs", "7",
        "--save",
    ],
    "catboost": [
        "--folds", "5",
        "--iters", "1000", "--lr", "0.06",                     # 木の本数と学習率
        "--fast",                                              # 実行時間を抑える(Plain・組み合わせの統計なし)
        "--border", "64", "--hc-border", "1024",               # 年収など値の種類が多い列だけビンを 1024 に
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
# 現行ベストと同じ値は含めない(基準は BASELINE にある)
SPACE = {
    "lgbm": {
        # 葉の数。max_depth=5(葉は最大 32)が先に効く
        "num_leaves": [
            ("nl15", ["--num_leaves", "15"]),
            ("nl63", ["--num_leaves", "63"]),
            ("nl127", ["--num_leaves", "127"]),
        ],
        # 木ごとに使う列の割合
        "feature_fraction": [
            ("ff02", ["--feature_fraction", "0.2"]),
            ("ff04", ["--feature_fraction", "0.4"]),
            ("ff05", ["--feature_fraction", "0.5"]),
        ],
        # 木の深さ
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
        # 列サンプリング(rsm)は悪化するので探索しない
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


def build_trials(model, only=None):
    """探索する試行(試行名と上書きする引数)の一覧を作る。"""
    trials = []
    for axis, items in SPACE[model].items():
        if only and axis != only:
            continue
        for name, extra in items:
            trials.append((axis, f"{model}_hpo_{name}", extra))
    return trials


def tag_args(model, tag):
    """成果物を oof/oof_<試行名>.npy に保存させる引数を返す。試行名のまま 07 に渡せる。"""
    if model == "lgbm":
        return ["--tag", tag]
    suffix = ["--out-suffix", tag.removeprefix(model)]   # 例: xgb_hpo_d4 -> _hpo_d4
    if model == "catboost":
        return ["--tag", tag, "--save"] + suffix
    return suffix


def estimate(model, trials):
    """試行の一覧と所要時間の見積もりを表示する。"""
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


def append_result(row):
    """1 試行の結果を docs/hyperparameter_tuning_results.csv に追記する。"""
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["日時", "モデル", "軸", "試行名", "OOF_AUC", "基準との差", "秒", "引数"])
        w.writerow(row)


def run(model, trials):
    """試行を 1 本ずつ 04 で実行し、結果を記録する。

    失敗した試行は記録せずに次へ進み、最後に一覧を表示してエラー終了する。
    """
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


def report():
    """記録済みの結果を、基準との差の大きい順に表示する。"""
    if not os.path.exists(RESULTS):
        print(f"{RESULTS} がまだありません(未実行)。")
        return
    import pandas as pd
    df = pd.read_csv(RESULTS)
    print(df.sort_values("基準との差", ascending=False).to_string(index=False))


def main():
    """引数に応じて、見積もり・実行・結果の表示を行う。"""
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
