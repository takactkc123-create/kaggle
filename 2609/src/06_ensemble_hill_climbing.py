"""最終構成のアンサンブル(順位平均)で提出ファイルを作る。混ぜ方の探索も行う。

使い方:
    uv run src/06_ensemble_hill_climbing.py            # 最終構成で提出ファイルを作る
    uv run src/06_ensemble_hill_climbing.py --search   # hill climbing で混ぜ方を探す(提出ファイルは作らない)
    uv run src/06_ensemble_hill_climbing.py --search lgbm xgb catboost realmlp   # 候補を指定して探す

探索と提出ファイルの作成を分けているのは、hill climbing が OOF 上の偶然も拾うため。
探索の結果は最終構成との差を DeLong 検定(工程⑦)で確かめ、採用基準を満たすときだけ FINAL_MODELS を見直す。
"""

import argparse
import glob
import importlib
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

# 最終構成。等しい重みで混ぜる(--search で探した重みとの差は採用基準に届かない)
FINAL_MODELS = ("lgbm", "xgb", "realmlp")
OUTPUT_PATH = "submit/submission_ensemble.csv"


# oof/ の予測を読み、順位に変換する
def load_candidates(names=None):
    """{モデル名: (OOF の順位, test の順位)} を返す。names を省くと oof/ の全候補を読む。

    モデルごとに確率の散らばり方が違うので、順位にそろえてから混ぜる。
    """
    if names is None:
        names = [os.path.basename(f)[4:-4] for f in sorted(glob.glob("oof/oof_*.npy"))]
        names = [n for n in names if os.path.exists(f"oof/pred_{n}.npy")]
    cands = {}
    for name in names:
        ranks = []
        for kind in ("oof", "pred"):
            path = f"oof/{kind}_{name}.npy"
            if not os.path.exists(path):
                raise SystemExit(f"{path} がありません。先に src/04 で学習して保存してください")
            p = np.load(path)
            ranks.append(rankdata(p) / len(p))
        cands[name] = tuple(ranks)
    return cands


# 重みつきの平均で混ぜる
def blend(cands, weights):
    """重みつきで平均した (OOF, test) を返す。重みは合計が 1 でなくてもよい。"""
    total = sum(weights.values())
    return tuple(sum(w * cands[n][i] for n, w in weights.items()) / total for i in (0, 1))


# hill climbing(貪欲法)で混ぜ方を探す
def hill_climb(cands, y, max_steps=15):
    """足すと OOF AUC が最も上がる候補を1つずつ選び、{モデル名: 選ばれた回数} を返す。

    同じ候補を何度選んでもよく、選ばれた回数がそのまま重みになる。
    """
    selected, cur_sum, best_auc = [], np.zeros(len(y)), 0.0
    for step in range(max_steps):
        scores = {n: roc_auc_score(y, (cur_sum + oof) / (step + 1)) for n, (oof, _) in cands.items()}
        pick = max(scores, key=scores.get)
        if scores[pick] <= best_auc + 1e-7:  # 改善が止まったら終了
            break
        best_auc = scores[pick]
        selected.append(pick)
        cur_sum = cur_sum + cands[pick][0]
        print(f"step {step + 1}: +{pick:18s} -> {best_auc:.6f}")
    return {n: selected.count(n) for n in dict.fromkeys(selected)}


# 選ばれたモデル同士と、選ばれなかった候補の似かたを表示する
def report_correlation(cands, picked, y):
    """順位相関を表示する。低いほど予測の間違え方が違い、混ぜる効果が出やすい。"""
    def corr(a, b):
        return spearmanr(cands[a][0], cands[b][0]).statistic

    print("\n=== 選ばれたモデル間の順位相関(低いほど多様)===")
    for a, b in itertools.combinations(picked, 2):
        print(f"{a:20s} x {b:20s} {corr(a, b):.5f}")

    closest = {n: max(corr(n, p) for p in picked) for n in cands if n not in picked}
    if closest:
        print("\n選ばれなかった候補のうち、最も似ていないもの:")
        for n in sorted(closest, key=closest.get)[:3]:
            print(f"  {n:20s} 最大の相関 {closest[n]:.5f}  (単体 {roc_auc_score(y, cands[n][0]):.6f})")


# 混ぜ方を探し、最終構成との差を検定する(提出ファイルは作らない)
def search(names, final_oof, y):
    """hill climbing の結果と、最終構成との DeLong 検定の結果を表示する。"""
    cands = load_candidates(names)
    print("\n=== 候補 ===")
    aucs = {n: roc_auc_score(y, oof) for n, (oof, _) in cands.items()}
    for n in sorted(aucs, key=aucs.get, reverse=True):
        print(f"{n:18s} {aucs[n]:.6f}")

    print("\n=== hill climbing ===")
    weights = hill_climb(cands, y)
    print("選ばれた回数(重みの比):", weights)
    report_correlation(cands, list(weights), y)

    compare = importlib.import_module("07_compare_predictions")
    base, new, diff, _, z, _ = compare.paired_test(y, final_oof, blend(cands, weights)[0])
    print(f"\n最終構成 {base:.6f} -> 探索結果 {new:.6f}  差 {diff:+.6f}  z {z:+.2f}")
    print("採用基準は 差 +0.00008 以上 かつ z 3 以上。提出ファイルは作っていません")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", nargs="*", metavar="MODEL",
                    help="hill climbing で混ぜ方を探す(モデル名を省くと oof/ の全候補)")
    args = ap.parse_args()

    y = (pd.read_csv("data/train.csv", usecols=["Will_Buy_EV"])["Will_Buy_EV"] == "Yes").astype(int).values
    final_oof, final_test = blend(load_candidates(FINAL_MODELS), dict.fromkeys(FINAL_MODELS, 1))
    print(f"最終構成 {' + '.join(FINAL_MODELS)}(等分) OOF AUC: {roc_auc_score(y, final_oof):.6f}")

    if args.search is not None:
        search(args.search or None, final_oof, y)
        return

    test_id = pd.read_csv("data/test.csv", usecols=["id"])["id"]
    pd.DataFrame({"id": test_id, "Will_Buy_EV": final_test}).to_csv(OUTPUT_PATH, index=False)
    print(f"saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
