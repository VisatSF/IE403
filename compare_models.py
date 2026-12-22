"""So sánh công bằng DeepCas với các baseline trên cùng tập test, kèm kiểm định t ghép cặp.

Baseline "Features-deep" (MLP trên 8 đặc trưng thủ công) tương ứng baseline cùng tên
trong DeepCas mục 4.3, nhưng đặc trưng ở đây là đặc trưng đồ thị của nhóm (không phải
bộ đặc trưng của bài). Kiểm định: t ghép cặp trên bình phương sai số từng cascade test,
mô hình A so với mô hình B (p < 0.05 nghĩa là chênh lệch MSE có ý nghĩa thống kê).

    python compare_models.py --deepcas task_c/results/n2v_frozen_edge_preds.npz \
        --deepcas task_c/results/n2v_frozen_degG_preds.npz

Mỗi file --deepcas do train_deepcas.py ghi ra (khoá val_pred/val_true/test_pred/test_true).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baseline_cascade as bc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cascade-dir", default="outp/cascades")
    parser.add_argument("--author-map", default=bc.DEFAULT_AUTHOR_MAP)
    parser.add_argument("--metrics", default=bc.DEFAULT_METRICS_PKL)
    parser.add_argument("--deepcas", action="append", default=[], help="file *_preds.npz của DeepCas (lặp được)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default="outp/model_comparison.json")
    args = parser.parse_args()

    metrics = bc.load_node_metrics_by_id(args.author_map, args.metrics)
    paths = {s: os.path.join(args.cascade_dir, f"cascade_{s}.txt") for s in ("train", "val", "test")}
    X_tr, y_tr = bc.load_cascade_features(paths["train"], metrics, True)
    X_va, y_va = bc.load_cascade_features(paths["val"], metrics, True)
    X_te, y_te = bc.load_cascade_features(paths["test"], metrics, True)

    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # tên -> (val_pred, test_pred)
    mean = float(np.mean(y_tr))
    preds["Mean"] = (np.full_like(y_va, mean), np.full_like(y_te, mean))
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
    preds["Linear Regression"] = (lin.predict(X_va), lin.predict(X_te))
    gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8,
                                    random_state=args.seed).fit(X_tr, y_tr)
    preds["Gradient Boosting"] = (gbr.predict(X_va), gbr.predict(X_te))
    mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                     n_iter_no_change=20, max_iter=500, random_state=args.seed),
    ).fit(X_tr, y_tr)
    preds["Features-deep (MLP)"] = (mlp.predict(X_va), mlp.predict(X_te))

    for path in args.deepcas:
        d = np.load(path)
        if not (np.allclose(d["val_true"], y_va, atol=1e-4) and np.allclose(d["test_true"], y_te, atol=1e-4)):
            raise ValueError(f"Nhãn trong {path} không khớp thứ tự cascade_*.txt")
        name = "DeepCas " + os.path.basename(path).replace("_preds.npz", "")
        preds[name] = (d["val_pred"], d["test_pred"])

    rows = []
    for name, (pv, pt) in preds.items():
        rows.append({"model": name, "val_mse": float(np.mean((pv - y_va) ** 2)), "test_mse": float(np.mean((pt - y_te) ** 2))})
    print(f"{'Mô hình':<44}{'Val MSE':>10}{'Test MSE':>10}")
    for r in rows:
        print(f"{r['model']:<44}{r['val_mse']:>10.4f}{r['test_mse']:>10.4f}")

    tests = []
    for name in (n for n in preds if n.startswith("DeepCas")):
        se_a = (preds[name][1] - y_te) ** 2
        for other in (n for n in preds if not n.startswith("DeepCas")):
            se_b = (preds[other][1] - y_te) ** 2
            diff = se_a - se_b
            t, p = stats.ttest_rel(se_a, se_b)
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            tests.append({"a": name, "b": other, "mean_diff_mse": float(diff.mean()), "ci95": [float(diff.mean() - half), float(diff.mean() + half)],
                          "t": float(t), "p": float(p)})
    if tests:
        print("\nt ghép cặp trên bình phương sai số (diff = MSE_DeepCas - MSE_baseline; diff < 0 nghĩa là DeepCas tốt hơn)")
        for r in tests:
            print(f"{r['a']} vs {r['b']}: diff={r['mean_diff_mse']:+.4f} CI95=[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p={r['p']:.4f}")
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"n_test": int(len(y_te)), "models": rows, "paired_t_tests": tests}, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu {args.out_json}")


if __name__ == "__main__":
    main()
