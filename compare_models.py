"""So sánh công bằng DeepCas với các baseline trên cùng tập test, kèm kiểm định t ghép cặp.

Baseline "Features-deep" (MLP trên 8 đặc trưng thủ công) tương ứng baseline cùng tên
trong DeepCas mục 4.3, nhưng đặc trưng ở đây là đặc trưng đồ thị của nhóm (không phải
bộ đặc trưng của bài). Kiểm định: t ghép cặp trên bình phương sai số từng cascade test,
mô hình A so với mô hình B (p < 0.05 nghĩa là chênh lệch MSE có ý nghĩa thống kê).

    python compare_models.py --deepcas task_c/results/n2v_frozen_degG_preds.npz \
        --group "DeepCas + kích thước=task_c/results/n2v_size_degG_s42_preds.npz,task_c/results/n2v_size_degG_s43_preds.npz"

Nhóm --group gồm nhiều seed của một cấu hình: báo MSE trung bình và độ lệch chuẩn qua seed; kiểm định ghép cặp
dùng sai số bình phương trung bình qua seed của từng cascade test.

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
    parser.add_argument("--deepcas", action="append", default=[], help="file *_preds.npz của DeepCas (lặp được, mỗi file một mô hình)")
    parser.add_argument("--group", action="append", default=[],
                        help="NHÃN=file1.npz,file2.npz,... các seed của cùng một cấu hình; báo trung bình và độ lệch chuẩn")
    parser.add_argument("--seeds", default="42,43,44", help="seed cho baseline ngẫu nhiên (GBR, MLP)")
    parser.add_argument("--out-json", default="outp/model_comparison.json")
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]

    metrics = bc.load_node_metrics_by_id(args.author_map, args.metrics)
    paths = {s: os.path.join(args.cascade_dir, f"cascade_{s}.txt") for s in ("train", "val", "test")}
    X_tr, y_tr = bc.load_cascade_features(paths["train"], metrics, True)
    X_va, y_va = bc.load_cascade_features(paths["val"], metrics, True)
    X_te, y_te = bc.load_cascade_features(paths["test"], metrics, True)

    # tên -> danh sách (val_pred, test_pred) theo seed
    runs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    mean = float(np.mean(y_tr))
    runs["Mean"] = [(np.full_like(y_va, mean), np.full_like(y_te, mean))]
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
    runs["Linear Regression"] = [(lin.predict(X_va), lin.predict(X_te))]
    runs["Gradient Boosting"] = []
    runs["Features-deep (MLP)"] = []
    for seed in seeds:
        gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8,
                                        random_state=seed).fit(X_tr, y_tr)
        runs["Gradient Boosting"].append((gbr.predict(X_va), gbr.predict(X_te)))
        mlp = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=20, max_iter=500, random_state=seed),
        ).fit(X_tr, y_tr)
        runs["Features-deep (MLP)"].append((mlp.predict(X_va), mlp.predict(X_te)))

    def load(path: str) -> tuple[np.ndarray, np.ndarray]:
        d = np.load(path)
        if not (np.allclose(d["val_true"], y_va, atol=1e-4) and np.allclose(d["test_true"], y_te, atol=1e-4)):
            raise ValueError(f"Nhãn trong {path} không khớp thứ tự cascade_*.txt")
        return d["val_pred"], d["test_pred"]

    for path in args.deepcas:
        runs["DeepCas " + os.path.basename(path).replace("_preds.npz", "")] = [load(path)]
    for spec in args.group:
        label, files = spec.split("=", 1)
        runs[label] = [load(f) for f in files.split(",")]

    def mse(pred: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((pred - y) ** 2))

    rows = []
    se_test: dict[str, np.ndarray] = {}
    for name, lst in runs.items():
        vals = [mse(v, y_va) for v, _ in lst]
        tests_ = [mse(t, y_te) for _, t in lst]
        se_test[name] = np.mean([(t - y_te) ** 2 for _, t in lst], axis=0)  # sai số bình phương trung bình qua các seed
        rows.append({"model": name, "n_seeds": len(lst), "val_mse": float(np.mean(vals)), "test_mse": float(np.mean(tests_)),
                     "test_mse_std": float(np.std(tests_, ddof=1)) if len(tests_) > 1 else None})
    print(f"{'Mô hình':<46}{'Seed':>5}{'Val MSE':>10}{'Test MSE':>10}{'Std':>8}")
    for r in rows:
        std = f"{r['test_mse_std']:.3f}" if r["test_mse_std"] is not None else "-"
        print(f"{r['model']:<46}{r['n_seeds']:>5}{r['val_mse']:>10.4f}{r['test_mse']:>10.4f}{std:>8}")

    tests = []
    for name in (n for n in runs if n.startswith("DeepCas")):
        for other in (n for n in runs if not n.startswith("DeepCas")):
            diff = se_test[name] - se_test[other]
            t, p = stats.ttest_rel(se_test[name], se_test[other])
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            tests.append({"a": name, "b": other, "mean_diff_mse": float(diff.mean()),
                          "ci95": [float(diff.mean() - half), float(diff.mean() + half)], "t": float(t), "p": float(p)})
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
