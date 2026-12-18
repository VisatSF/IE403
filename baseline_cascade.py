"""
baseline_cascade.py - Mo hinh Baseline du doan quy mo cascade (Viec 2 - Khoa)
=============================================================================
Doc truc tiep bo 3 tep cascade_*.txt theo dinh dang 7 truong trong
`docs/CASCADE_FORMAT.md`, trich xuat dac trung thu cong tu do thi con va
chi so mang toan cuc G (`outp/global_node_metrics.pkl`, `outp/author_id_map.tsv`),
sau do huan luyen va danh gia 2 nhom baseline tren nhan log2(delta_s + 1):
  (a) Mean Baseline: du doan bang gia tri trung binh nhan tap train.
  (b) Linear Regression & Gradient Boosting Regressor tren dac trung thu cong.

Thước do: MSE tren nhan log2(delta_s + 1) (cung cong thuc voi DeepCas).

Cach chay bang 1 lenh duy nhat (ho tro thay doi thu muc cascade):
  python baseline_cascade.py
  python baseline_cascade.py --cascade-dir outp/cascades --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import pickle
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASCADE_DIR = os.path.join(BASE_DIR, "outp", "cascades")
DEFAULT_AUTHOR_MAP = os.path.join(BASE_DIR, "outp", "author_id_map.tsv")
DEFAULT_METRICS_PKL = os.path.join(BASE_DIR, "outp", "global_node_metrics.pkl")
DEFAULT_OUT_JSON = os.path.join(BASE_DIR, "outp", "baseline_results.json")

FEATURE_NAMES = [
    "num_nodes",
    "num_edges",
    "density",
    "mean_degree_G",
    "mean_in_degree_G",
    "mean_out_degree_G",
    "mean_pagerank_G",
    "max_pagerank_G",
]


@dataclass
class NodeMetricArrays:
    """Bang tra cuu chi so nut trong G dang mang NumPy theo node_id (O(1))."""
    in_degree: np.ndarray
    out_degree: np.ndarray
    total_degree: np.ndarray
    pagerank: np.ndarray


def load_node_metrics_by_id(map_path: str, metrics_path: str) -> NodeMetricArrays:
    """Nap author_id_map.tsv va global_node_metrics.pkl thanh mang theo node_id."""
    id_to_author: Dict[int, str] = {}
    max_id = -1
    with open(map_path, "r", encoding="utf-8") as f:
        header = next(f, None)
        if header is None:
            raise ValueError(f"File anh xa rong: {map_path}")
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            nid_str, author = line.split("\t", 1)
            nid = int(nid_str)
            id_to_author[nid] = author
            if nid > max_id:
                max_id = nid

    with open(metrics_path, "rb") as f:
        metrics: Dict[str, Dict[str, float]] = pickle.load(f)

    n = max_id + 1
    in_deg = np.zeros(n, dtype=np.float64)
    out_deg = np.zeros(n, dtype=np.float64)
    tot_deg = np.zeros(n, dtype=np.float64)
    pagerank = np.zeros(n, dtype=np.float64)

    missing = 0
    for nid, author in id_to_author.items():
        m = metrics.get(author)
        if m is None:
            missing += 1
            continue
        ind = float(m.get("in_degree", 0.0))
        outd = float(m.get("out_degree", 0.0))
        in_deg[nid] = ind
        out_deg[nid] = outd
        tot_deg[nid] = ind + outd
        pagerank[nid] = float(m.get("pagerank", 0.0))

    if missing > 0:
        print(f"  [Canh bao] Co {missing:,} tac gia trong map khong co trong metrics.pkl")

    return NodeMetricArrays(
        in_degree=in_deg,
        out_degree=out_deg,
        total_degree=tot_deg,
        pagerank=pagerank,
    )


def parse_cascade_line(
    raw_line: str, line_no: int, path: str, validate_strict: bool = True
) -> Tuple[int, int, List[int], float]:
    """
    Doc mot dong cascade theo dung 7 truong trong docs/CASCADE_FORMAT.md:
      1: cascade_id (str)
      2: start_node_id (int)
      3: num_nodes (int)
      4: node_ids (space-separated ints)
      5: edges ('null' hoac space-separated src:dst:weight)
      6: delta_s (int)
      7: label (float = log2(delta_s + 1))

    Tra ve: (num_nodes, num_edges, node_ids, label)
    """
    line = raw_line.rstrip("\r\n")
    fields = line.split("\t")
    if len(fields) != 7:
        raise ValueError(f"{path}:{line_no}: ky vong 7 truong, nhan {len(fields)}")

    _cascade_id, start_str, num_nodes_str, nodes_str, edges_str, delta_str, label_str = fields

    start_id = int(start_str)
    num_nodes = int(num_nodes_str)
    node_ids = [int(x) for x in nodes_str.split()] if nodes_str.strip() else []
    delta_s = int(delta_str)
    label = float(label_str)

    if edges_str == "null" or not edges_str.strip():
        edge_triples: List[Tuple[int, int, int]] = []
    else:
        edge_triples = []
        for token in edges_str.split():
            parts = token.split(":")
            if len(parts) != 3:
                raise ValueError(f"{path}:{line_no}: canh sai dinh dang '{token}'")
            edge_triples.append((int(parts[0]), int(parts[1]), int(parts[2])))

    if validate_strict:
        if len(node_ids) != num_nodes:
            raise ValueError(
                f"{path}:{line_no}: num_nodes={num_nodes} khong khop len(node_ids)={len(node_ids)}"
            )
        node_set = set(node_ids)
        if num_nodes > 0 and start_id not in node_set:
            raise ValueError(
                f"{path}:{line_no}: start_node_id={start_id} khong nam trong node_ids"
            )
        for u, v, _w in edge_triples:
            if u not in node_set or v not in node_set:
                raise ValueError(
                    f"{path}:{line_no}: canh ({u}->{v}) co dau mut ngoai node_ids"
                )
        expected_label = math.log2(delta_s + 1)
        if not math.isfinite(label) or abs(label - expected_label) > 1e-5:
            raise ValueError(
                f"{path}:{line_no}: label={label} khong khop log2({delta_s}+1)={expected_label}"
            )

    return num_nodes, len(edge_triples), node_ids, label


def load_cascade_features(
    cascade_path: str, node_metrics: NodeMetricArrays, validate_strict: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Doc tep cascade va tra ve (X, y) voi X co shape (N, len(FEATURE_NAMES))."""
    features: List[List[float]] = []
    labels: List[float] = []
    n_metrics = len(node_metrics.total_degree)

    with open(cascade_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            num_nodes, num_edges, node_ids, label = parse_cascade_line(
                raw, line_no, cascade_path, validate_strict=validate_strict
            )

            density = (
                float(num_edges) / float(num_nodes * (num_nodes - 1))
                if num_nodes > 1
                else 0.0
            )

            if num_nodes > 0:
                idx = np.asarray(node_ids, dtype=np.int64)
                if idx.min() < 0 or idx.max() >= n_metrics:
                    raise ValueError(
                        f"{cascade_path}:{line_no}: node_id vuot pham vi [0, {n_metrics - 1}]"
                    )
                mean_deg = float(node_metrics.total_degree[idx].mean())
                mean_in = float(node_metrics.in_degree[idx].mean())
                mean_out = float(node_metrics.out_degree[idx].mean())
                pr_vals = node_metrics.pagerank[idx]
                mean_pr = float(pr_vals.mean())
                max_pr = float(pr_vals.max())
            else:
                mean_deg = mean_in = mean_out = mean_pr = max_pr = 0.0

            features.append([
                float(num_nodes),
                float(num_edges),
                density,
                mean_deg,
                mean_in,
                mean_out,
                mean_pr,
                max_pr,
            ])
            labels.append(label)

    return np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.float64)


def eval_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_squared_error(y_true, y_pred))


def run_baselines(
    cascade_dir: str,
    map_path: str,
    metrics_path: str,
    seed: int = 42,
    out_json: str = DEFAULT_OUT_JSON,
    validate_strict: bool = True,
) -> dict:
    t0 = time.time()
    np.random.seed(seed)

    train_path = os.path.join(cascade_dir, "cascade_train.txt")
    val_path = os.path.join(cascade_dir, "cascade_val.txt")
    test_path = os.path.join(cascade_dir, "cascade_test.txt")
    for p in (train_path, val_path, test_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Khong tim thay tep cascade: {p}")

    print(f"--> Loading global node metrics from {metrics_path} & {map_path} ...")
    node_metrics = load_node_metrics_by_id(map_path, metrics_path)

    print(f"--> Reading cascade datasets from {cascade_dir} ...")
    t_read = time.time()
    X_train, y_train = load_cascade_features(train_path, node_metrics, validate_strict)
    X_val, y_val = load_cascade_features(val_path, node_metrics, validate_strict)
    X_test, y_test = load_cascade_features(test_path, node_metrics, validate_strict)
    print(
        f"    Loaded in {time.time() - t_read:.1f}s | "
        f"train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,}"
    )

    results = []

    # (a) Mean Baseline (du doan bang gia tri trung binh nhan tap train)
    train_mean = float(np.mean(y_train))
    results.append({
        "model": "Mean Baseline (train mean)",
        "train_mse": eval_mse(y_train, np.full_like(y_train, train_mean)),
        "val_mse": eval_mse(y_val, np.full_like(y_val, train_mean)),
        "test_mse": eval_mse(y_test, np.full_like(y_test, train_mean)),
        "params": {"train_mean_label": train_mean},
    })

    # (b1) Linear Regression (chuan hoa dac trung)
    lin_reg = make_pipeline(StandardScaler(), LinearRegression())
    lin_reg.fit(X_train, y_train)
    results.append({
        "model": "Linear Regression",
        "train_mse": eval_mse(y_train, lin_reg.predict(X_train)),
        "val_mse": eval_mse(y_val, lin_reg.predict(X_val)),
        "test_mse": eval_mse(y_test, lin_reg.predict(X_test)),
        "params": {"features": FEATURE_NAMES},
    })

    # (b2) Gradient Boosting Regressor
    gbr_params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "random_state": seed,
    }
    gbr = GradientBoostingRegressor(**gbr_params)
    gbr.fit(X_train, y_train)
    results.append({
        "model": "Gradient Boosting Regressor",
        "train_mse": eval_mse(y_train, gbr.predict(X_train)),
        "val_mse": eval_mse(y_val, gbr.predict(X_val)),
        "test_mse": eval_mse(y_test, gbr.predict(X_test)),
        "params": {
            **gbr_params,
            "feature_importances": {
                name: float(imp)
                for name, imp in zip(FEATURE_NAMES, gbr.feature_importances_)
            },
        },
    })

    best_by_val = min(results, key=lambda r: r["val_mse"])
    elapsed = time.time() - t0

    payload = {
        "seed": seed,
        "cascade_dir": os.path.relpath(cascade_dir, BASE_DIR).replace("\\", "/"),
        "splits": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "label_stats": {
            "train_mean": float(np.mean(y_train)),
            "train_std": float(np.std(y_train)),
            "val_mean": float(np.mean(y_val)),
            "test_mean": float(np.mean(y_test)),
        },
        "features": FEATURE_NAMES,
        "models": results,
        "best_model_by_val": best_by_val["model"],
        "elapsed_seconds": round(elapsed, 2),
    }

    print("\n=== Ket qua Baseline (MSE tren log2(delta_s + 1)) ===")
    print(f"Seed: {seed} | Thoi gian chay: {elapsed:.2f}s")
    print(f"{'Mo hinh':<30} | {'Train MSE':>10} | {'Val MSE':>10} | {'Test MSE':>10}")
    print("-" * 69)
    for r in results:
        print(
            f"{r['model']:<30} | {r['train_mse']:>10.6f} | "
            f"{r['val_mse']:>10.6f} | {r['test_mse']:>10.6f}"
        )
    print(f"\nMo hinh tot nhat theo Val MSE: {best_by_val['model']} (Test MSE = {best_by_val['test_mse']:.6f})")

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Saved results -> {out_json}")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Cascade Baseline Models (Mean, LinearRegression, GBR)")
    parser.add_argument("--cascade-dir", default=DEFAULT_CASCADE_DIR, help="Directory with cascade_{train,val,test}.txt")
    parser.add_argument("--author-map", default=DEFAULT_AUTHOR_MAP, help="Path to outp/author_id_map.tsv")
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PKL, help="Path to outp/global_node_metrics.pkl")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON, help="Output JSON results path")
    parser.add_argument("--no-strict", action="store_true", help="Skip strict per-line format assertions")
    args = parser.parse_args()

    run_baselines(
        cascade_dir=args.cascade_dir,
        map_path=args.author_map,
        metrics_path=args.metrics,
        seed=args.seed,
        out_json=args.out_json,
        validate_strict=not args.no_strict,
    )


if __name__ == "__main__":
    main()
