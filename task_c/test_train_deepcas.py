"""Kiểm thử train_deepcas.py: pipeline end-to-end, --max-train và --time-limit."""

import csv
import json
import math
import time

import pytest

from train_deepcas import build_arg_parser, run_training


def _write_synthetic_dataset(root):
    g_path = root / "global_graph.txt"
    g_path.write_text(
        "0\t1:2\t2:1\n1\t2:3\n2\t0:1\n3\tnull\n",
        encoding="utf-8",
    )
    a_map = root / "author_id_map.tsv"
    a_map.write_text(
        "node_id\tauthor_name\n0\tA\n1\tB\n2\tC\n3\tD\n",
        encoding="utf-8",
    )

    c_dir = root / "cascades"
    c_dir.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", 12), ("val", 4), ("test", 4)):
        lines = []
        for i in range(n):
            ds = i % 4
            lbl = math.log2(ds + 1)
            lines.append(
                f"{split}_{i}\t0\t3\t0 1 2\t0:1:2 1:2:3\t{ds}\t{lbl:.10f}"
            )
        (c_dir / f"cascade_{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return g_path, a_map, c_dir


def test_train_deepcas_end_to_end_and_max_train(tmp_path):
    g_path, a_map, c_dir = _write_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "results"
    cache_dir = tmp_path / "cache"

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--run-name", "unit_run",
            "--global-graph", str(g_path),
            "--author-map", str(a_map),
            "--cascade-dir", str(c_dir),
            "--cache-dir", str(cache_dir),
            "--out-dir", str(out_dir),
            "--walk-mode", "deg_G",
            "--K", "10",
            "--T", "4",
            "--B", "5",
            "--emb-dim", "8",
            "--gru-hidden", "4",
            "--mlp-dims", "8",
            "--epochs", "2",
            "--batch-size", "4",
            "--max-train", "6",
            "--time-limit", "30",
            "--seed", "123",
        ]
    )
    res = run_training(args)
    assert res["n_train_full"] == 12
    assert res["n_train_used"] == 6
    assert res["epochs_completed"] == 2
    assert res["best_epoch"] in (1, 2)
    assert math.isfinite(res["metrics_mse_log2"]["train"])
    assert math.isfinite(res["metrics_mse_log2"]["val"])
    assert math.isfinite(res["metrics_mse_log2"]["test"])

    assert (out_dir / "unit_run.json").exists()
    assert (out_dir / "unit_run_loss.png").exists()
    assert (out_dir / "runs_summary.csv").exists()

    saved = json.loads((out_dir / "unit_run.json").read_text(encoding="utf-8"))
    assert saved["metrics_mse_log2"] == res["metrics_mse_log2"]
    with (out_dir / "runs_summary.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["run_name"] == "unit_run"


def test_train_deepcas_respects_time_limit(tmp_path, monkeypatch):
    g_path, a_map, c_dir = _write_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "results"
    cache_dir = tmp_path / "cache"

    # Tạo trễ nhẹ mỗi bước để đảm bảo vượt trần thời gian nhỏ
    real_perf = time.perf_counter
    calls = {"n": 0}

    def fake_perf():
        calls["n"] += 1
        return real_perf() + (0.05 * calls["n"])

    monkeypatch.setattr("train_deepcas.time.perf_counter", fake_perf)

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--run-name", "timeout_run",
            "--global-graph", str(g_path),
            "--author-map", str(a_map),
            "--cascade-dir", str(c_dir),
            "--cache-dir", str(cache_dir),
            "--out-dir", str(out_dir),
            "--K", "10",
            "--T", "4",
            "--emb-dim", "8",
            "--gru-hidden", "4",
            "--mlp-dims", "8",
            "--epochs", "5",
            "--batch-size", "2",
            "--time-limit", "0.02",
            "--seed", "42",
        ]
    )
    res = run_training(args)
    assert res["stopped_by_time_limit"] is True
    assert math.isfinite(res["metrics_mse_log2"]["test"])
