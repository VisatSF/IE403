"""
train_deepcas.py – Vòng huấn luyện, chọn mô hình trên val và đánh giá test cho DeepCas.

Quy trình chuẩn:
1. Sinh (hoặc nạp) cache random walk dạng memmap `.npy` cho `train`, `val`, `test`.
2. Giải phóng đồ thị toàn cục G khỏi RAM trước khi tạo mô hình PyTorch.
3. Huấn luyện trên `train` (hỗ trợ `--max-train` và trần thời gian `--time-limit`),
   chọn checkpoint có `val_mse` nhỏ nhất.
4. Đánh giá tập `test` ĐÚNG MỘT LẦN ở cuối cùng bằng checkpoint tốt nhất.
5. Xuất `<run_name>.json`, `<run_name>_loss.png` và cập nhật `runs_summary.csv`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from torch import nn

try:
    from task_c.build_walks import ensure_walk_cache
    from task_c.data_loader import load_author_id_map, load_global_graph
    from task_c.deepcas_model import (
        DEFAULT_B,
        DEFAULT_EMB,
        DEFAULT_GRU,
        DEFAULT_K,
        DEFAULT_MLP,
        DEFAULT_T,
        DeepCas,
    )
    from task_c.deepcas_walk import DEFAULT_ALPHA, MODES, configure_utf8_stdio
except ImportError:
    from build_walks import ensure_walk_cache
    from data_loader import load_author_id_map, load_global_graph
    from deepcas_model import (
        DEFAULT_B,
        DEFAULT_EMB,
        DEFAULT_GRU,
        DEFAULT_K,
        DEFAULT_MLP,
        DEFAULT_T,
        DeepCas,
    )
    from deepcas_walk import DEFAULT_ALPHA, MODES, configure_utf8_stdio


CSV_FIELDS = [
    "run_name",
    "cascade_dir",
    "format_version",
    "walk_mode",
    "seed",
    "n_train_full",
    "n_train_used",
    "n_val",
    "n_test",
    "max_train",
    "epochs_requested",
    "epochs_completed",
    "best_epoch",
    "batch_size",
    "lr",
    "emb_dim",
    "gru_hidden",
    "mlp_dims",
    "K",
    "T",
    "B",
    "alpha",
    "time_limit_seconds",
    "stopped_by_time_limit",
    "walk_seconds",
    "train_seconds",
    "eval_seconds",
    "total_seconds",
    "train_mse",
    "val_mse",
    "test_mse",
    "p_geo",
]


def _parse_mlp_dims(text: str) -> tuple[int, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return ()
    return tuple(int(p) for p in parts)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate_mse(
    model: DeepCas,
    walks_mm: np.ndarray,
    sizes_mm: np.ndarray,
    labels_mm: np.ndarray,
    indices: Optional[np.ndarray],
    batch_size: int,
) -> float:
    model.eval()
    total_se = 0.0
    total_n = 0
    n_total = len(indices) if indices is not None else len(labels_mm)
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            if indices is None:
                w_np = np.array(walks_mm[start:end], dtype=np.int64, copy=True)
                s_np = np.array(sizes_mm[start:end], dtype=np.int64, copy=True)
                y_np = np.array(labels_mm[start:end], dtype=np.float32, copy=True)
            else:
                idx = indices[start:end]
                w_np = np.array(walks_mm[idx], dtype=np.int64, copy=True)
                s_np = np.array(sizes_mm[idx], dtype=np.int64, copy=True)
                y_np = np.array(labels_mm[idx], dtype=np.float32, copy=True)
            pred = model(torch.from_numpy(w_np), torch.from_numpy(s_np))
            y_t = torch.from_numpy(y_np)
            total_se += float(((pred - y_t) ** 2).sum().item())
            total_n += len(y_np)
    return total_se / total_n if total_n > 0 else float("nan")


def _predict(model: DeepCas, walks_mm: np.ndarray, sizes_mm: np.ndarray, batch_size: int) -> np.ndarray:
    """Dự đoán f(g_c) cho toàn bộ một tập (dùng cho kiểm định ghép cặp)."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(sizes_mm), batch_size):
            end = min(start + batch_size, len(sizes_mm))
            w = torch.from_numpy(np.array(walks_mm[start:end], dtype=np.int64, copy=True))
            s_ = torch.from_numpy(np.array(sizes_mm[start:end], dtype=np.int64, copy=True))
            out.append(model(w, s_).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _plot_loss_curve(history: list[dict], best_epoch: int, out_path: Path, run_name: str) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    train_vals = [h["train_mse"] for h in history]
    val_vals = [h["val_mse"] for h in history]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(epochs, train_vals, marker="o", linewidth=1.8, label="Train MSE")
    ax.plot(epochs, val_vals, marker="s", linewidth=1.8, label="Val MSE")
    if best_epoch in epochs:
        idx = epochs.index(best_epoch)
        ax.axvline(best_epoch, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.scatter(
            [best_epoch],
            [val_vals[idx]],
            color="#d62728",
            zorder=5,
            s=65,
            label=f"Best Val (epoch {best_epoch}: {val_vals[idx]:.4f})",
        )
    ax.set_title(f"DeepCas Loss Curve – {run_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE trên log2(Δs + 1)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _upsert_summary_csv(csv_path: Path, row: dict) -> None:
    rows: list[dict] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for existing in reader:
                if existing.get("run_name") != row["run_name"]:
                    rows.append(existing)
    rows.append({k: row.get(k, "") for k in CSV_FIELDS})
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_training(args: argparse.Namespace) -> dict:
    t_total_start = time.perf_counter()
    _set_seed(args.seed)

    c_dir = Path(args.cascade_dir)
    g_path = Path(args.global_graph)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or f"run_{c_dir.name}_{args.walk_mode}_s{args.seed}"
    mlp_dims = _parse_mlp_dims(args.mlp_dims)

    G: Optional[nx.Graph] = None

    def _load_g() -> nx.Graph:
        print(f"Đang nạp đồ thị toàn cục từ {g_path}...")
        return load_global_graph(g_path)

    t_walk_start = time.perf_counter()
    caches = {}
    for split in ("train", "val", "test"):
        c_file = c_dir / f"cascade_{split}.txt"
        cache, G = ensure_walk_cache(
            cascade_path=c_file,
            split_name=split,
            global_graph=G,
            global_graph_path=g_path,
            graph_loader=_load_g,
            cache_root=args.cache_dir,
            mode=args.walk_mode,
            K=args.K,
            T=args.T,
            alpha=args.alpha,
            seed=args.seed,
            fmt=args.fmt,
            force=args.force_walks,
        )
        caches[split] = cache

    # Xác định số nút của đồ thị nền trước khi giải phóng G để tiết kiệm RAM.
    n_nodes = 0
    if args.author_map and Path(args.author_map).exists():
        id_map = load_author_id_map(args.author_map)
        if id_map:
            n_nodes = max(id_map.keys()) + 1
        del id_map
    elif G is not None and G.number_of_nodes() > 0:
        n_nodes = int(max(G.nodes())) + 1

    del G
    gc.collect()
    walk_seconds = time.perf_counter() - t_walk_start

    train_walks, train_sizes, train_labels = caches["train"].open_arrays()
    val_walks, val_sizes, val_labels = caches["val"].open_arrays()
    test_walks, test_sizes, test_labels = caches["test"].open_arrays()

    max_walk_id = max(
        int(train_walks.max()) if len(train_walks) else 0,
        int(val_walks.max()) if len(val_walks) else 0,
        int(test_walks.max()) if len(test_walks) else 0,
    )
    n_nodes = max(n_nodes, max_walk_id, 1)

    n_train_full = len(train_labels)
    if args.max_train is not None:
        if args.max_train < 1:
            raise ValueError("--max-train phải >= 1")
        if args.max_train < n_train_full:
            rng_sub = np.random.default_rng(args.seed)
            train_indices = np.sort(rng_sub.choice(n_train_full, size=args.max_train, replace=False))
            train_filter = (
                f"giả định thử nghiệm: lấy mẫu ngẫu nhiên không hoàn lại --max-train={args.max_train} "
                f"(seed={args.seed})"
            )
        else:
            train_indices = np.arange(n_train_full, dtype=np.int64)
            train_filter = "theo bộ cascade bàn giao của Task B, không lọc thêm"
    else:
        train_indices = np.arange(n_train_full, dtype=np.int64)
        train_filter = "theo bộ cascade bàn giao của Task B, không lọc thêm"

    n_train_used = len(train_indices)
    pretrained = None
    if args.pretrained_emb:
        pretrained = torch.from_numpy(np.load(args.pretrained_emb).astype(np.float32))
        if tuple(pretrained.shape) != (n_nodes, args.emb_dim):
            raise ValueError(
                f"--pretrained-emb có shape {tuple(pretrained.shape)}, cần {(n_nodes, args.emb_dim)}"
            )
    model = DeepCas(
        n_nodes=n_nodes,
        emb_dim=args.emb_dim,
        gru_hidden=args.gru_hidden,
        K=args.K,
        T=args.T,
        B=args.B,
        mlp_dims=mlp_dims,
        dropout=args.dropout,
        pretrained=pretrained,
        size_feature=bool(args.size_feature),
    )
    if args.freeze_emb:
        model.embedding.weight.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    print(
        f"[{run_name}] n_nodes={n_nodes:,} | train={n_train_used:,}/{n_train_full:,} | "
        f"val={len(val_labels):,} | test={len(test_labels):,} | mode={args.walk_mode} | "
        f"time_limit={args.time_limit:.1f}s"
    )

    t_train_start = time.perf_counter()
    best_val_mse = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stopped_by_time_limit = False
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng_ep = np.random.default_rng(args.seed + epoch)
        perm = train_indices[rng_ep.permutation(n_train_used)]
        epoch_se = 0.0
        epoch_count = 0

        for start in range(0, n_train_used, args.batch_size):
            if args.time_limit > 0 and (time.perf_counter() - t_train_start) >= args.time_limit:
                stopped_by_time_limit = True
                break
            batch_idx = perm[start : start + args.batch_size]
            w_t = torch.from_numpy(np.array(train_walks[batch_idx], dtype=np.int64, copy=True))
            s_t = torch.from_numpy(np.array(train_sizes[batch_idx], dtype=np.int64, copy=True))
            y_t = torch.from_numpy(np.array(train_labels[batch_idx], dtype=np.float32, copy=True))

            optimizer.zero_grad()
            pred = model(w_t, s_t)
            loss = nn.functional.mse_loss(pred, y_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            bs = len(batch_idx)
            epoch_se += float(loss.item()) * bs
            epoch_count += bs

        if epoch_count > 0:
            epoch_train_mse = epoch_se / epoch_count
            val_mse = _evaluate_mse(
                model, val_walks, val_sizes, val_labels, None, args.eval_batch_size
            )
            elapsed_ep = time.perf_counter() - t_train_start
            p_geo_val = float(model.p_geo.item())
            history.append(
                {
                    "epoch": epoch,
                    "steps_samples": epoch_count,
                    "train_mse": round(epoch_train_mse, 6),
                    "val_mse": round(val_mse, 6),
                    "p_geo": round(p_geo_val, 6),
                    "elapsed_seconds": round(elapsed_ep, 2),
                }
            )
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  epoch {epoch:2d}/{args.epochs} | samples={epoch_count:,} | "
                f"train_mse={epoch_train_mse:.5f} | val_mse={val_mse:.5f} | "
                f"p_geo={p_geo_val:.4f} | t={elapsed_ep:.1f}s"
            )

        if stopped_by_time_limit:
            print(f"  [!] Dừng sớm ở epoch {epoch} do đạt trần thời gian {args.time_limit:.1f}s")
            break

    train_seconds = time.perf_counter() - t_train_start

    # Đánh giá cuối cùng bằng checkpoint tốt nhất trên val; tập test chỉ dùng MỘT LẦN ở đây.
    t_eval_start = time.perf_counter()
    model.load_state_dict(best_state)
    final_train_mse = _evaluate_mse(
        model, train_walks, train_sizes, train_labels, np.sort(train_indices), args.eval_batch_size
    )
    final_val_mse = _evaluate_mse(
        model, val_walks, val_sizes, val_labels, None, args.eval_batch_size
    )
    final_test_mse = _evaluate_mse(
        model, test_walks, test_sizes, test_labels, None, args.eval_batch_size
    )
    out_dir_preds = Path(args.out_dir)
    out_dir_preds.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir_preds / f"{run_name}_preds.npz",
        val_pred=_predict(model, val_walks, val_sizes, args.eval_batch_size),
        val_true=np.asarray(val_labels, dtype=np.float32),
        test_pred=_predict(model, test_walks, test_sizes, args.eval_batch_size),
        test_true=np.asarray(test_labels, dtype=np.float32),
    )
    eval_seconds = time.perf_counter() - t_eval_start
    total_seconds = time.perf_counter() - t_total_start

    learned_p_geo = float(model.p_geo.item())
    learned_step_att = [round(float(v), 6) for v in model.step_attention.detach().tolist()]

    loss_plot_path = out_dir / f"{run_name}_loss.png"
    _plot_loss_curve(history, best_epoch, loss_plot_path, run_name)

    cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
    fmt_ver = caches["train"].stats.get("format_version", "unknown")

    result = {
        "run_name": run_name,
        "command": cmd_str,
        "cascade_dir": str(c_dir),
        "global_graph": str(g_path),
        "format_version": fmt_ver,
        "train_filter": train_filter,
        "walk_mode": args.walk_mode,
        "seed": args.seed,
        "n_nodes": n_nodes,
        "n_train_full": n_train_full,
        "n_train_used": n_train_used,
        "n_val": int(len(val_labels)),
        "n_test": int(len(test_labels)),
        "hyperparams": {
            "emb_dim": args.emb_dim,
            "gru_hidden": args.gru_hidden,
            "mlp_dims": list(mlp_dims),
            "K": args.K,
            "T": args.T,
            "B": args.B,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "pretrained_emb": args.pretrained_emb,
            "freeze_emb": bool(args.freeze_emb),
            "size_feature": bool(args.size_feature),
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs_requested": args.epochs,
            "max_train": args.max_train,
            "time_limit_seconds": args.time_limit,
        },
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "stopped_by_time_limit": stopped_by_time_limit,
        "timing_seconds": {
            "walk_cache": round(walk_seconds, 2),
            "train": round(train_seconds, 2),
            "final_eval": round(eval_seconds, 2),
            "total": round(total_seconds, 2),
        },
        "metrics_mse_log2": {
            "train": round(final_train_mse, 6),
            "val": round(final_val_mse, 6),
            "test": round(final_test_mse, 6),
        },
        "learned_attention": {
            "p_geo": round(learned_p_geo, 6),
            "step_attention": learned_step_att,
        },
        "walk_stats": {split: caches[split].stats for split in ("train", "val", "test")},
        "history": history,
        "loss_plot": str(loss_plot_path),
    }

    json_path = out_dir / f"{run_name}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_row = {
        "run_name": run_name,
        "cascade_dir": str(c_dir),
        "format_version": fmt_ver,
        "walk_mode": args.walk_mode,
        "seed": args.seed,
        "n_train_full": n_train_full,
        "n_train_used": n_train_used,
        "n_val": int(len(val_labels)),
        "n_test": int(len(test_labels)),
        "max_train": "" if args.max_train is None else args.max_train,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "emb_dim": args.emb_dim,
        "gru_hidden": args.gru_hidden,
        "mlp_dims": args.mlp_dims,
        "K": args.K,
        "T": args.T,
        "B": args.B,
        "alpha": args.alpha,
        "time_limit_seconds": args.time_limit,
        "stopped_by_time_limit": stopped_by_time_limit,
        "walk_seconds": round(walk_seconds, 2),
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "total_seconds": round(total_seconds, 2),
        "train_mse": round(final_train_mse, 6),
        "val_mse": round(final_val_mse, 6),
        "test_mse": round(final_test_mse, 6),
        "p_geo": round(learned_p_geo, 6),
    }
    _upsert_summary_csv(out_dir / "runs_summary.csv", csv_row)

    print(
        f"Kết quả [{run_name}] (best_epoch={best_epoch}): "
        f"Train MSE={final_train_mse:.6f} | Val MSE={final_val_mse:.6f} | Test MSE={final_test_mse:.6f}"
    )
    print(f"Đã lưu: {json_path}, {loss_plot_path}, {out_dir / 'runs_summary.csv'}")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá DeepCas (Task C)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--global-graph", default="outp/global_graph.txt")
    parser.add_argument("--author-map", default="outp/author_id_map.tsv")
    parser.add_argument("--cascade-dir", default="outp/cascades")
    parser.add_argument("--cache-dir", default="task_c/cache")
    parser.add_argument("--out-dir", default="task_c/results")
    parser.add_argument("--fmt", choices=("auto", "v2", "legacy"), default="auto")
    parser.add_argument("--walk-mode", choices=MODES, default="deg_G")
    parser.add_argument("--K", type=int, default=DEFAULT_K)
    parser.add_argument("--T", type=int, default=DEFAULT_T)
    parser.add_argument("--B", type=int, default=DEFAULT_B)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--emb-dim", type=int, default=DEFAULT_EMB)
    parser.add_argument("--gru-hidden", type=int, default=DEFAULT_GRU)
    parser.add_argument("--mlp-dims", default=",".join(str(x) for x in DEFAULT_MLP))
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--pretrained-emb", default=None, help="file .npy (n_nodes, emb_dim), vd. từ embed_nodes.py")
    parser.add_argument("--freeze-emb", action="store_true", help="giữ cố định embedding khởi tạo")
    parser.add_argument("--size-feature", action="store_true", help="mở rộng so với bài: nối log2(sz+1) vào đầu vào MLP")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--time-limit", type=float, default=300.0, help="Trần thời gian huấn luyện (giây)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-walks", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    configure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
