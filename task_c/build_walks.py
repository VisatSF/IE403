"""
build_walks.py – Sinh và lưu cache random walk (memmap .npy) từ dữ liệu cascade thật.

Dùng `RandomWalkSampler` trong `deepcas_walk.py`, lưu ra `task_c/cache/<key>/`:
- `walks.npy` : int32 (N, K, T), mã nút đã +1, 0 là PAD
- `sizes.npy` : int32 (N,), số nút |V_c^t|
- `labels.npy`: float32 (N,), nhãn log2(Δs + 1)
- `stats.json`: số đo độ dài chuỗi trung bình, tỉ lệ chuỗi bị cắt vì nút cụt, ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import networkx as nx
import numpy as np

try:
    from task_c.data_loader import iter_cascades, load_global_graph
    from task_c.deepcas_model import DEFAULT_K, DEFAULT_T, PAD
    from task_c.deepcas_walk import DEFAULT_ALPHA, MODES, RandomWalkSampler, configure_utf8_stdio
except ImportError:
    from data_loader import iter_cascades, load_global_graph
    from deepcas_model import DEFAULT_K, DEFAULT_T, PAD
    from deepcas_walk import DEFAULT_ALPHA, MODES, RandomWalkSampler, configure_utf8_stdio

__all__ = ["WalkCache", "ensure_walk_cache", "compute_file_sha256"]


@dataclass(slots=True)
class WalkCache:
    """Tham chiếu tới bộ cache walks đã sinh trên đĩa."""

    cache_dir: Path
    walks_path: Path
    sizes_path: Path
    labels_path: Path
    stats_path: Path
    stats: dict

    def open_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        walks = np.load(self.walks_path, mmap_mode="r")
        sizes = np.load(self.sizes_path, mmap_mode="r")
        labels = np.load(self.labels_path, mmap_mode="r")
        return walks, sizes, labels


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _count_nonempty_lines(path: Path) -> tuple[int, str]:
    count = 0
    detected_fmt = "empty"
    with path.open("r", encoding="utf-8", newline="") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if count == 0:
                n_fields = len(line.split("\t"))
                if n_fields == 7:
                    detected_fmt = "v2"
                elif n_fields == 5:
                    detected_fmt = "legacy"
                else:
                    detected_fmt = f"cols{n_fields}"
            count += 1
    return count, detected_fmt


def ensure_walk_cache(
    cascade_path: str | Path,
    split_name: str,
    global_graph: Optional[nx.Graph] = None,
    global_graph_path: Optional[str | Path] = None,
    graph_loader: Optional[Callable[[], nx.Graph]] = None,
    cache_root: str | Path = "task_c/cache",
    mode: str = "deg_G",
    K: int = DEFAULT_K,
    T: int = DEFAULT_T,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
    fmt: str = "auto",
    strict: bool = True,
    force: bool = False,
) -> tuple[WalkCache, Optional[nx.Graph]]:
    """Đảm bảo cache walks tồn tại và khớp hash đầu vào; sinh mới nếu chưa có."""
    if mode not in MODES:
        raise ValueError(f"mode phải thuộc {MODES}, nhận {mode!r}")

    c_path = Path(cascade_path)
    n_cascades, detected_fmt = _count_nonempty_lines(c_path)
    fmt_tag = detected_fmt if fmt == "auto" else fmt
    cascade_hash = compute_file_sha256(c_path)[:12]

    if mode == "deg_c":
        graph_tag = "noG"
    elif global_graph_path is not None:
        graph_tag = compute_file_sha256(global_graph_path)[:8]
    elif global_graph is not None:
        graph_tag = f"n{global_graph.number_of_nodes()}e{global_graph.number_of_edges()}"
    else:
        raise ValueError(f"Chế độ {mode!r} cần global_graph hoặc global_graph_path")

    cache_key = f"{split_name}_{fmt_tag}_{mode}_K{K}_T{T}_a{alpha:g}_s{seed}_{cascade_hash}_{graph_tag}"
    out_dir = Path(cache_root) / cache_key
    walks_path = out_dir / "walks.npy"
    sizes_path = out_dir / "sizes.npy"
    labels_path = out_dir / "labels.npy"
    stats_path = out_dir / "stats.json"

    if (
        not force
        and stats_path.exists()
        and walks_path.exists()
        and sizes_path.exists()
        and labels_path.exists()
    ):
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        return WalkCache(out_dir, walks_path, sizes_path, labels_path, stats_path, stats), global_graph

    if global_graph is None and mode in ("deg_G", "edge"):
        if graph_loader is not None:
            global_graph = graph_loader()
        elif global_graph_path is not None:
            global_graph = load_global_graph(global_graph_path)
        else:
            raise ValueError(f"Thiếu đồ thị toàn cục G cho chế độ {mode!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Xóa stats cũ nếu đang rebuild để tránh đọc nhầm cache dở dang
    if stats_path.exists():
        stats_path.unlink()

    t0 = time.perf_counter()
    sampler = RandomWalkSampler(
        global_graph=global_graph,
        mode=mode,
        K=K,
        T=T,
        alpha=alpha,
        seed=seed,
    )

    walks_mm = np.lib.format.open_memmap(
        walks_path, mode="w+", dtype=np.int32, shape=(n_cascades, K, T)
    )
    sizes_arr = np.empty(n_cascades, dtype=np.int32)
    labels_arr = np.empty(n_cascades, dtype=np.float32)

    total_nodes = 0
    total_edges = 0
    zero_edge_cascades = 0
    total_walks = 0
    sum_walk_len = 0
    truncated_walks = 0
    len1_walks = 0
    full_len_walks = 0
    walks_with_edges = 0
    sum_walk_len_with_edges = 0
    truncated_with_edges = 0
    length_hist = [0] * (T + 1)

    for idx, rec in enumerate(iter_cascades(c_path, fmt=fmt, strict=strict)):
        sizes_arr[idx] = rec.num_nodes
        labels_arr[idx] = rec.label
        total_nodes += rec.num_nodes
        n_edges = len(rec.edges)
        total_edges += n_edges
        has_edges = n_edges > 0
        if not has_edges:
            zero_edge_cascades += 1

        g = rec.to_digraph()
        walks = sampler.sample(g)

        row = np.full((K, T), PAD, dtype=np.int32)
        for k, walk in enumerate(walks[:K]):
            w_len = len(walk)
            if w_len > T:
                w_len = T
                walk = walk[:T]
            if w_len > 0:
                row[k, :w_len] = np.asarray(walk, dtype=np.int32) + 1
            total_walks += 1
            sum_walk_len += w_len
            length_hist[w_len] += 1
            if w_len < T:
                truncated_walks += 1
            if w_len == 1:
                len1_walks += 1
            if w_len == T:
                full_len_walks += 1
            if has_edges:
                walks_with_edges += 1
                sum_walk_len_with_edges += w_len
                if w_len < T:
                    truncated_with_edges += 1
        walks_mm[idx] = row

    walks_mm.flush()
    del walks_mm
    np.save(sizes_path, sizes_arr)
    np.save(labels_path, labels_arr)
    elapsed = time.perf_counter() - t0

    stats = {
        "split": split_name,
        "cascade_path": str(c_path),
        "format_version": fmt_tag,
        "mode": mode,
        "K": K,
        "T": T,
        "alpha": alpha,
        "seed": seed,
        "num_cascades": n_cascades,
        "avg_num_nodes": round(total_nodes / n_cascades, 4) if n_cascades else 0.0,
        "avg_num_edges": round(total_edges / n_cascades, 4) if n_cascades else 0.0,
        "zero_edge_cascades": zero_edge_cascades,
        "zero_edge_cascade_rate": round(zero_edge_cascades / n_cascades, 6) if n_cascades else 0.0,
        "total_walks": total_walks,
        "avg_walk_length": round(sum_walk_len / total_walks, 4) if total_walks else 0.0,
        "truncated_by_dead_end_walks": truncated_walks,
        "truncated_by_dead_end_rate": round(truncated_walks / total_walks, 6) if total_walks else 0.0,
        "len1_walks": len1_walks,
        "len1_walk_rate": round(len1_walks / total_walks, 6) if total_walks else 0.0,
        "full_len_T_walks": full_len_walks,
        "full_len_T_rate": round(full_len_walks / total_walks, 6) if total_walks else 0.0,
        "avg_walk_length_with_edges": (
            round(sum_walk_len_with_edges / walks_with_edges, 4) if walks_with_edges else 0.0
        ),
        "truncated_by_dead_end_rate_with_edges": (
            round(truncated_with_edges / walks_with_edges, 6) if walks_with_edges else 0.0
        ),
        "length_histogram": {str(i): length_hist[i] for i in range(1, T + 1)},
        "build_seconds": round(elapsed, 2),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return WalkCache(out_dir, walks_path, sizes_path, labels_path, stats_path, stats), global_graph


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Sinh và lưu cache random walk cho các tập cascade")
    parser.add_argument("--global-graph", default="outp/global_graph.txt")
    parser.add_argument("--cascade-dir", default="outp/cascades")
    parser.add_argument("--cache-dir", default="task_c/cache")
    parser.add_argument("--mode", choices=MODES, default="deg_G")
    parser.add_argument("--K", type=int, default=DEFAULT_K)
    parser.add_argument("--T", type=int, default=DEFAULT_T)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fmt", choices=("auto", "v2", "legacy"), default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    c_dir = Path(args.cascade_dir)
    g_path = Path(args.global_graph)
    G: Optional[nx.Graph] = None

    def _load_g() -> nx.Graph:
        print(f"Đang nạp đồ thị toàn cục từ {g_path}...")
        return load_global_graph(g_path)

    for split in ("train", "val", "test"):
        c_file = c_dir / f"cascade_{split}.txt"
        cache, G = ensure_walk_cache(
            cascade_path=c_file,
            split_name=split,
            global_graph=G,
            global_graph_path=g_path,
            graph_loader=_load_g,
            cache_root=args.cache_dir,
            mode=args.mode,
            K=args.K,
            T=args.T,
            alpha=args.alpha,
            seed=args.seed,
            fmt=args.fmt,
            force=args.force,
        )
        s = cache.stats
        print(
            f"[{split:5s}] mode={s['mode']} | N={s['num_cascades']:,} | "
            f"zero_edge={s['zero_edge_cascade_rate']*100:.2f}% | "
            f"avg_len={s['avg_walk_length']:.3f} (with_edges={s['avg_walk_length_with_edges']:.3f}) | "
            f"cut_dead_end={s['truncated_by_dead_end_rate']*100:.2f}% "
            f"(with_edges={s['truncated_by_dead_end_rate_with_edges']*100:.2f}%) | "
            f"t={s['build_seconds']:.2f}s"
        )


if __name__ == "__main__":
    main()
