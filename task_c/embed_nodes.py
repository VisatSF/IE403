"""Embedding nút bằng node2vec (p = q = 1, tức DeepWalk có trọng số) trên đồ thị G.

DeepCas khởi tạo ma trận embedding bằng node2vec trên G (mục 3.5 của bài). Script
này sinh các random walk bậc nhất theo trọng số cạnh bằng numpy, rồi huấn luyện
skip-gram bằng gensim. Kết quả là file .npy hình (n_nodes, dim), hàng i là nút i.

    python task_c/embed_nodes.py --out outp/node2vec_50.npy --dim 50

Chạy lại được với cùng --seed (đặt workers=1 nếu cần kết quả giống từng bit).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_csr(path: Path, n_nodes: int):
    """Đọc global_graph.txt (1 hoặc 2 tab, LF hoặc CRLF) thành CSR với trọng số tích luỹ."""
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    targets: list[int] = []
    weights: list[float] = []
    rows: dict[int, tuple[list[int], list[float]]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        for raw in source:
            cols = [c for c in raw.rstrip("\r\n").split("\t") if c]
            if not cols:
                continue
            nbrs = [t.split(":", 1) for t in cols[1:] if t != "null"]
            rows[int(cols[0])] = ([int(a) for a, _ in nbrs], [float(b) for _, b in nbrs])
    for u in range(n_nodes):
        t, w = rows.get(u, ([], []))
        targets.extend(t)
        weights.extend(w)
        indptr[u + 1] = indptr[u] + len(t)
    return indptr, np.asarray(targets, dtype=np.int64), np.asarray(weights, dtype=np.float64)


def random_walks(indptr, targets, weights, walks_per_node: int, length: int, rng) -> np.ndarray:
    """Walk bậc nhất theo trọng số cạnh; -1 đánh dấu walk đã dừng ở nút cụt."""
    n_nodes = len(indptr) - 1
    cum = np.cumsum(weights)
    row_start_cum = np.where(indptr[:-1] > 0, cum[np.maximum(indptr[:-1] - 1, 0)], 0.0)
    row_total = np.where(indptr[1:] > indptr[:-1], cum[np.maximum(indptr[1:] - 1, 0)] - row_start_cum, 0.0)
    out = np.full((n_nodes * walks_per_node, length), -1, dtype=np.int32)
    cur = np.tile(np.arange(n_nodes, dtype=np.int64), walks_per_node)
    out[:, 0] = cur
    alive = np.ones(len(cur), dtype=bool)
    for step in range(1, length):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        nodes = cur[idx]
        ok = row_total[nodes] > 0
        alive[idx[~ok]] = False
        idx, nodes = idx[ok], nodes[ok]
        if idx.size == 0:
            break
        pick = row_start_cum[nodes] + rng.random(idx.size) * row_total[nodes]
        pos = np.searchsorted(cum, pick, side="right")
        pos = np.clip(pos, indptr[nodes], indptr[nodes + 1] - 1)
        cur[idx] = targets[pos]
        out[idx, step] = cur[idx]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", default="outp/global_graph.txt")
    parser.add_argument("--author-map", default="outp/author_id_map.tsv")
    parser.add_argument("--out", default="outp/node2vec_50.npy")
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument("--walks-per-node", type=int, default=10)
    parser.add_argument("--length", type=int, default=40)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from gensim.models import Word2Vec

    with open(args.author_map, encoding="utf-8") as f:
        n_nodes = sum(1 for _ in f) - 1
    rng = np.random.default_rng(args.seed)
    indptr, targets, weights = load_csr(Path(args.graph), n_nodes)
    print(f"G: {n_nodes:,} nút, {len(targets):,} cạnh")
    walks = random_walks(indptr, targets, weights, args.walks_per_node, args.length, rng)
    sentences = [[str(v) for v in row if v >= 0] for row in walks]
    sentences = [s for s in sentences if len(s) > 1]
    print(f"{len(sentences):,} walk dùng được, độ dài trung bình {np.mean([len(s) for s in sentences]):.1f}")
    model = Word2Vec(
        sentences, vector_size=args.dim, window=args.window, min_count=1, sg=1,
        negative=5, workers=args.workers, epochs=args.epochs, seed=args.seed,
    )
    emb = np.zeros((n_nodes, args.dim), dtype=np.float32)
    rng2 = np.random.default_rng(args.seed + 1)
    missing = 0
    for i in range(n_nodes):
        key = str(i)
        if key in model.wv:
            emb[i] = model.wv[key]
        else:  # nút cô lập hoàn toàn: khởi tạo ngẫu nhiên nhỏ
            emb[i] = rng2.normal(0, 0.1, args.dim)
            missing += 1
    np.save(args.out, emb)
    print(f"Đã lưu {args.out} {emb.shape}; {missing:,} nút không xuất hiện trong walk")


if __name__ == "__main__":
    main()
