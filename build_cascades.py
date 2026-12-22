#!/usr/bin/env python3
"""Build DeepCas-style AMiner paper cascades and regression targets.

The AMiner dump contains publication years, not exact dates. For a root paper
published in year y, V^t holds its authors plus the authors of papers citing it
in years y..y+t (``--exclude-same-year`` starts at y+1); V^(t+dt) extends this
through y+t+dt. Cascade edges are the subgraph of the static historical G
induced by V^t (DeepCas section 3.1). Only authors that exist in G are kept.

DeepCas Table 1 reports about 3,000 training cascades, which is far fewer than
the number of AMiner papers from 2003 to 2007. The paper does not state its
selection rule. ``--min-size`` (default 10) keeps cascades with |V^t| >= 10,
the simplest rule that brings the counts and mean sizes close to Table 1. It
is an assumption of this project and is listed as such in the README.

Memory: the dump is streamed twice and only compact integer sets are kept, so
the script runs in roughly 1 GB of RAM instead of loading all 3.2M papers.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_COUNTS = {"train": 3044, "val": 509, "test": 517}


@dataclass
class Cascade:
    """One paper cascade (integer author IDs), its induced graph, and target."""

    paper_id: str
    year: int
    start_node: int
    nodes: frozenset[int]
    edges: dict[tuple[int, int], int]
    delta_s: int
    label: float
    has_citation_in_t: bool


def iter_records(path: Path) -> Iterator[tuple[str, int | None, tuple[str, ...], list[str]]]:
    """Stream AMiner's #index/#t/#@/#% records as (id, year, authors, refs)."""
    pid: str | None = None
    year: int | None = None
    authors: tuple[str, ...] = ()
    refs: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for raw in source:
            line = raw.rstrip("\r\n")
            if not line:
                if pid:
                    yield pid, year, authors, refs
                pid, year, authors, refs = None, None, (), []
            elif line.startswith("#index"):
                pid = line[6:].strip()
            elif line.startswith("#t"):
                try:
                    year = int(line[2:].strip())
                except ValueError:
                    year = None
            elif line.startswith("#@"):
                authors = tuple(a.strip() for a in line[2:].split(",") if a.strip())
            elif line.startswith("#%"):
                refs.append(line[2:].strip())
    if pid:
        yield pid, year, authors, refs


def load_author_ids(path: Path) -> dict[str, int]:
    """Load `node_id<TAB>author_name`, rejecting duplicate IDs or names."""
    result: dict[str, int] = {}
    seen_ids: set[int] = set()
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        header = next(reader, None)
        if header != ["node_id", "author_name"]:
            raise ValueError(f"Unexpected author map header in {path}: {header!r}")
        for row_no, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Malformed author map row {row_no}")
            node_id, name = int(row[0]), row[1]
            if name in result or node_id in seen_ids:
                raise ValueError(f"Duplicate author or node ID at row {row_no}")
            result[name] = node_id
            seen_ids.add(node_id)
    return result


def load_global_graph(path: Path, n_nodes: int) -> dict[int, dict[int, int]]:
    """Read the DeepCas adjacency text (1 or 2 tabs, LF or CRLF) as nested dicts."""
    adj: dict[int, dict[int, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as source:
        for line_no, raw in enumerate(source, start=1):
            columns = [c for c in raw.rstrip("\r\n").split("\t") if c != ""]
            if not columns:
                continue
            try:
                source_id = int(columns[0])
            except ValueError as exc:
                raise ValueError(f"Invalid source node ID on graph line {line_no}") from exc
            if not 0 <= source_id < n_nodes:
                raise ValueError(f"Node ID {source_id} on graph line {line_no} is missing from author map")
            nbrs: dict[int, int] = {}
            for token in columns[1:]:
                if token == "null":
                    continue
                try:
                    target_text, weight_text = token.split(":", 1)
                    target_id, weight = int(target_text), int(weight_text)
                except ValueError as exc:
                    raise ValueError(f"Invalid edge token {token!r} on graph line {line_no}") from exc
                if not 0 <= target_id < n_nodes:
                    raise ValueError(f"Target node ID {target_id} on graph line {line_no} is missing from author map")
                nbrs[target_id] = weight
            adj[source_id] = nbrs
    return adj


@dataclass
class RootWindow:
    """Authors of a root paper and of its citers, bucketed by citation year offset."""

    year: int
    authors: tuple[int, ...]
    first_author: int
    by_offset: list[set[int]]


def collect_windows(
    path: Path, id_map: dict[str, int], max_offset: int
) -> tuple[dict[str, RootWindow], dict[str, int]]:
    """Two streaming passes: pick root papers, then bucket citing authors by year offset."""
    dropped: dict[str, int] = defaultdict(int)
    roots: dict[str, RootWindow] = {}
    for pid, year, authors, _refs in iter_records(path):
        if year is None or not 2003 <= year <= 2009:
            continue
        if not authors or authors[0] not in id_map:
            dropped["first_author_not_in_global_graph"] += 1
            continue
        ids = tuple(dict.fromkeys(id_map[a] for a in authors if a in id_map))
        roots[pid] = RootWindow(year, ids, id_map[authors[0]], [set() for _ in range(max_offset + 1)])
    print(f"Pass 1: {len(roots):,} root papers (2003-2009, first author in G)")
    for pid, year, authors, refs in iter_records(path):
        if year is None or year < 2003 or not refs:
            continue
        ids = [id_map[a] for a in authors if a in id_map]
        if not ids:
            continue
        for ref in set(refs):
            window = roots.get(ref)
            if window is None or ref == pid:
                continue
            offset = year - window.year
            if 0 <= offset <= max_offset:
                window.by_offset[offset].update(ids)
    print("Pass 2: citing authors attached")
    return roots, dropped


def construct_cascades(
    windows: dict[str, RootWindow],
    adj: dict[int, dict[int, int]],
    t_years: int,
    delta_years: int,
    include_same_year: bool = True,
) -> list[Cascade]:
    """Build cascade nodes, induced edges of G, and the growth label."""
    first_offset = 0 if include_same_year else 1
    cascades: list[Cascade] = []
    for pid, w in windows.items():
        nodes = set(w.authors)
        cited_in_t = False
        for off in range(first_offset, t_years + 1):
            if w.by_offset[off]:
                cited_in_t = True
                nodes.update(w.by_offset[off])
        horizon = set(nodes)
        for off in range(t_years + 1, t_years + delta_years + 1):
            horizon.update(w.by_offset[off])
        # DeepCas 3.1 defines E_c^t as the edges of G induced by V_c^t.
        edges = {
            (u, v): weight
            for u in nodes
            for v, weight in adj.get(u, {}).items()
            if v in nodes and v != u
        }
        delta_s = max(0, len(horizon) - len(nodes))
        cascades.append(Cascade(
            paper_id=pid, year=w.year, start_node=w.first_author, nodes=frozenset(nodes),
            edges=edges, delta_s=delta_s, label=math.log2(delta_s + 1), has_citation_in_t=cited_in_t,
        ))
    return cascades


def downsample_zero_growth(cascades: list[Cascade], seed: int) -> tuple[list[Cascade], int]:
    """Keep a seeded random half of zero-growth cascades; retain all others."""
    rng = random.Random(seed)
    zero = [c for c in cascades if c.delta_s == 0]
    nonzero = [c for c in cascades if c.delta_s != 0]
    keep_n = len(zero) // 2
    kept_zero = rng.sample(zero, keep_n) if keep_n else []
    selected = nonzero + kept_zero
    rng.shuffle(selected)
    return selected, len(zero)


def split_by_year(cascades: Iterable[Cascade]) -> dict[str, list[Cascade]]:
    """Split root papers into the requested chronological train/val/test sets."""
    result = {"train": [], "val": [], "test": []}
    for cascade in cascades:
        key = "train" if 2003 <= cascade.year <= 2007 else "val" if cascade.year == 2008 else "test"
        result[key].append(cascade)
    return result


def downsample_splits(
    splits: dict[str, list[Cascade]], seed: int
) -> tuple[dict[str, list[Cascade]], dict[str, tuple[int, int]]]:
    """Downsample zero-growth samples independently within each year split."""
    sampled: dict[str, list[Cascade]] = {}
    zero_counts: dict[str, tuple[int, int]] = {}
    for offset, name in enumerate(("train", "val", "test")):
        values = splits[name]
        sampled[name], zero_before = downsample_zero_growth(values, seed + offset)
        zero_counts[name] = (zero_before, sum(c.delta_s == 0 for c in sampled[name]))
    return sampled, zero_counts


def hypothesis_sets(
    cascades: list[Cascade], min_size: int, alt_cascades: list[Cascade]
) -> dict[str, list[Cascade]]:
    """Filter variants investigated for the Table 1 gap; the first key is the main config."""
    main_key = f"Cấu hình chính: kích thước V^t >= {min_size}"
    return {
        main_key: [c for c in cascades if len(c.nodes) >= min_size],
        "Không lọc kích thước (mọi bài gốc có tác giả đầu trong G)": cascades,
        "Có ít nhất một bài trích dẫn trong cửa sổ t": [c for c in cascades if c.has_citation_in_t],
        "Kích thước V^t >= 2": [c for c in cascades if len(c.nodes) >= 2],
        "Kích thước V^t >= 5": [c for c in cascades if len(c.nodes) >= 5],
        "Kích thước V^t >= 8": [c for c in cascades if len(c.nodes) >= 8],
        "Kích thước V^t >= 12": [c for c in cascades if len(c.nodes) >= 12],
        f"Kích thước V^t >= {min_size}, không tính trích dẫn cùng năm": [c for c in alt_cascades if len(c.nodes) >= min_size],
        "Có ít nhất một cạnh cảm sinh từ G": [c for c in cascades if c.edges],
    }


def evaluate_hypotheses(
    cascades: list[Cascade], min_size: int, alt_cascades: list[Cascade], seed: int
) -> tuple[list[dict[str, object]], dict[str, list[Cascade]]]:
    """Measure post-downsampling counts and mean graph sizes for each filter."""
    rows: list[dict[str, object]] = []
    selected_main: dict[str, list[Cascade]] = {}
    for index, (hypothesis, candidates) in enumerate(hypothesis_sets(cascades, min_size, alt_cascades).items()):
        raw_splits = split_by_year(candidates)
        sampled, _ = downsample_splits(raw_splits, seed)
        if index == 0:
            selected_main = sampled
        for split, values in sampled.items():
            rows.append({
                "hypothesis": hypothesis,
                "split": split,
                "count": len(values),
                "avg_nodes": statistics.mean(len(c.nodes) for c in values) if values else 0.0,
                "avg_edges": statistics.mean(len(c.edges) for c in values) if values else 0.0,
            })
    return rows, selected_main


def export_split(path: Path, cascades: list[Cascade]) -> None:
    """Write the seven-field tab-separated cascade format."""
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for cascade in cascades:
            ordered_nodes = sorted(cascade.nodes)
            if not ordered_nodes:
                continue
            start_id = cascade.start_node
            edge_tokens = [
                f"{u}:{v}:{weight}"
                for (u, v), weight in sorted(cascade.edges.items())
            ]
            edge_field = " ".join(edge_tokens) if edge_tokens else "null"
            node_field = " ".join(map(str, ordered_nodes))
            out.write(
                f"{cascade.paper_id}\t{start_id}\t{len(ordered_nodes)}\t{node_field}\t"
                f"{edge_field}\t{cascade.delta_s}\t{cascade.label:.12g}\n"
            )


def report_and_plot(
    raw_splits: dict[str, list[Cascade]],
    sampled_splits: dict[str, list[Cascade]],
    zero_counts: dict[str, tuple[int, int]],
    output_png: Path,
) -> dict[str, float | int]:
    """Print split comparison and plot Δs distributions before/after sampling."""
    total_before = sum(map(len, raw_splits.values()))
    total_after = sum(map(len, sampled_splits.values()))
    zero_before = sum(pair[0] for pair in zero_counts.values())
    zero_after = sum(pair[1] for pair in zero_counts.values())
    summary: dict[str, float | int] = {
        "total_before": total_before,
        "total_after": total_after,
        "zero_before_pct": 100.0 * zero_before / total_before if total_before else 0.0,
        "zero_after_pct": 100.0 * zero_after / total_after if total_after else 0.0,
    }
    paper_counts = {"train": 3044, "val": 509, "test": 517}
    paper_nodes = {"train": 16.4, "val": 10.6, "test": 8.8}
    paper_edges = {"train": 56.8, "val": 29.5, "test": 22.6}
    print("\nSplit comparison (DeepCas Table 1, AMiner, t=1 year):")
    print(f"{'set':<8}{'ours':>10}{'paper':>10}{'avg nodes':>14}{'paper':>10}{'avg edges':>14}{'paper':>10}")
    for name, values in sampled_splits.items():
        node_avg = statistics.mean(len(c.nodes) for c in values) if values else 0.0
        edge_avg = statistics.mean(len(c.edges) for c in values) if values else 0.0
        summary[f"{name}_count"] = len(values)
        summary[f"{name}_avg_nodes"] = node_avg
        summary[f"{name}_avg_edges"] = edge_avg
        print(f"{name:<8}{len(values):>10,}{paper_counts[name]:>10,}{node_avg:>14.2f}{paper_nodes[name]:>10.1f}{edge_avg:>14.2f}{paper_edges[name]:>10.1f}")
    print(f"Zero growth before downsampling: {zero_before:,}/{total_before:,} ({summary['zero_before_pct']:.2f}%)")
    print(f"Zero growth after downsampling:  {zero_after:,}/{total_after:,} ({summary['zero_after_pct']:.2f}%)")
    print("Note: DeepCas G has 842,542 edges; this project's author-pair G has 2,266,378, affecting induced cascade edges.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"train": "#2878b5", "val": "#f39c34", "test": "#4b9b62"}
    for name, values in raw_splits.items():
        ds = [c.delta_s for c in values]
        axes[0].hist(ds, bins=40, alpha=0.55, label=f"{name} (n={len(values):,})", color=colors[name])
    for name, values in sampled_splits.items():
        ds = [c.delta_s for c in values]
        axes[1].hist(ds, bins=40, alpha=0.55, label=f"{name} (n={len(values):,})", color=colors[name])
    axes[0].set(title="Δs trước khi giảm cascade tăng trưởng bằng 0", xlabel="Δs thô", ylabel="Số cascade")
    axes[1].set(title="Δs sau khi giảm 50% cascade tăng trưởng bằng 0", xlabel="Δs thô", ylabel="Số cascade")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)
    return summary


def plot_log_transform(splits: dict[str, list[Cascade]], output_png: Path) -> None:
    """Plot the outcome before (Δs) and after (y = log2(Δs + 1)) the log transform."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"train": "#2878b5", "val": "#f39c34", "test": "#4b9b62"}
    for name, values in splits.items():
        axes[0].hist([c.delta_s for c in values], bins=40, alpha=0.55, density=True,
                     label=f"{name} (n={len(values):,})", color=colors[name])
        axes[1].hist([c.label for c in values], bins=40, alpha=0.55, density=True,
                     label=f"{name} (n={len(values):,})", color=colors[name])
    axes[0].set(title="Δs trước biến đổi log (lệch phải, đuôi dài)", xlabel="Δs thô", ylabel="Mật độ")
    axes[1].set(title="Nhãn sau biến đổi log: y = log2(Δs + 1)", xlabel="y", ylabel="Mật độ")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def update_readme(
    path: Path,
    summary: dict[str, float | int],
    seed: int,
    hypothesis_rows: list[dict[str, object]],
    min_size: int,
) -> None:
    """Replace the managed Task B section, stats, assumptions, and hypothesis table."""
    start = "<!-- TASK_B_STATS_START -->"
    end = "<!-- TASK_B_STATS_END -->"
    rows = [
        f"1. Số mẫu sau lọc và downsample: train **{summary['train_count']:,}** (DeepCas 3,044), val **{summary['val_count']:,}** (509), test **{summary['test_count']:,}** (517).",
        f"2. Số nút trung bình/cascade: train **{summary['train_avg_nodes']:.2f}**, val **{summary['val_avg_nodes']:.2f}**, test **{summary['test_avg_nodes']:.2f}**.",
        f"3. Số cạnh trung bình/cascade: train **{summary['train_avg_edges']:.2f}**, val **{summary['val_avg_edges']:.2f}**, test **{summary['test_avg_edges']:.2f}**.",
        f"4. Cascade Δs = 0 trước downsampling: **{summary['zero_before_pct']:.2f}%**.",
        f"5. Cascade Δs = 0 sau downsampling: **{summary['zero_after_pct']:.2f}%**.",
    ]
    section = (
        f"{start}\n## Task B: Bộ dữ liệu cascade (2003–2009)\n\n"
        "Chạy lại bằng `python build_cascades.py` (có thể đặt `--seed N`). Đầu vào: "
        "`dblp.v8/dblp.txt`, `outp/global_graph.txt`, `outp/author_id_map.tsv`. "
        f"Seed: `{seed}`. Cascade gồm tác giả bài gốc và tác giả các bài trích dẫn trong cửa sổ. "
        "Cạnh là đồ thị con cảm sinh từ G: chỉ giữ cạnh có cả hai đầu trong danh sách nút, lấy trọng số từ `global_graph.txt`. "
        "Dữ liệu chỉ có năm xuất bản nên cửa sổ thời gian là xấp xỉ theo năm; trích dẫn cùng năm với bài gốc được tính vào V^t. "
        f"Cấu hình chính: bài gốc 2003–2009 có tác giả đầu thuộc G và **kích thước V^t >= {min_size}**. Ngưỡng kích thước này là **giả định của nhóm**, "
        "không được nêu trong bài báo: không có bộ lọc nào trong mục 4.1 giải thích việc Table 1 chỉ có khoảng 3.000 cascade train, "
        "và ngưỡng 10 nút cho số cascade train và số nút trung bình gần Table 1 nhất trong các ngưỡng đã thử. "
        "Số cascade val và test vẫn thấp hơn bài và số nút trung bình val và test cao hơn bài, nên bộ dữ liệu này là bản tái hiện gần đúng, không khớp hoàn toàn. "
        "G hiện tại có 2.266.378 cạnh, gấp 2,69 lần mốc 842.542 cạnh của bài nên số cạnh cascade có thể lệch.\n\n"
        + "\n".join(rows)
        + "\n\nCảnh báo: cascade có bài gốc năm 2007 dùng trích dẫn đến hết năm 2009 để tính nhãn (`t=1`, `Δt=1`).\n\n"
        + "### Khảo sát giả thuyết lọc mẫu\n\n"
        + "Số cascade và trung bình kích thước được tính sau khi giảm một nửa cascade có `Δs=0` trong từng tập.\n\n"
        + "| Giả thuyết | Tập | Số cascade | Nút TB | Cạnh TB |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {row['hypothesis']} | {row['split']} | {row['count']:,} | {row['avg_nodes']:.2f} | {row['avg_edges']:.2f} |"
            for row in hypothesis_rows
        )
        + f"\n\nDeepCas Table 1 (t=1) tham chiếu: 3.044/509/517 cascade; nút trung bình 16,4/10,6/8,8; cạnh trung bình 56,8/29,5/22,6 (train/val/test).\n{end}"
    )
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    if start in original and end in original:
        before, tail = original.split(start, 1)
        _, after = tail.split(end, 1)
        updated = before.rstrip() + "\n\n" + section + after
    else:
        updated = original.rstrip() + "\n\n" + section + "\n"
    path.write_text(updated, encoding="utf-8", newline="\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define command-line options for a fully reproducible pipeline run."""
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "dblp.v8" / "dblp.txt")
    parser.add_argument("--graph", type=Path, default=base / "outp" / "global_graph.txt")
    parser.add_argument("--id-map", type=Path, default=base / "outp" / "author_id_map.tsv")
    parser.add_argument("--output-dir", type=Path, default=base / "outp" / "cascades")
    parser.add_argument("--readme", type=Path, default=base / "README.md")
    parser.add_argument("--t-years", type=int, default=1)
    parser.add_argument("--delta-years", type=int, default=1)
    parser.add_argument("--seed", type=int, default=403)
    parser.add_argument("--min-size", type=int, default=10, help="keep cascades with |V^t| >= this (project assumption)")
    parser.add_argument("--exclude-same-year", action="store_true", help="do not count citations from the root paper's own year")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Stream the dump, build cascades, downsample, export, report, and update the README."""
    args = parse_args(argv)
    for required in (args.input, args.graph, args.id_map):
        if not required.is_file():
            raise FileNotFoundError(f"Required input not found: {required}")
    id_map = load_author_ids(args.id_map)
    print(f"Loading global graph: {args.graph}")
    adj = load_global_graph(args.graph, len(id_map))
    print(f"Graph: {len(adj):,} nodes, {sum(map(len, adj.values())):,} edges")

    print(f"Streaming AMiner data: {args.input}")
    windows, dropped = collect_windows(args.input, id_map, args.t_years + args.delta_years)
    cascades = construct_cascades(windows, adj, args.t_years, args.delta_years, not args.exclude_same_year)
    alt = construct_cascades(windows, adj, args.t_years, args.delta_years, args.exclude_same_year)
    print(f"Built {len(cascades):,} unfiltered cascades; dropped: {dict(dropped)}")
    hypothesis_rows, sampled_splits = evaluate_hypotheses(cascades, args.min_size, alt, args.seed)
    kept = [c for c in cascades if len(c.nodes) >= args.min_size]
    raw_splits = split_by_year(kept)
    _, zero_counts = downsample_splits(raw_splits, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in sampled_splits.items():
        export_split(args.output_dir / f"cascade_{name}.txt", values)
    summary = report_and_plot(raw_splits, sampled_splits, zero_counts, args.output_dir / "cascade_growth_distribution.png")
    plot_log_transform(sampled_splits, args.output_dir / "cascade_label_log_transform.png")
    update_readme(args.readme, summary, args.seed, hypothesis_rows, args.min_size)
    print(f"Outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
