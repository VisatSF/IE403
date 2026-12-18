#!/usr/bin/env python3
"""Build DeepCas-style AMiner paper cascades and regression targets.

The script uses paper publication years as the available temporal signal. For a
paper published in year y, V^t contains its authors plus authors of papers
citing it in years y+1..y+t; V^(t+dt) extends this through y+t+dt. Cascade
edges are the induced subgraph of the static historical G. This convention is
documented because the AMiner dump contains years, not exact publication or
citation timestamps.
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
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


@dataclass
class Paper:
    """Minimal AMiner record needed for cascade construction."""

    paper_id: str
    year: int | None
    authors: tuple[str, ...]
    references: tuple[str, ...]


@dataclass
class Cascade:
    """One paper cascade, its observed graph, and future-growth target."""

    paper_id: str
    year: int
    start_author: str
    nodes: set[str]
    edges: dict[tuple[str, str], int]
    delta_s: int
    label: float
    has_citation_in_t: bool


def parse_aminer(path: Path) -> dict[str, Paper]:
    """Stream-parse AMiner's #index/#t/#@/#% records into a paper map."""
    papers: dict[str, Paper] = {}
    fields: dict[str, object] = {}

    def flush() -> None:
        pid = fields.get("id")
        if pid:
            papers[str(pid)] = Paper(
                paper_id=str(pid),
                year=fields.get("year") if isinstance(fields.get("year"), int) else None,
                authors=tuple(fields.get("authors", ())),
                references=tuple(fields.get("references", ())),
            )

    with path.open("r", encoding="utf-8", errors="replace") as source:
        for raw in source:
            line = raw.rstrip("\r\n")
            if not line:
                flush()
                fields = {}
            elif line.startswith("#index"):
                fields["id"] = line[6:].strip()
            elif line.startswith("#t"):
                try:
                    fields["year"] = int(line[2:].strip())
                except ValueError:
                    fields.pop("year", None)
            elif line.startswith("#@"):
                fields["authors"] = tuple(a.strip() for a in line[2:].split(",") if a.strip())
            elif line.startswith("#%"):  # reference paper id
                fields.setdefault("references", []).append(line[2:].strip())
    flush()
    return papers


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


def load_global_graph(path: Path, id_map: dict[str, int]) -> nx.DiGraph:
    """Read the DeepCas adjacency text and map integer IDs back to authors."""
    id_to_author = {node_id: author for author, node_id in id_map.items()}
    graph = nx.DiGraph()
    with path.open("r", encoding="utf-8") as source:
        for line_no, raw in enumerate(source, start=1):
            columns = raw.rstrip("\r\n").split("\t")
            if not columns or not columns[0]:
                continue
            try:
                source_id = int(columns[0])
            except ValueError as exc:
                raise ValueError(f"Invalid source node ID on graph line {line_no}") from exc
            if source_id not in id_to_author:
                raise ValueError(f"Node ID {source_id} on graph line {line_no} is missing from author map")
            source_author = id_to_author[source_id]
            graph.add_node(source_author)
            for token in columns[1:]:
                if token == "null" or not token:
                    continue
                try:
                    target_text, weight_text = token.split(":", 1)
                    target_id, weight = int(target_text), int(weight_text)
                except ValueError as exc:
                    raise ValueError(f"Invalid edge token {token!r} on graph line {line_no}") from exc
                if target_id not in id_to_author:
                    raise ValueError(f"Target node ID {target_id} on graph line {line_no} is missing from author map")
                graph.add_edge(source_author, id_to_author[target_id], weight=weight)
    return graph


def construct_cascades(
    papers: dict[str, Paper],
    graph: nx.DiGraph,
    id_map: dict[str, int],
    t_years: int,
    delta_years: int,
) -> tuple[list[Cascade], dict[str, int]]:
    """Build temporal cascade nodes and induced historical-G edges.

    A citing paper is counted once per cascade even if it has multiple authors
    or duplicate reference records. The root paper's first author must exist
    in G and is retained as the start node. Every cascade edge is copied from
    G iff both endpoints belong to the observed node set.
    """
    ref_to_citers: dict[str, list[Paper]] = defaultdict(list)
    for citing in papers.values():
        if citing.year is None:
            continue
        for ref in set(citing.references):
            ref_to_citers[ref].append(citing)

    eligible = [p for p in papers.values() if p.year is not None and 2003 <= p.year <= 2009]
    cascades: list[Cascade] = []
    dropped: dict[str, int] = defaultdict(int)

    for i, root in enumerate(eligible, start=1):
        root_authors = {a for a in root.authors if a in id_map and a in graph}
        if not root.authors or root.authors[0] not in root_authors:
            dropped["first_author_not_in_global_graph"] += 1
            continue

        first_nodes = set(root_authors)
        horizon_nodes = set(root_authors)
        cited_in_t = False
        for citing in ref_to_citers.get(root.paper_id, ()):
            if citing.year is None or citing.year <= root.year:
                continue
            if root.year < citing.year <= root.year + t_years:
                cited_in_t = True
                first_nodes.update(a for a in citing.authors if a in id_map and a in graph)
            if root.year < citing.year <= root.year + t_years + delta_years:
                horizon_nodes.update(a for a in citing.authors if a in id_map and a in graph)

        # DeepCas 3.1 defines E_c^t as the edges of G induced by V_c^t.
        edge_map = {
            (u, v): int(data.get("weight", 1))
            for u, v, data in graph.subgraph(first_nodes).edges(data=True)
            if u != v
        }
        delta_s = max(0, len(horizon_nodes) - len(first_nodes))
        cascades.append(Cascade(
            paper_id=root.paper_id,
            year=root.year,
            start_author=root.authors[0],
            nodes=first_nodes,
            edges=edge_map,
            delta_s=delta_s,
            label=math.log2(delta_s + 1),
            has_citation_in_t=cited_in_t,
        ))
        if i % 100_000 == 0:
            print(f"Processed {i:,}/{len(eligible):,} root papers; kept {len(cascades):,}")
    return cascades, dropped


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


def hypothesis_sets(cascades: list[Cascade]) -> dict[str, list[Cascade]]:
    """Return reproducible filter variants for investigating Table 1 gaps."""
    return {
        "Mốc: bài gốc có tác giả đầu trong G": cascades,
        "Có ít nhất một bài trích dẫn trong cửa sổ t": [c for c in cascades if c.has_citation_in_t],
        "Kích thước cascade tối thiểu 2 nút": [c for c in cascades if len(c.nodes) >= 2],
        "Kích thước cascade tối thiểu 5 nút": [c for c in cascades if len(c.nodes) >= 5],
        "Có ít nhất một cạnh cảm sinh từ G": [c for c in cascades if c.edges],
    }


def evaluate_hypotheses(cascades: list[Cascade], seed: int) -> tuple[list[dict[str, object]], dict[str, list[Cascade]]]:
    """Measure post-downsampling counts and mean graph sizes for each filter."""
    rows: list[dict[str, object]] = []
    selected_main: dict[str, list[Cascade]] = {}
    for hypothesis, candidates in hypothesis_sets(cascades).items():
        raw_splits = split_by_year(candidates)
        sampled, _ = downsample_splits(raw_splits, seed)
        if hypothesis.startswith("Mốc:"):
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


def export_split(path: Path, cascades: list[Cascade], ids: dict[str, int]) -> None:
    """Write the seven-field tab-separated cascade format."""
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for cascade in cascades:
            ordered_nodes = sorted(ids[node] for node in cascade.nodes)
            if not ordered_nodes:
                continue
            start_id = ids[cascade.start_author]
            edge_tokens = [
                f"{ids[u]}:{ids[v]}:{weight}"
                for (u, v), weight in sorted(
                    cascade.edges.items(), key=lambda item: (ids[item[0][0]], ids[item[0][1]])
                )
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


def update_readme(
    path: Path,
    summary: dict[str, float | int],
    seed: int,
    hypothesis_rows: list[dict[str, object]],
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
        "Dữ liệu chỉ có năm xuất bản nên cửa sổ thời gian là xấp xỉ theo năm. Cấu hình chính: mọi bài gốc trong 2003–2009 "
        "có tác giả đầu tiên thuộc G; không áp thêm ngưỡng kích thước hoặc điều kiện cạnh. Các bộ lọc khác trong bảng là giả thuyết khảo sát, "
        "không được nêu như điều kiện trong bài báo. G hiện tại có 2.266.378 cạnh, khác mốc 842.542 cạnh trong bài báo nên số cạnh cascade có thể lệch đáng kể.\n\n"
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run parse, graph construction, downsampling, exports, report, and README update."""
    args = parse_args(argv)
    for required in (args.input, args.graph, args.id_map):
        if not required.is_file():
            raise FileNotFoundError(f"Required input not found: {required}")
    id_map = load_author_ids(args.id_map)
    print(f"Loading global graph: {args.graph}")
    graph = load_global_graph(args.graph, id_map)

    print(f"Parsing AMiner data: {args.input}")
    papers = parse_aminer(args.input)
    print(f"Parsed {len(papers):,} papers")
    cascades, dropped = construct_cascades(papers, graph, id_map, args.t_years, args.delta_years)
    print(f"Built {len(cascades):,} primary cascades; dropped: {dict(dropped)}")
    hypothesis_rows, sampled_splits = evaluate_hypotheses(cascades, args.seed)
    raw_splits = split_by_year(cascades)
    _, zero_counts = downsample_splits(raw_splits, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in sampled_splits.items():
        export_split(args.output_dir / f"cascade_{name}.txt", values, id_map)
    summary = report_and_plot(raw_splits, sampled_splits, zero_counts, args.output_dir / "cascade_growth_distribution.png")
    update_readme(args.readme, summary, args.seed, hypothesis_rows)
    print(f"Outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
