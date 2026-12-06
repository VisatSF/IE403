#!/usr/bin/env python3
"""Build DeepCas-style AMiner paper cascades and regression targets.

The script uses paper publication years as the available temporal signal. For a
paper published in year y, V^t contains its authors plus authors of papers
citing it in years y+1..y+t; V^(t+dt) extends this through y+t+dt. Cascade
edges are author citation links observed in the relevant paper-year window.
This convention is documented because the
AMiner dump contains years, not exact publication/citation timestamps.
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import random
import statistics
import sys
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
    nodes: set[str]
    edges: dict[tuple[str, str], int]
    delta_s: int
    label: float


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


def construct_cascades(
    papers: dict[str, Paper],
    graph: nx.DiGraph,
    id_map: dict[str, int],
    t_years: int,
    delta_years: int,
) -> tuple[list[Cascade], dict[str, int]]:
    """Build cascades by citation year, author citation edges, and labels.

    A citing paper is counted once per cascade even if it has multiple authors
    or duplicate reference records. Authors must exist in the supplied global
    node map so exported IDs remain compatible. Cascade edges come from the
    paper citation records in the observation window rather than being limited
    to edges already present in the historical global graph.
    """
    ref_to_citers: dict[str, list[Paper]] = defaultdict(list)
    for citing in papers.values():
        if citing.year is None:
            continue
        for ref in set(citing.references):
            ref_to_citers[ref].append(citing)

    eligible = [
        p for p in papers.values()
        if p.year is not None and 2003 <= p.year <= 2009
        and any(author in id_map and author in graph for author in p.authors)
    ]
    cascades: list[Cascade] = []
    dropped: dict[str, int] = defaultdict(int)

    for i, root in enumerate(eligible, start=1):
        root_authors = {a for a in root.authors if a in id_map and a in graph}
        if not root_authors:
            dropped["root_without_global_author"] += 1
            continue

        first_nodes = set(root_authors)
        horizon_nodes = set(root_authors)
        for citing in ref_to_citers.get(root.paper_id, ()):
            if citing.year is None or citing.year <= root.year:
                continue
            if root.year < citing.year <= root.year + t_years:
                first_nodes.update(a for a in citing.authors if a in id_map and a in graph)
            if root.year < citing.year <= root.year + t_years + delta_years:
                horizon_nodes.update(a for a in citing.authors if a in id_map and a in graph)

        # Link original-paper authors to each citing-paper author in the
        # observed window, aggregating repeated paper-level citations.
        edge_counts: dict[tuple[str, str], int] = defaultdict(int)
        for citing in ref_to_citers.get(root.paper_id, ()):
            if citing.year is None or not (root.year < citing.year <= root.year + t_years):
                continue
            citing_authors = {a for a in citing.authors if a in id_map and a in graph}
            for source in first_nodes:
                for target in citing_authors:
                    if source != target:
                        edge_counts[(source, target)] += 1
        edge_map = dict(edge_counts)
        delta_s = max(0, len(horizon_nodes) - len(first_nodes))
        cascades.append(Cascade(
            paper_id=root.paper_id,
            year=root.year,
            nodes=first_nodes,
            edges=edge_map,
            delta_s=delta_s,
            label=math.log2(delta_s + 1),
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


def export_split(path: Path, cascades: list[Cascade], ids: dict[str, int]) -> None:
    """Write one cascade per line: ID, start ID, node count, edges, label."""
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for cascade in cascades:
            ordered_nodes = sorted(cascade.nodes, key=ids.__getitem__)
            if not ordered_nodes:
                continue
            start_id = ids[ordered_nodes[0]]
            edge_tokens = [
                f"{ids[u]}:{ids[v]}:{weight}"
                for (u, v), weight in sorted(
                    cascade.edges.items(), key=lambda item: (ids[item[0][0]], ids[item[0][1]])
                )
            ]
            edge_field = " ".join(edge_tokens) if edge_tokens else "null"
            cascade_id = cascade.paper_id
            out.write(f"{cascade_id}\t{start_id}\t{len(ordered_nodes)}\t{edge_field}\t{cascade.label:.12g}\n")


def report_and_plot(
    all_cascades: list[Cascade],
    sampled: list[Cascade],
    splits: dict[str, list[Cascade]],
    zero_before: int,
    output_png: Path,
) -> dict[str, float | int]:
    """Print dataset comparison, save Δs/y histograms, return summary values."""
    total_before = len(all_cascades)
    total_after = len(sampled)
    zero_after = sum(c.delta_s == 0 for c in sampled)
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
    for name, values in splits.items():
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
    for name, values in splits.items():
        ds = [c.delta_s for c in values]
        ys = [c.label for c in values]
        axes[0].hist(ds, bins=40, alpha=0.55, label=f"{name} (n={len(values):,})", color=colors[name])
        axes[1].hist(ys, bins=40, alpha=0.55, label=f"{name} (n={len(values):,})", color=colors[name])
    axes[0].set(title="Cascade growth before log transform", xlabel="Δs", ylabel="Cascade count")
    axes[1].set(title="Regression target after log transform", xlabel="y = log₂(Δs + 1)", ylabel="Cascade count")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)
    return summary


def update_readme(path: Path, summary: dict[str, float | int], seed: int, fallback: bool) -> None:
    """Replace the managed Task B README section with exactly five statistics."""
    start = "<!-- TASK_B_STATS_START -->"
    end = "<!-- TASK_B_STATS_END -->"
    rows = [
        f"1. Mẫu sau lọc: train **{summary['train_count']:,}** (DeepCas 3,044), val **{summary['val_count']:,}** (509), test **{summary['test_count']:,}** (517).",
        f"2. Số nút trung bình/cascade: train **{summary['train_avg_nodes']:.2f}**, val **{summary['val_avg_nodes']:.2f}**, test **{summary['test_avg_nodes']:.2f}**.",
        f"3. Số cạnh trung bình/cascade: train **{summary['train_avg_edges']:.2f}**, val **{summary['val_avg_edges']:.2f}**, test **{summary['test_avg_edges']:.2f}**.",
        f"4. Cascade Δs = 0 trước downsampling: **{summary['zero_before_pct']:.2f}%**.",
        f"5. Cascade Δs = 0 sau downsampling: **{summary['zero_after_pct']:.2f}%**.",
    ]
    section = (
        f"{start}\n## Task B: Cascade dataset (2003-2009)\n\n"
        "Run: `python build_cascades.py` (optional `--seed N`, `--fallback-id`). "
        "Inputs: `dblp.v8/dblp.txt`, `outp/global_graph_1992_2002.pkl`, and `outp/author_id_map.tsv`. "
        f"Seed: `{seed}`; fallback ID: `{fallback}`. Publication year is the discrete time signal. "
        "V^t contains root-paper authors and authors of papers citing it through year+t; V^(t+dt) extends by dt more years. "
        "Citation edges in the window come from paper references; nodes must exist in G's author map. "
        "The dump has years but no exact dates, so this is a yearly approximation. DeepCas Table 1 t=1 averages: "
        "nodes 16.4/10.6/8.8 and edges 56.8/29.5/22.6 (train/val/test). The current G has more edges than the paper's G.\n\n"
        + "\n".join(rows) + f"\n\n{end}"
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
    parser.add_argument("--graph", type=Path, default=base / "outp" / "global_graph_1992_2002.pkl")
    parser.add_argument("--id-map", type=Path, default=base / "outp" / "author_id_map.tsv")
    parser.add_argument("--output-dir", type=Path, default=base / "outp" / "cascades")
    parser.add_argument("--readme", type=Path, default=base / "README.md")
    parser.add_argument("--t-years", type=int, default=1)
    parser.add_argument("--delta-years", type=int, default=1)
    parser.add_argument("--seed", type=int, default=403)
    parser.add_argument("--fallback-id", action="store_true", help="Use current NetworkX nodes as IDs if author map is missing.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run parse, graph construction, downsampling, exports, report, and README update."""
    args = parse_args(argv)
    for required in (args.input, args.graph):
        if not required.is_file():
            raise FileNotFoundError(f"Required input not found: {required}")
    print(f"Loading graph: {args.graph}")
    with args.graph.open("rb") as source:
        graph = pickle.load(source)
    if not isinstance(graph, nx.DiGraph):
        raise TypeError("Global graph pickle must contain a NetworkX DiGraph")

    if args.id_map.is_file() and not args.fallback_id:
        id_map = load_author_ids(args.id_map)
        missing = set(graph.nodes) - set(id_map)
        if missing:
            raise ValueError(f"Author map is missing {len(missing):,} graph nodes; rebuild author_id_map.tsv")
    elif args.fallback_id:
        # Make fallback deterministic and explicitly noncanonical.
        id_map = {name: i for i, name in enumerate(sorted(map(str, graph.nodes)))}
        print("WARNING: fallback IDs are temporary; output is not aligned to the canonical author map.", file=sys.stderr)
    else:
        raise FileNotFoundError(f"Author map not found: {args.id_map}; pass --fallback-id only for a temporary run")

    print(f"Parsing AMiner data: {args.input}")
    papers = parse_aminer(args.input)
    print(f"Parsed {len(papers):,} papers")
    all_cascades, dropped = construct_cascades(papers, graph, id_map, args.t_years, args.delta_years)
    print(f"Built {len(all_cascades):,} cascades; dropped: {dict(dropped)}")
    sampled, zero_before = downsample_zero_growth(all_cascades, args.seed)
    splits = split_by_year(sampled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        export_split(args.output_dir / f"cascade_{name}.txt", splits[name], id_map)
    summary = report_and_plot(all_cascades, sampled, splits, zero_before, args.output_dir / "cascade_growth_distribution.png")
    update_readme(args.readme, summary, args.seed, args.fallback_id)
    print(f"Outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
