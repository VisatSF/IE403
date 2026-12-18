"""
run_graph_experiments.py - Chay lai 2 thu nghiem dung do thi (Viec 4 - Khoa)
===========================================================================
Tai su dung `parse_all_papers` tu `build_global_graph.py` de kiem tra tinh
lap lai cua 2 phuong an da ghi trong `graph_match_note.md`:
  1. Chi lay tac gia dau (a0 -> b0)
  2. Dem o muc bai bao (rid -> pid)

Luu y: Khong ghi de cac file trong outp/.

Cach chay:
  python run_graph_experiments.py
  python run_graph_experiments.py --input dblp.v8/dblp.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import networkx as nx

from build_global_graph import (
    INPUT_FILE as DEFAULT_INPUT_FILE,
    TARGET_EDGES,
    TARGET_NODES,
    YEAR_MAX,
    YEAR_MIN,
    parse_all_papers,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RECORDED = {
    "first_author": {"nodes": 71_991, "edges": 348_646},
    "paper_level_with_authors": {"nodes": 163_522, "edges": 493_422},
    "paper_level_all": {"nodes": 309_761, "edges": 717_353},
}


def build_first_author_graph(paper_meta: dict, paper_refs: dict) -> nx.DiGraph:
    """Thu nghiem 1: chi lay tac gia dau cua bai duoc trich dan -> bai trich dan (a0 -> b0)."""
    G = nx.DiGraph()
    for pid, r_list in paper_refs.items():
        yr_p, b_authors = paper_meta.get(pid, (0, []))
        if not b_authors:
            continue
        b0 = b_authors[0]
        for rid in r_list:
            r_info = paper_meta.get(rid)
            if r_info is None:
                continue
            yr_r, a_authors = r_info
            if not (YEAR_MIN <= yr_r <= YEAR_MAX) or not a_authors:
                continue
            a0 = a_authors[0]
            if a0 != b0:
                if G.has_edge(a0, b0):
                    G[a0][b0]["weight"] += 1
                else:
                    G.add_edge(a0, b0, weight=1)
    return G


def build_paper_level_graph(paper_meta: dict, paper_refs: dict, require_authors: bool = True) -> nx.DiGraph:
    """Thu nghiem 2: dem o muc bai bao (rid -> pid), moi nut la mot bai bao."""
    G = nx.DiGraph()
    for pid, r_list in paper_refs.items():
        yr_p, b_authors = paper_meta.get(pid, (0, []))
        if require_authors and not b_authors:
            continue
        for rid in r_list:
            r_info = paper_meta.get(rid)
            if r_info is None:
                continue
            yr_r, a_authors = r_info
            if not (YEAR_MIN <= yr_r <= YEAR_MAX):
                continue
            if require_authors and not a_authors:
                continue
            if rid != pid:
                if G.has_edge(rid, pid):
                    G[rid][pid]["weight"] += 1
                else:
                    G.add_edge(rid, pid, weight=1)
    return G


def report_experiment(name: str, G: nx.DiGraph, recorded: dict) -> None:
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    total_w = sum(d.get("weight", 1) for _, _, d in G.edges(data=True))
    node_diff = (n_nodes / TARGET_NODES - 1.0) * 100.0
    edge_diff = (n_edges / TARGET_EDGES - 1.0) * 100.0
    matches = (n_nodes == recorded["nodes"] and n_edges == recorded["edges"])
    status = "KHOP HOAN TOAN" if matches else f"KHAC (da ghi: {recorded['nodes']:,} / {recorded['edges']:,})"
    print(f"\n[{name}]")
    print(f"  Nodes: {n_nodes:,} (vs paper {TARGET_NODES:,}: {node_diff:+.2f}%)")
    print(f"  Edges: {n_edges:,} (vs paper {TARGET_EDGES:,}: {edge_diff:+.2f}%) | total weight: {total_w:,}")
    print(f"  So voi graph_match_note.md: {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-run the two graph construction experiments")
    parser.add_argument("--input", default=DEFAULT_INPUT_FILE, help="Path to dblp.txt")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Khong tim thay file du lieu tho: {args.input}")

    t_total = time.time()
    paper_meta, paper_refs = parse_all_papers(args.input)

    t1 = time.time()
    g1 = build_first_author_graph(paper_meta, paper_refs)
    print(f"Experiment 1 (first-author) built in {time.time() - t1:.1f}s")
    report_experiment("Thu nghiem 1: Chi tac gia dau (a0 -> b0)", g1, RECORDED["first_author"])

    t2 = time.time()
    g2_req = build_paper_level_graph(paper_meta, paper_refs, require_authors=True)
    print(f"Experiment 2 (paper-level, require_authors=True) built in {time.time() - t2:.1f}s")
    report_experiment(
        "Thu nghiem 2: Muc bai bao (rid -> pid, co tac gia)",
        g2_req,
        RECORDED["paper_level_with_authors"],
    )

    t3 = time.time()
    g2_all = build_paper_level_graph(paper_meta, paper_refs, require_authors=False)
    print(f"Experiment 2b (paper-level, require_authors=False) built in {time.time() - t3:.1f}s")
    report_experiment(
        "Thu nghiem 2b: Muc bai bao (rid -> pid, khong loc tac gia)",
        g2_all,
        RECORDED["paper_level_all"],
    )

    print(f"\nDone in {time.time() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
