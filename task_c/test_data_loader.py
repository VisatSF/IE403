"""Kiểm thử data_loader.py cho global_graph.txt (LF/CRLF) và cascade_*.txt (v2/legacy)."""

import math
from pathlib import Path

import pytest

from data_loader import (
    load_author_id_map,
    load_cascades,
    load_global_graph,
)


def test_load_author_id_map_lf_and_crlf(tmp_path):
    content = "node_id\tauthor_name\r\n0\tAlice\r\n1\tBob\n"
    p = tmp_path / "author_id_map.tsv"
    p.write_bytes(content.encode("utf-8"))
    m = load_author_id_map(p)
    assert m == {0: "Alice", 1: "Bob"}


@pytest.mark.parametrize("sep,eol", [("\t", "\n"), ("\t", "\r\n"), ("\t\t", "\n"), ("\t\t", "\r\n")])
def test_load_global_graph_variants(tmp_path, sep, eol):
    lines = [
        f"0{sep}1:2\t2:1",
        f"1{sep}null",
        f"2{sep}0:3",
    ]
    p = tmp_path / "global_graph.txt"
    p.write_bytes((eol.join(lines) + eol).encode("utf-8"))
    G = load_global_graph(p)
    assert set(G.nodes()) == {0, 1, 2}
    assert G.number_of_edges() == 3
    assert G[0][1]["weight"] == 2
    assert G[2][0]["weight"] == 3
    assert G.out_degree(1) == 0


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_load_cascades_v2_valid_and_isolated_nodes(tmp_path, eol):
    lbl3 = math.log2(3 + 1)
    lines = [
        f"p1\t10\t3\t10 20 30\t10:20:2\t3\t{lbl3:.11f}",
        "p2\t5\t2\t5 9\tnull\t0\t0",
    ]
    p = tmp_path / "cascade_v2.txt"
    p.write_bytes((eol.join(lines) + eol).encode("utf-8"))
    records = load_cascades(p)
    assert len(records) == 2
    assert records[0].format_version == "v2"
    assert records[0].node_ids == (10, 20, 30)
    assert records[0].edges == ((10, 20, 2),)
    assert records[0].delta_s == 3

    g0 = records[0].to_digraph()
    assert set(g0.nodes()) == {10, 20, 30}
    assert g0[10][20]["weight"] == 2

    g1 = records[1].to_digraph()
    assert set(g1.nodes()) == {5, 9}
    assert g1.number_of_edges() == 0


def test_load_cascades_v2_strict_validation_errors(tmp_path):
    # Đầu mút cạnh ngoài node_ids
    bad_edge = tmp_path / "bad_edge.txt"
    bad_edge.write_text("p1\t10\t2\t10 20\t10:99:1\t0\t0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ngoài node_ids"):
        load_cascades(bad_edge)

    # num_nodes không khớp số ID
    bad_num = tmp_path / "bad_num.txt"
    bad_num.write_text("p1\t10\t3\t10 20\tnull\t0\t0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="num_nodes"):
        load_cascades(bad_num)

    # label lệch log2(delta_s + 1)
    bad_lbl = tmp_path / "bad_lbl.txt"
    bad_lbl.write_text("p1\t10\t1\t10\tnull\t3\t1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="label"):
        load_cascades(bad_lbl)


def test_load_cascades_legacy_format(tmp_path):
    content = "c1\t11\t3\t11:22:1 22:33:4\t2.0\r\nc2\t5\t1\tnull\t0\r\n"
    p = tmp_path / "cascade_legacy.txt"
    p.write_bytes(content.encode("utf-8"))
    records = load_cascades(p)
    assert len(records) == 2
    assert records[0].format_version == "legacy"
    assert records[0].num_nodes == 3
    assert records[0].node_ids == (11, 22, 33)
    assert records[0].edges == ((11, 22, 1), (22, 33, 4))
    assert records[1].to_digraph().number_of_nodes() == 1


def test_load_real_sample_1000_if_present():
    sample = Path(__file__).resolve().parent.parent / "docs" / "cascade_sample_1000.txt"
    if not sample.exists():
        pytest.skip("Chưa có docs/cascade_sample_1000.txt")
    records = load_cascades(sample, fmt="v2", strict=True)
    assert len(records) == 1000
    assert all(r.num_nodes == len(r.node_ids) for r in records)
