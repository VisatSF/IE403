"""
data_loader.py – Bộ đọc dữ liệu đồ thị toàn cục và cascade cho Task C (DeepCas).

Hỗ trợ:
- `outp/author_id_map.tsv`
- `outp/global_graph.txt` (chấp nhận cả xuống dòng LF và CRLF, ngăn cách 1 tab
  như của nhóm hoặc 2 tab như code gốc tác giả)
- `cascade_*.txt` theo định dạng chuẩn 7 trường trong `docs/CASCADE_FORMAT.md`
  (`v2`), và tương thích định dạng cũ 5 trường (`legacy`) để chạy đối chứng.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import networkx as nx

try:
    from task_c.deepcas_walk import configure_utf8_stdio
except ImportError:
    from deepcas_walk import configure_utf8_stdio

__all__ = [
    "CascadeRecord",
    "load_author_id_map",
    "load_global_graph",
    "iter_cascades",
    "load_cascades",
]


def _parse_weight(text: str) -> int | float:
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Trọng số không hữu hạn: {text!r}")
    return int(val) if val.is_integer() else val


def _parse_edges(field: str) -> tuple[tuple[int, int, int | float], ...]:
    if not field or field == "null":
        return ()
    edges: list[tuple[int, int, int | float]] = []
    for token in field.split():
        parts = token.split(":")
        if len(parts) != 3:
            raise ValueError(f"Cạnh không đúng dạng nguồn:đích:trọng_số -> {token!r}")
        u = int(parts[0])
        v = int(parts[1])
        w = _parse_weight(parts[2])
        edges.append((u, v, w))
    return tuple(edges)


@dataclass(slots=True)
class CascadeRecord:
    """Một bản ghi cascade đọc từ `cascade_*.txt`."""

    cascade_id: str
    start_node_id: int
    num_nodes: int
    node_ids: tuple[int, ...]
    edges: tuple[tuple[int, int, int | float], ...]
    delta_s: Optional[int]
    label: float
    format_version: str

    def to_digraph(self) -> nx.DiGraph:
        """Dựng `nx.DiGraph` bảo toàn đầy đủ nút (kể cả nút cô lập) và trọng số cạnh."""
        g = nx.DiGraph()
        g.add_nodes_from(self.node_ids)
        if not self.node_ids and self.num_nodes > 0:
            g.add_node(self.start_node_id)
        for u, v, w in self.edges:
            g.add_edge(u, v, weight=w)
        return g


def load_author_id_map(path: str | Path) -> dict[int, str]:
    """Đọc `author_id_map.tsv` (LF/CRLF) -> dict `{node_id: author_name}`."""
    mapping: dict[int, str] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                raise ValueError(f"Dòng {line_no} trong {path} không đúng 2 cột tab")
            if line_no == 1 and parts[0] == "node_id":
                continue
            mapping[int(parts[0])] = parts[1]
    return mapping


def load_global_graph(path: str | Path) -> nx.DiGraph:
    """Đọc `global_graph.txt` (LF/CRLF, 1 hoặc 2 tab) -> `nx.DiGraph` có trọng số."""
    G = nx.DiGraph()
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = [p for p in line.split("\t") if p != ""]
            if len(parts) < 2:
                raise ValueError(f"Dòng {line_no} trong {path} thiếu trường hàng xóm: {line!r}")
            u = int(parts[0])
            G.add_node(u)
            if len(parts) == 2 and parts[1] == "null":
                continue
            for token in parts[1:]:
                if token == "null":
                    continue
                edge_parts = token.split(":")
                if len(edge_parts) != 2:
                    raise ValueError(f"Dòng {line_no} trong {path} sai cạnh {token!r}")
                v = int(edge_parts[0])
                w = _parse_weight(edge_parts[1])
                G.add_edge(u, v, weight=w)
    return G


def _parse_v2_line(fields: list[str], line_no: int, path: Path, strict: bool) -> CascadeRecord:
    cascade_id = fields[0].strip()
    if not cascade_id:
        raise ValueError(f"{path}:{line_no}: cascade_id rỗng")
    start_node_id = int(fields[1])
    num_nodes = int(fields[2])
    if num_nodes < 0:
        raise ValueError(f"{path}:{line_no}: num_nodes âm ({num_nodes})")

    node_ids = tuple(int(tok) for tok in fields[3].split()) if fields[3] else ()
    edges = _parse_edges(fields[4])
    delta_s = int(fields[5])
    label = float(fields[6])

    if strict:
        if num_nodes != len(node_ids):
            raise ValueError(
                f"{path}:{line_no}: num_nodes={num_nodes} không khớp số ID={len(node_ids)}"
            )
        node_set = set(node_ids)
        if num_nodes > 0 and start_node_id not in node_set:
            raise ValueError(
                f"{path}:{line_no}: start_node_id={start_node_id} không nằm trong node_ids"
            )
        for u, v, _ in edges:
            if u not in node_set or v not in node_set:
                raise ValueError(
                    f"{path}:{line_no}: cạnh ({u}, {v}) có đầu mút ngoài node_ids"
                )
        if delta_s < 0:
            raise ValueError(f"{path}:{line_no}: delta_s âm ({delta_s})")
        if not math.isfinite(label):
            raise ValueError(f"{path}:{line_no}: label không hữu hạn ({label})")
        expected_label = math.log2(delta_s + 1)
        if not math.isclose(label, expected_label, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(
                f"{path}:{line_no}: label={label} không khớp log2({delta_s}+1)={expected_label}"
            )

    return CascadeRecord(
        cascade_id=cascade_id,
        start_node_id=start_node_id,
        num_nodes=num_nodes,
        node_ids=node_ids,
        edges=edges,
        delta_s=delta_s,
        label=label,
        format_version="v2",
    )


def _parse_legacy_line(fields: list[str], line_no: int, path: Path, strict: bool) -> CascadeRecord:
    cascade_id = fields[0].strip()
    if not cascade_id:
        raise ValueError(f"{path}:{line_no}: cascade_id rỗng")
    start_node_id = int(fields[1])
    num_nodes = int(fields[2])
    edges = _parse_edges(fields[3])
    label = float(fields[4])
    if strict and (num_nodes < 0 or not math.isfinite(label)):
        raise ValueError(f"{path}:{line_no}: dữ liệu legacy không hợp lệ")

    nodes = {start_node_id}
    for u, v, _ in edges:
        nodes.add(u)
        nodes.add(v)
    delta_s = int(round((2.0 ** label) - 1.0)) if label >= 0.0 else None

    return CascadeRecord(
        cascade_id=cascade_id,
        start_node_id=start_node_id,
        num_nodes=num_nodes,
        node_ids=tuple(sorted(nodes)),
        edges=edges,
        delta_s=delta_s,
        label=label,
        format_version="legacy",
    )


def iter_cascades(
    path: str | Path,
    fmt: str = "auto",
    strict: bool = True,
) -> Iterator[CascadeRecord]:
    """Duyệt từng dòng trong `cascade_*.txt` (LF/CRLF), hỗ trợ `v2` (7 cột) và `legacy` (5 cột)."""
    if fmt not in ("auto", "v2", "legacy"):
        raise ValueError(f"fmt phải là 'auto', 'v2' hoặc 'legacy', nhận {fmt!r}")
    file_path = Path(path)
    detected: Optional[str] = None if fmt == "auto" else fmt
    with file_path.open("r", encoding="utf-8", newline="") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            fields = line.split("\t")
            if detected is None:
                if len(fields) == 7:
                    detected = "v2"
                elif len(fields) == 5:
                    detected = "legacy"
                else:
                    raise ValueError(
                        f"{file_path}:{line_no}: không nhận diện được định dạng ({len(fields)} trường)"
                    )
            if detected == "v2":
                if len(fields) != 7:
                    raise ValueError(
                        f"{file_path}:{line_no}: định dạng v2 yêu cầu 7 trường, nhận {len(fields)}"
                    )
                yield _parse_v2_line(fields, line_no, file_path, strict)
            else:
                if len(fields) != 5:
                    raise ValueError(
                        f"{file_path}:{line_no}: định dạng legacy yêu cầu 5 trường, nhận {len(fields)}"
                    )
                yield _parse_legacy_line(fields, line_no, file_path, strict)


def load_cascades(
    path: str | Path,
    fmt: str = "auto",
    strict: bool = True,
    max_items: Optional[int] = None,
) -> list[CascadeRecord]:
    """Đọc toàn bộ (hoặc tối đa `max_items`) bản ghi cascade vào list."""
    out: list[CascadeRecord] = []
    for rec in iter_cascades(path, fmt=fmt, strict=strict):
        out.append(rec)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Kiểm tra đọc global_graph.txt và cascade_*.txt")
    parser.add_argument("--global-graph", default="outp/global_graph.txt")
    parser.add_argument("--cascades", nargs="+", default=["docs/cascade_sample_1000.txt"])
    parser.add_argument("--fmt", choices=("auto", "v2", "legacy"), default="auto")
    args = parser.parse_args()

    G = load_global_graph(args.global_graph)
    print(f"Đồ thị G: {G.number_of_nodes():,} nút, {G.number_of_edges():,} cạnh")
    for p in args.cascades:
        records = load_cascades(p, fmt=args.fmt)
        n = len(records)
        avg_nodes = sum(r.num_nodes for r in records) / n if n else 0.0
        avg_edges = sum(len(r.edges) for r in records) / n if n else 0.0
        fmt_used = records[0].format_version if records else "empty"
        print(f"Cascade {p} [{fmt_used}]: {n:,} dòng, nút TB={avg_nodes:.2f}, cạnh TB={avg_edges:.2f}")


if __name__ == "__main__":
    main()
