"""
analyze_name_normalization.py - Phan tich tac dong chuan hoa ten tac gia (Viec 3 - Khoa)
======================================================================================
Doc truc tiep tu outp/author_id_map.tsv (KHONG tao lai hay ghi de file nay).

Cac phep chuan hoa:
  1. Bo dau nhay dau (', ", ‘, ’, “, ”, `) o dau ten (sau khi strip).
  2. Gop nhieu khoang trang lien tiep thanh 1 khoang trang va cat hai dau.
  3. Dua toan bo ve chu thuong (.lower()).

Cach chay:
  python analyze_name_normalization.py
  python analyze_name_normalization.py --out docs/NAME_NORMALIZATION.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP_PATH = os.path.join(BASE_DIR, "outp", "author_id_map.tsv")
DEFAULT_DOC_PATH = os.path.join(BASE_DIR, "docs", "NAME_NORMALIZATION.md")

LEADING_QUOTES = "'\"‘’“”`"


def normalize_author_name(name: str) -> str:
    """Bo dau nhay dau, gop khoang trang va dua ve chu thuong."""
    s = name.strip()
    s = s.lstrip(LEADING_QUOTES).strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def load_author_map(map_path: str) -> list[tuple[int, str]]:
    entries: list[tuple[int, str]] = []
    with open(map_path, "r", encoding="utf-8") as f:
        header = next(f, None)
        if header is None:
            raise ValueError(f"File rong: {map_path}")
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            nid_str, name = line.split("\t", 1)
            entries.append((int(nid_str), name))
    return entries


def analyze(entries: list[tuple[int, str]]) -> dict:
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    leading_quote_changed: list[tuple[int, str, str]] = []
    whitespace_changed: list[tuple[int, str, str]] = []

    for nid, raw_name in entries:
        norm = normalize_author_name(raw_name)
        groups[norm].append((nid, raw_name))

        stripped = raw_name.strip()
        if stripped != stripped.lstrip(LEADING_QUOTES):
            leading_quote_changed.append((nid, raw_name, norm))
        if re.sub(r"\s+", " ", stripped) != stripped:
            whitespace_changed.append((nid, raw_name, norm))

    merged_groups = [
        (norm, items)
        for norm, items in groups.items()
        if len(items) > 1
    ]
    # Sap xep uu tien nhom co nhieu bien the nhat, sau do theo thu tu ten chuan hoa
    merged_groups.sort(key=lambda x: (-len(x[1]), x[0]))

    total_nodes = len(entries)
    norm_nodes = len(groups)
    reduced_nodes = total_nodes - norm_nodes
    total_pairs = sum(len(items) * (len(items) - 1) // 2 for _, items in merged_groups)

    return {
        "total_nodes": total_nodes,
        "norm_nodes": norm_nodes,
        "reduced_nodes": reduced_nodes,
        "reduction_pct": (reduced_nodes / total_nodes * 100.0) if total_nodes else 0.0,
        "merged_groups_count": len(merged_groups),
        "total_pairs": total_pairs,
        "merged_groups": merged_groups,
        "leading_quote_count": len(leading_quote_changed),
        "leading_quote_examples": leading_quote_changed,
        "whitespace_count": len(whitespace_changed),
    }


def format_markdown(stats: dict, map_rel_path: str) -> str:
    lines = [
        "# Phân tích chuẩn hóa tên tác giả",
        "",
        "> **Lưu ý:** Chỉ phân tích đọc từ `" + map_rel_path + "`, **tuyệt đối không** tạo lại hay sửa đổi `outp/author_id_map.tsv` để giữ nguyên toàn bộ `node_id` cho các task còn lại.",
        "",
        "## 1. Quy tắc chuẩn hóa áp dụng",
        "",
        "Mỗi tên tác giả gốc được biến đổi qua 3 bước:",
        "1. Bỏ dấu nháy ở đầu tên (`'`, `\"`, `` ` ``, `‘`, `’`, `“`, `”`).",
        "2. Gộp nhiều khoảng trắng liên tiếp thành một dấu cách và cắt khoảng trắng hai đầu.",
        "3. Đưa toàn bộ về chữ thường (`.lower()`).",
        "",
        "Lệnh chạy lại:",
        "```bash",
        "python analyze_name_normalization.py",
        "```",
        "",
        "## 2. Kết quả thống kê",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---:|",
        f"| Tổng số nút gốc (`author_id_map.tsv`) | **{stats['total_nodes']:,}** |",
        f"| Số nút còn lại sau chuẩn hóa | **{stats['norm_nodes']:,}** |",
        f"| Số nút giảm (số lượt gộp `k - 1`) | **{stats['reduced_nodes']:,}** ({stats['reduction_pct']:.2f}%) |",
        f"| Số nhóm tên trùng sau chuẩn hóa (`k >= 2`) | **{stats['merged_groups_count']:,}** |",
        f"| Tổng số cặp tên gộp lại (`sum C(k, 2)`) | **{stats['total_pairs']:,}** |",
        f"| Số tên có dấu nháy đầu bị loại bỏ | **{stats['leading_quote_count']:,}** |",
        f"| Số tên có khoảng trắng thừa/liên tiếp | **{stats['whitespace_count']:,}** |",
        "",
        "## 3. 20 ví dụ cặp/nhóm tên được gộp lại",
        "",
        "| STT | Tên chuẩn hóa | Số biến thể | Các tên gốc (`node_id`: `author_name`) |",
        "|---:|---|---:|---|",
    ]

    for idx, (norm, items) in enumerate(stats["merged_groups"][:20], 1):
        variants = "; ".join(f"`{nid}`: `{raw}`" for nid, raw in items)
        lines.append(f"| {idx} | `{norm}` | {len(items)} | {variants} |")

    if stats["leading_quote_examples"]:
        lines.extend([
            "",
            "## 4. Ghi chú về tên có dấu nháy đầu",
            "",
            f"Trong dữ liệu gốc có **{stats['leading_quote_count']}** tên bắt đầu bằng dấu nháy. Ví dụ:",
        ])
        for nid, raw, norm in stats["leading_quote_examples"][:10]:
            lines.append(f"- `{nid}`: `{raw}` -> `{norm}`")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze author name normalization on author_id_map.tsv")
    parser.add_argument("--map", default=DEFAULT_MAP_PATH, help="Path to outp/author_id_map.tsv")
    parser.add_argument("--out", default=DEFAULT_DOC_PATH, help="Output markdown path")
    parser.add_argument("--no-write", action="store_true", help="Print summary without writing markdown file")
    args = parser.parse_args()

    entries = load_author_map(args.map)
    stats = analyze(entries)

    print(f"Total raw nodes     : {stats['total_nodes']:,}")
    print(f"Normalized nodes    : {stats['norm_nodes']:,}")
    print(f"Nodes reduced       : {stats['reduced_nodes']:,} ({stats['reduction_pct']:.2f}%)")
    print(f"Merged groups (k>=2): {stats['merged_groups_count']:,}")
    print(f"Merged pairs C(k,2) : {stats['total_pairs']:,}")
    print(f"Leading-quote names : {stats['leading_quote_count']:,}")
    print(f"Extra-space names   : {stats['whitespace_count']:,}")

    if not args.no_write:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        rel_map = os.path.relpath(args.map, BASE_DIR).replace("\\", "/")
        md = format_markdown(stats, rel_map)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
        print(f"Saved report -> {args.out}")


if __name__ == "__main__":
    main()
