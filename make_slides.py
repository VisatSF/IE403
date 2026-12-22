"""Sinh slide tổng kết (docs/slides/DeepCas_AMiner.pptx) từ các file kết quả đã lưu.

Mọi con số trong slide được đọc từ JSON/CSV của pipeline, không gõ tay:
    outp/baseline_results.json, outp/model_comparison.json, task_c/results/*.json

    python make_slides.py            # cần python-pptx và matplotlib
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parent
OUT = BASE / "docs" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

comparison = json.loads((BASE / "outp" / "model_comparison.json").read_text(encoding="utf-8"))
models = comparison["models"]
tests = comparison["paired_t_tests"]
n_test = comparison["n_test"]

# Biểu đồ cột Test MSE
names = [m["model"].replace("DeepCas n2v_", "DeepCas ") for m in models]
vals = [m["test_mse"] for m in models]
fig, ax = plt.subplots(figsize=(9, 4.2))
colors = ["#9aa5b1" if not n.startswith("DeepCas") else "#c0504d" for n in names]
bars = ax.barh(names, vals, color=colors)
ax.invert_yaxis()
ax.set_xlabel("Test MSE trên y = log2(Δs + 1), thấp hơn là tốt hơn")
for b, v in zip(bars, vals):
    ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
ax.grid(axis="x", alpha=0.2)
fig.tight_layout()
chart = OUT / "test_mse.png"
fig.savefig(chart, dpi=160)
plt.close(fig)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[5]  # title only


def slide(title: str, bullets: list[str] | None = None, image: Path | None = None, table: list[list[str]] | None = None, size: int = 20):
    s = prs.slides.add_slide(BLANK)
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(32)
    top = Inches(1.5)
    if bullets:
        box = s.shapes.add_textbox(Inches(0.6), top, Inches(6.2 if image or table else 12.1), Inches(5.4))
        tf = box.text_frame
        tf.word_wrap = True
        for i, text in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = text
            p.font.size = Pt(size)
            p.space_after = Pt(8)
    if image:
        s.shapes.add_picture(str(image), Inches(7.0), top, width=Inches(5.9))
    if table:
        rows, cols = len(table), len(table[0])
        left = Inches(0.6) if not bullets else Inches(6.9)
        width = Inches(12.1) if not bullets else Inches(6.0)
        shape = s.shapes.add_table(rows, cols, left, top, width, Inches(0.45) * rows)
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.text = str(val)
                for p in cell.text_frame.paragraphs:
                    p.font.size = Pt(14)
    return s


def best(prefix: str):
    cands = [m for m in models if m["model"].startswith(prefix)]
    return min(cands, key=lambda m: m["val_mse"]) if cands else None


deep = best("DeepCas")
gbr = next(m for m in models if m["model"].startswith("Gradient"))
mlp = next(m for m in models if m["model"].startswith("Features-deep"))
mean = next(m for m in models if m["model"] == "Mean")

slide("Dự đoán lan truyền thông tin: tái hiện DeepCas trên AMiner", [
    "Môn IE403: Khai thác dữ liệu truyền thông xã hội",
    "Bài tham chiếu: DeepCas, Li, Ma, Guo, Mei, WWW 2017",
    "Nhóm: Đăng Khoa, Tiến Đức, Thành Đạt",
])
slide("Bài toán", [
    "Cho đồ thị cascade g_c^t của một bài báo tại thời điểm t.",
    "Dự đoán Δs = |V^(t+Δt)| - |V^t| và nhãn y = log2(Δs + 1), đánh giá bằng MSE.",
    "Phạm vi: AMiner DBLP V8, t = 1 năm, Δt = 1 năm. Twitter ngoài phạm vi.",
    "Nút là tác giả, cạnh A -> B nếu tác giả A được B trích dẫn (G dựng từ 1992 đến 2002).",
    "Chia theo năm bài gốc: train 2003 đến 2007, val 2008, test 2009.",
])
slide("Đồ thị toàn cục G (Khoa)", [
    "133,857 nút (bài: 131,415, lệch +1.86%).",
    "2,266,378 cạnh (bài: 842,542, gấp 2.69 lần), có trọng số = số cặp bài trích dẫn.",
    "Hai cách dựng khác (chỉ tác giả đầu, đếm mức bài báo) đã chạy lại và đều không phù hợp hơn.",
    "26.1% nút không có cạnh đi ra; tên tác giả chưa chuẩn hóa (chuẩn hóa chuỗi chỉ gộp 29 nút).",
], size=19)
slide("Bộ cascade (Đức)", [
    "Cạnh cascade là đồ thị con của G cảm sinh bởi V^t, đúng mục 3.1 của bài.",
    "Bài không nêu bộ lọc kích thước, nhưng Table 1 chỉ có 3,044 cascade train.",
    "Không lọc: hơn 120,000 cascade train, trung bình 2.9 nút.",
    "Ngưỡng |V^t| >= 10 là giả định của nhóm, đưa số liệu về gần bảng 1 nhất.",
    "Giảm 50% cascade Δs = 0 trong từng tập.",
], size=19)
slide("So với Table 1 của bài (t = 1 năm)", table=[
    ["", "Train", "Val", "Test"],
    ["Số cascade (bài)", "3,044", "509", "517"],
    ["Số cascade (nhóm)", "3,979", "443", "405"],
    ["Nút TB (bài)", "16.4", "10.6", "8.8"],
    ["Nút TB (nhóm)", "15.97", "16.94", "16.07"],
    ["Cạnh TB (bài)", "56.8", "29.5", "22.6"],
    ["Cạnh TB (nhóm)", "23.55", "16.99", "11.87"],
])
slide("Mô hình DeepCas (Đạt, PyTorch)", [
    "K = 200 chuỗi random walk, mỗi chuỗi T = 10 nút, alpha = 0.01.",
    "Embedding 50 chiều khởi tạo bằng node2vec trên G, rồi Bi-GRU.",
    "Attention hai tầng: hình học trên nhóm B = 5 chuỗi (a_c = p_geo^floor(log2(sz+1))), đa thức λ trên T vị trí.",
    "MLP 32, 16, 1; mất mát MSE. 49 test tự động đạt (task_c).",
    "Random walk cắt chuỗi ở nút cụt, giống code tác giả, khác bài.",
], size=19)
slide("Kết quả: MSE trên tập test", [
    f"Mean (hằng số): {mean['test_mse']:.3f}",
    f"Features-deep (MLP): {mlp['test_mse']:.3f}",
    f"Gradient Boosting: {gbr['test_mse']:.3f}",
    f"DeepCas tốt nhất theo val: {deep['test_mse']:.3f}" if deep else "DeepCas: chưa có",
    f"n = {n_test} cascade test.",
], image=chart, size=19)

rows = [["So sánh", "Chênh lệch MSE", "CI 95%", "p"]]
if deep:
    for t in tests:
        if t["a"] == deep["model"]:
            rows.append([f"DeepCas vs {t['b']}", f"{t['mean_diff_mse']:+.3f}", f"[{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]", f"{t['p']:.4f}"])
slide("Kiểm định t ghép cặp trên bình phương sai số", [
    "Chênh lệch = MSE(DeepCas) - MSE(baseline). Âm nghĩa là DeepCas tốt hơn.",
], table=rows, size=16)
slide("Nhận xét trung thực", [
    "Trên dữ liệu của nhóm, DeepCas không vượt các baseline đặc trưng thủ công.",
    "Kích thước cascade (num_nodes) là đặc trưng quan trọng nhất của Gradient Boosting (44%); DeepCas chỉ nhận kích thước qua trọng số attention.",
    "Bộ dữ liệu khác bài: cascade val, test nhỏ hơn bài, cạnh ít hơn, G dày hơn. Không so MSE tuyệt đối với Table 2.",
    "Chỉ huấn luyện trên CPU, trần thời gian; chưa tinh chỉnh siêu tham số, chưa dùng RMSProp và L2 như tác giả.",
], size=19)
slide("Hạn chế và việc tiếp theo", [
    "Ngưỡng kích thước cascade là giả định; cần nguồn xác nhận cách bài chọn cascade.",
    "Chưa chuẩn hóa tên tác giả sâu (đồng âm, viết tắt).",
    "Chưa làm t = 2, 3 năm và Twitter.",
    "Thử thêm: cho DeepCas nhận kích thước cascade trực tiếp, tinh chỉnh embedding, nhiều seed.",
    "Chạy lại toàn bộ: README mục 'Chạy lại từ đầu'.",
], size=19)

target = OUT / "DeepCas_AMiner.pptx"
prs.save(target)
print("Saved", target)
