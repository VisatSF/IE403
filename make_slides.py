"""Sinh slide tổng kết (docs/slides/DeepCas_AMiner.pptx) từ các file kết quả đã lưu.

Mọi con số kết quả trong slide được đọc từ JSON của pipeline, không gõ tay:
    outp/model_comparison.json  (do compare_models.py ghi)

    python make_slides.py            # cần python-pptx và matplotlib

Quy ước hiển thị: tối đa 5 gạch đầu dòng mỗi slide, chữ từ 18 pt trở lên, bảng chiếm
cả chiều ngang slide, để không tràn khung khi mở bằng PowerPoint hoặc Google Slides.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parent
OUT = BASE / "docs" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

comparison = json.loads((BASE / "outp" / "model_comparison.json").read_text(encoding="utf-8"))
models = comparison["models"]
tests = comparison["paired_t_tests"]
n_test = comparison["n_test"]


def find(prefix: str):
    return next((m for m in models if m["model"].startswith(prefix)), None)


mean = find("Mean")
lin = find("Linear")
gbr = find("Gradient")
mlp = find("Features-deep")
plain = find("DeepCas n2v")
size = find("DeepCas + kích thước")


def fmt(m) -> str:
    if m is None:
        return "chưa có"
    if m.get("test_mse_std") is not None:
        return f"{m['test_mse']:.3f} ± {m['test_mse_std']:.3f}"
    return f"{m['test_mse']:.3f}"


# ---------- biểu đồ test MSE
labels = {
    "Mean": "Dự đoán hằng số",
    "Linear Regression": "Hồi quy tuyến tính",
    "Gradient Boosting": "Gradient Boosting",
    "Features-deep (MLP)": "Features-deep (MLP)",
}
names, vals, errs, colors = [], [], [], []
for m in models:
    name = m["model"]
    if name.startswith("DeepCas + kích thước"):
        label, color = "DeepCas + kích thước (mở rộng)", "#e08a1e"
    elif name.startswith("DeepCas"):
        label, color = "DeepCas (đúng bài)", "#c0504d"
    else:
        label, color = labels.get(name, name), "#9aa5b1"
    names.append(label)
    vals.append(m["test_mse"])
    errs.append(m.get("test_mse_std") or 0.0)
    colors.append(color)
fig, ax = plt.subplots(figsize=(10, 4.4))
bars = ax.barh(names, vals, xerr=errs, color=colors, capsize=3)
ax.invert_yaxis()
ax.set_xlabel("Test MSE trên y = log2(Δs + 1); thấp hơn là tốt hơn (vạch lỗi: độ lệch chuẩn qua seed)")
for b, v, e in zip(bars, vals, errs):
    ax.text(v + e + 0.03, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=10)
ax.set_xlim(0, max(vals) * 1.18)
ax.grid(axis="x", alpha=0.2)
fig.tight_layout()
chart = OUT / "test_mse.png"
fig.savefig(chart, dpi=160)
plt.close(fig)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
LAYOUT = prs.slide_layouts[5]  # tiêu đề


def slide(title: str, bullets: list[str] | None = None, image: Path | None = None,
          table: list[list[str]] | None = None, size_pt: int = 20, col_widths: list[float] | None = None):
    s = prs.slides.add_slide(LAYOUT)
    s.shapes.title.text = title
    for p in s.shapes.title.text_frame.paragraphs:
        p.font.size = Pt(30)
    top = Inches(1.45)
    if bullets:
        box = s.shapes.add_textbox(Inches(0.6), top, Inches(12.1), Inches(5.3))
        tf = box.text_frame
        tf.word_wrap = True
        for i, text in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "• " + text
            p.font.size = Pt(size_pt)
            p.space_after = Pt(8)
    if image:
        s.shapes.add_picture(str(image), Inches(1.3), top, width=Inches(10.7))
    if table:
        rows, cols = len(table), len(table[0])
        shape = s.shapes.add_table(rows, cols, Inches(0.6), top, Inches(12.1), Inches(0.5) * rows)
        if col_widths:
            for c, w in enumerate(col_widths):
                shape.table.columns[c].width = Inches(w)
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.text = str(val)
                for p in cell.text_frame.paragraphs:
                    p.font.size = Pt(16)
                    if r == 0:
                        p.font.bold = True
                        p.font.color.rgb = RGBColor(255, 255, 255)
    return s


slide("Dự đoán lan truyền thông tin: tái hiện DeepCas trên AMiner", [
    "Môn IE403: Khai thác dữ liệu truyền thông xã hội",
    "Bài tham chiếu: DeepCas, Li, Ma, Guo, Mei, WWW 2017",
    "Nhóm: Duy Phúc (trưởng nhóm), Đăng Khoa, Tiến Đức, Thành Đạt",
], size_pt=24)
slide("Bài toán", [
    "Cho đồ thị cascade của một bài báo tại thời điểm t, dự đoán Δs = |V(t+Δt)| - |V(t)|.",
    "Nhãn y = log2(Δs + 1), đánh giá bằng MSE. Phạm vi: AMiner V8, t = 1 năm, Δt = 1 năm.",
    "Nút là tác giả; cạnh A -> B nếu A được B trích dẫn (G dựng từ 1992 đến 2002).",
    "Chia theo năm bài gốc: train 2003 đến 2007, val 2008, test 2009.",
    "Twitter và t = 2, 3 năm: ngoài phạm vi.",
])
slide("Đồ thị toàn cục G", [
    "133,857 nút (bài: 131,415; lệch +1.86%).",
    "2,266,378 cạnh có trọng số (bài: 842,542; gấp 2.69 lần).",
    "Hai cách dựng khác đã chạy lại và đều không phù hợp hơn.",
    "26.1% nút không có cạnh đi ra; tên tác giả chưa chuẩn hóa.",
])
slide("Bộ cascade", [
    "Cạnh cascade là đồ thị con của G cảm sinh bởi V(t), đúng mục 3.1 của bài.",
    "Bài không nêu bộ lọc, nhưng Table 1 chỉ có 3,044 cascade train.",
    "Không lọc kích thước: hơn 120,000 cascade train, trung bình 2.9 nút.",
    "Ngưỡng V(t) >= 10 nút là giả định của nhóm, gần Table 1 nhất.",
    "Giảm 50% cascade Δs = 0 trong từng tập.",
])
slide("So với Table 1 của bài (t = 1 năm)", table=[
    ["", "Train", "Val", "Test"],
    ["Số cascade (bài)", "3,044", "509", "517"],
    ["Số cascade (nhóm)", "3,979", "443", "405"],
    ["Nút trung bình (bài)", "16.4", "10.6", "8.8"],
    ["Nút trung bình (nhóm)", "15.97", "16.94", "16.07"],
    ["Cạnh trung bình (bài)", "56.8", "29.5", "22.6"],
    ["Cạnh trung bình (nhóm)", "23.55", "16.99", "11.87"],
], col_widths=[4.6, 2.5, 2.5, 2.5])
slide("Mô hình DeepCas (PyTorch)", [
    "K = 200 chuỗi random walk, mỗi chuỗi T = 10 nút, alpha = 0.01.",
    "Embedding 50 chiều khởi tạo bằng node2vec, rồi Bi-GRU.",
    "Attention hai tầng: hình học trên nhóm B = 5 chuỗi, đa thức trên T vị trí.",
    "MLP 32, 16, 1 với mất mát MSE; 50 test tự động.",
    "Walk cắt chuỗi ở nút cụt (giống code tác giả, khác mô tả của bài).",
])
slide("Kết quả: MSE trên tập test", image=chart)
bul = [
    f"Dự đoán hằng số: {fmt(mean)}; Features-deep (MLP): {fmt(mlp)}.",
    f"Gradient Boosting: {fmt(gbr)}; hồi quy tuyến tính: {fmt(lin)}.",
    f"DeepCas đúng bài: {fmt(plain)}.",
]
if size:
    bul.append(f"DeepCas + kích thước cascade: {fmt(size)} ({size['n_seeds']} seed).")
bul.append(f"n = {n_test} cascade test.")
slide("Kết quả (số liệu)", bul, size_pt=22)

if size:
    slide("Cải tiến: đưa kích thước cascade vào MLP", [
        "Gradient Boosting cho thấy kích thước cascade là đặc trưng quan trọng nhất.",
        "DeepCas đúng bài chỉ nhận kích thước qua trọng số attention.",
        "Mở rộng (không có trong bài): nối log2(sz + 1) vào đầu vào MLP.",
        f"Test MSE giảm từ {plain['test_mse']:.3f} xuống {size['test_mse']:.3f}, nhưng vẫn cao hơn baseline đặc trưng.",
        "Đây là thí nghiệm riêng, không dùng để so với kết quả của bài.",
    ])

rows = [["DeepCas so với", "Chênh lệch MSE", "CI 95%", "p"]]
for tag in ("DeepCas n2v", "DeepCas + kích thước"):
    for t in tests:
        if t["a"].startswith(tag):
            rows.append([f"{'đúng bài' if tag == 'DeepCas n2v' else '+ kích thước'}: {t['b']}",
                         f"{t['mean_diff_mse']:+.3f}", f"[{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]", f"{t['p']:.4f}"])
slide("Kiểm định t ghép cặp (bình phương sai số)", table=rows, col_widths=[6.1, 2.0, 2.6, 1.4])
slide("Nhận xét", [
    "Trên dữ liệu của nhóm, DeepCas đúng bài không vượt baseline đặc trưng thủ công.",
    "Kích thước cascade là tín hiệu mạnh; đưa nó vào MLP cải thiện rõ nhưng chưa đuổi kịp baseline.",
    "Dữ liệu khác bài (val, test lớn hơn, cạnh ít hơn), nên không so MSE tuyệt đối với bài.",
    "Huấn luyện trên CPU với trần thời gian, chưa tinh chỉnh siêu tham số.",
])
slide("Hạn chế và việc tiếp theo", [
    "Ngưỡng kích thước cascade là giả định; cách chọn cascade của bài chưa xác nhận được.",
    "Chưa cài bước nhảy sang nút bất kỳ trong random walk như mô tả của bài.",
    "Một số cấu hình chỉ có một seed hoặc bị cắt bởi trần thời gian.",
    "Chưa làm Twitter, t = 2, 3 năm; tên tác giả chưa chuẩn hóa sâu.",
    "Chạy lại: docs/report/BAO_CAO_TONG_HOP.md, mục 7.",
])

target = OUT / "DeepCas_AMiner.pptx"
prs.save(target)
print("Saved", target)
