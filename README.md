# Task A: Xử lý Dữ liệu Thô AMiner DBLP & Dựng Đồ thị Toàn cục $G$ (1992–2002)

> **Đồ án:** Dự đoán Khả năng Bùng nổ Thông tin dựa trên các Đặc trưng Thủ công (Information Cascade Prediction via Hand-crafted Features)  
> **Bài báo gốc tham chiếu:** *DeepCas: an End-to-end Predictor of Information Cascades* (Cheng Li et al., WWW 2017)  
> **Bộ dữ liệu:** [AMiner DBLP Citation Network V8](https://aminer.org/citation)

---

## 1. Tổng quan & Vai trò của Task A

Trong toàn bộ pipeline của đồ án, **Task A** đóng vai trò là **Nền móng Dữ liệu Toàn cục (Global Data Foundation)**:
* **Cung cấp cho Task B (Lọc Cascade):** Đồ thị nền toàn cục $G$ để Task B lọc và trích xuất vết lan truyền thông tin $g_c^t$ của các bài báo xuất bản sau năm 2002.
* **Cung cấp cho Task C (Trích xuất Đặc trưng & Huấn luyện ML):** Bảng tra cứu $O(1)$ các chỉ số mạng toàn cục (`In-Degree`, `Out-Degree`, `PageRank`) để gắn đặc trưng cho các bài báo gốc (Root) và những người tham gia sớm (Early Adopters).

```mermaid
flowchart LR
    Raw["dblp.v8/dblp.txt\n(AMiner Raw Data)"] --> TaskA["Task A:\nbuild_global_graph.py"]
    TaskA --> Graph["outp/global_graph_1992_2002.pkl\n(Đồ thị nền G)"]
    TaskA --> Metrics["outp/global_node_metrics.pkl\n(Bảng chỉ số mạng O(1))"]
    Graph --> TaskB["Task B:\nLọc Cascade g_c^t"]
    Metrics --> TaskC["Task C:\nTrích xuất Đặc trưng & ML"]
    TaskA --> Viz["outp/global_graph_dashboard.html\noutp/global_graph_static.png"]
```

---

## 2. Mô hình Đồ thị Toàn cục $G$ (Chuẩn DeepCas)

Theo đúng thiết kế của bài báo DeepCas (Mục 3.1 & 4.1):
* **Nút (Nodes):** Đại diện cho các **Tác giả (Authors)** trong mạng khoa học.
* **Cạnh (Edges):** Cạnh có hướng $A \to B$ biểu diễn quan hệ **tác giả $A$ được tác giả $B$ trích dẫn** (chiều lan truyền thông tin / ảnh hưởng: từ bài được cite sang bài đi cite).
* **Quy tắc tạo cạnh:** Với bài báo $P$ (tác giả $B$) trích dẫn bài báo $R$ (tác giả $A$) trong giai đoạn 1992–2002, mọi cặp tác giả $(a \in A, b \in B)$ với $a \neq b$ sẽ hình thành cạnh có hướng $a \to b$.

---

## 3. Kết quả Thực nghiệm & Đối sánh với Bài báo DeepCas

| Chỉ số | Kết quả của Nhóm | DeepCas Target (Table 1) | Mức độ Khớp & Đánh giá |
| :--- | :--- | :--- | :--- |
| **Số Nút (Tác giả)** | **133,857** | **131,415** | ✅ **Khớp 98.2%** (chỉ lệch 1.8% do cập nhật bản DBLP V8) |
| **Số Cạnh (Quan hệ trích dẫn)** | **2,266,378** | **842,542** | ℹ️ Gấp 2.69x do tích Descartes giữa các nhóm đồng tác giả ($|A| \times |B|$) |
| **Lượt trích dẫn bài báo gốc** | **718,679 – 931,324** | **842,542** | ✅ Con số 842k của bài báo nằm đúng ở giữa khoảng này |
| **In-degree cao nhất** | **752** | — | **Philip S. Yu** (Học giả Data Mining đầu ngành) |
| **In-degree trung bình** | **16.93** | — | Phản ánh mức độ liên kết học thuật mật thiết |
| **Thời gian chạy toàn bộ** | **~53 giây** | — | Tối ưu hóa đọc stream line-by-line |

---

## 4. Cấu trúc Thư mục

```text
D:\IE403\
├── dblp.v8\
│   └── dblp.txt                 # Dữ liệu thô AMiner DBLP V8 (~800 MB)
├── outp\                        # Thư mục chứa toàn bộ sản phẩm bàn giao
│   ├── global_graph_1992_2002.pkl   # Đồ thị NetworkX DiGraph đã serialize (có attr 'weight')
│   ├── global_node_metrics.pkl      # Dict tra cứu {author: {in, out, pagerank}}
│   ├── global_graph.txt             # Đồ thị chuẩn DeepCas (node_id\tnbr:weight... hoặc null)
│   ├── author_id_map.tsv            # Ánh xạ node_id (0..133856) <-> author_name
│   ├── global_graph_dashboard.html  # Dashboard tương tác Plotly (chạy offline)
│   └── global_graph_static.png      # Ảnh tĩnh 6 panel phục vụ báo cáo (180 DPI)
├── build_global_graph.py        # Pipeline chính: Parse -> Dựng G -> Metrics -> Xuất file
├── compute_global_metrics.py    # Script tái tính toán metrics độc lập
├── visualize_global_graph.py    # Script sinh dashboard và ảnh tĩnh
├── aminer-schema.md             # Tài liệu mô tả Schema dữ liệu AMiner
├── graph_match_note.md          # Báo cáo đánh giá mức độ khớp với bài báo gốc
├── requirements.txt             # Danh sách thư viện Python cần thiết
├── README.md                    # Tài liệu tổng quan dự án (file này)
└── HUONG_DAN_CHAY.md            # Hướng dẫn chi tiết cách cài đặt & chạy mã nguồn
```

---

## 5. Hướng dẫn Tích hợp cho Task B & Task C

Để nạp dữ liệu bàn giao từ Task A sang các task tiếp theo:

```python
import pickle
import networkx as nx

# 1. Nạp đồ thị toàn cục G cho Task B
with open("outp/global_graph_1992_2002.pkl", "rb") as f:
    G: nx.DiGraph = pickle.load(f)

print(f"Nodes: {G.number_of_nodes():,}, Edges: {G.number_of_edges():,}")

# 2. Tra cứu đặc trưng O(1) cho Task C
with open("outp/global_node_metrics.pkl", "rb") as f:
    metrics = pickle.load(f)

author = "Philip S. Yu"
print(metrics[author])
# Output: {'in_degree': 752, 'out_degree': 1134, 'pagerank': 0.000145...}

# 3. Nạp bảng ánh xạ tác giả -> mã số nguyên (cho Task B / Cascade)
author_to_id = {}
with open("outp/author_id_map.tsv", "r", encoding="utf-8") as f:
    next(f)  # bỏ dòng header: node_id\tauthor_name
    for line in f:
        nid, name = line.rstrip("\n").split("\t", 1)
        author_to_id[name] = int(nid)

print(author_to_id["Philip S. Yu"])
# Đồ thị chuẩn DeepCas nằm tại: outp/global_graph.txt
```

<!-- TASK_B_STATS_START -->
## Task B: Bộ dữ liệu cascade (2003–2009)

Chạy lại bằng `python build_cascades.py` (có thể đặt `--seed N`). Đầu vào: `dblp.v8/dblp.txt`, `outp/global_graph.txt`, `outp/author_id_map.tsv`. Seed: `403`. Cascade gồm tác giả bài gốc và tác giả các bài trích dẫn trong cửa sổ. Cạnh là đồ thị con cảm sinh từ G: chỉ giữ cạnh có cả hai đầu trong danh sách nút, lấy trọng số từ `global_graph.txt`. Dữ liệu chỉ có năm xuất bản nên cửa sổ thời gian là xấp xỉ theo năm. Cấu hình chính: mọi bài gốc trong 2003–2009 có tác giả đầu tiên thuộc G; không áp thêm ngưỡng kích thước hoặc điều kiện cạnh. Các bộ lọc khác trong bảng là giả thuyết khảo sát, không được nêu như điều kiện trong bài báo. G hiện tại có 2.266.378 cạnh, khác mốc 842.542 cạnh trong bài báo nên số cạnh cascade có thể lệch đáng kể.

1. Số mẫu sau lọc và downsample: train **122,797** (DeepCas 3,044), val **21,927** (509), test **21,336** (517).
2. Số nút trung bình/cascade: train **2.65**, val **2.32**, test **2.21**.
3. Số cạnh trung bình/cascade: train **1.58**, val **0.78**, test **0.62**.
4. Cascade Δs = 0 trước downsampling: **85.16%**.
5. Cascade Δs = 0 sau downsampling: **74.16%**.

Cảnh báo: cascade có bài gốc năm 2007 dùng trích dẫn đến hết năm 2009 để tính nhãn (`t=1`, `Δt=1`).

### Khảo sát giả thuyết lọc mẫu

Số cascade và trung bình kích thước được tính sau khi giảm một nửa cascade có `Δs=0` trong từng tập.

| Giả thuyết | Tập | Số cascade | Nút TB | Cạnh TB |
|---|---:|---:|---:|---:|
| Mốc: bài gốc có tác giả đầu trong G | train | 122,797 | 2.65 | 1.58 |
| Mốc: bài gốc có tác giả đầu trong G | val | 21,927 | 2.32 | 0.78 |
| Mốc: bài gốc có tác giả đầu trong G | test | 21,336 | 2.21 | 0.62 |
| Có ít nhất một bài trích dẫn trong cửa sổ t | train | 27,869 | 5.16 | 4.26 |
| Có ít nhất một bài trích dẫn trong cửa sổ t | val | 4,981 | 4.41 | 2.16 |
| Có ít nhất một bài trích dẫn trong cửa sổ t | test | 4,692 | 4.16 | 1.68 |
| Kích thước cascade tối thiểu 2 nút | train | 80,196 | 3.53 | 2.41 |
| Kích thước cascade tối thiểu 2 nút | val | 12,528 | 3.32 | 1.36 |
| Kích thước cascade tối thiểu 2 nút | test | 11,592 | 3.23 | 1.12 |
| Kích thước cascade tối thiểu 5 nút | train | 14,126 | 7.94 | 8.35 |
| Kích thước cascade tối thiểu 5 nút | val | 1,831 | 7.87 | 5.10 |
| Kích thước cascade tối thiểu 5 nút | test | 1,590 | 7.67 | 4.17 |
| Có ít nhất một cạnh cảm sinh từ G | train | 42,170 | 4.40 | 4.60 |
| Có ít nhất một cạnh cảm sinh từ G | val | 4,865 | 4.40 | 3.50 |
| Có ít nhất một cạnh cảm sinh từ G | test | 4,195 | 4.31 | 3.10 |

DeepCas Table 1 (t=1) tham chiếu: 3.044/509/517 cascade; nút trung bình 16,4/10,6/8,8; cạnh trung bình 56,8/29,5/22,6 (train/val/test).
<!-- TASK_B_STATS_END -->
