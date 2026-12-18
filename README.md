# Task A: Xử lý Dữ liệu Thô AMiner DBLP & Dựng Đồ thị Toàn cục $G$ (1992–2002)

> **Đồ án:** Dự đoán lan truyền thông tin (information cascade) bằng mô hình học sâu end-to-end DeepCas, cài bằng PyTorch  
> **Bài báo gốc tham chiếu:** *DeepCas: an End-to-end Predictor of Information Cascades* (Cheng Li et al., WWW 2017)  
> **Bộ dữ liệu:** [AMiner DBLP Citation Network V8](https://aminer.org/citation)

> **Task C – Mô hình DeepCas (PyTorch):** xem [`task_c/README.md`](task_c/README.md), gồm random walk, mô hình, test và cách chạy. Tài liệu nằm trong [`docs/`](docs/): [tóm tắt bài](docs/Tom_tat_DeepCas.md) và [đối chiếu với `gen_walks` của tác giả](docs/gen_walks_note.md).

---

## 1. Tổng quan & Vai trò của Task A

Trong toàn bộ pipeline của đồ án, **Task A** đóng vai trò là **Nền móng Dữ liệu Toàn cục (Global Data Foundation)**:
* **Cung cấp cho Task B (Lọc Cascade):** Đồ thị nền toàn cục $G$ để Task B lọc và trích xuất vết lan truyền thông tin $g_c^t$ của các bài báo xuất bản sau năm 2002.
* **Cung cấp cho Task C (Random walk và mô hình DeepCas):** File `global_graph.txt` và `author_id_map.tsv` để lấy mẫu random walk, huấn luyện embedding, Bi-GRU, attention và MLP. Bảng chỉ số mạng (`In-Degree`, `Out-Degree`, `PageRank`) chỉ dùng để phân tích và làm baseline đặc trưng, không phải đầu vào của DeepCas.

```mermaid
flowchart LR
    Raw["dblp.v8/dblp.txt\n(AMiner Raw Data)"] --> TaskA["Task A:\nbuild_global_graph.py"]
    TaskA --> Graph["outp/global_graph_1992_2002.pkl\n(Đồ thị nền G)"]
    TaskA --> Metrics["outp/global_node_metrics.pkl\n(Bảng chỉ số mạng O(1))"]
    Graph --> TaskB["Task B:\nLọc Cascade g_c^t"]
    Metrics --> TaskC["Task C:\nRandom walk & mô hình DeepCas"]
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
| **Số Nút (Tác giả)** | **133,857** | **131,415** | ✅ **Phù hợp** (lệch +1.86%; nguyên nhân chưa kiểm chứng, có thể do khác phiên bản dữ liệu hoặc cách chuẩn hóa tên tác giả) |
| **Số Cạnh (Quan hệ trích dẫn)** | **2,266,378** | **842,542** | ℹ️ Gấp 2.69x; nhiều khả năng do tích Descartes giữa các nhóm đồng tác giả ($|A| \times |B|$), chưa tách riêng để kiểm chứng |
| **Lượt trích dẫn bài báo gốc** | **718,679 – 931,324** | **842,542** | ✅ Con số 842k của bài báo nằm đúng ở giữa khoảng này |
| **In-degree cao nhất** | **752** | n/a | **Philip S. Yu** (Học giả Data Mining đầu ngành) |
| **In-degree trung bình** | **16.93** | n/a | Phản ánh mức độ liên kết học thuật mật thiết |
| **Thời gian chạy toàn bộ** | **~53 giây** | n/a | Tối ưu hóa đọc stream line-by-line |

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
│   └── global_graph_static.png      # Ảnh tĩnh 8 panel phục vụ báo cáo (180 DPI)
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

---

## 6. Hạn chế đã biết

* **Tên tác giả chưa được chuẩn hóa.** Nút là chuỗi tên thô của AMiner nên cùng một người có thể có nhiều cách viết (nhiều nút), và có nút nhiễu (ví dụ tên bắt đầu bằng dấu nháy như `'Maseka Lesaoana`). Việc này làm số nút và số cạnh lệch so với bài và có thể làm nhiễu cascade.
* **Số cạnh gấp 2.69 lần bài** (2,266,378 so với 842,542). Hai thử nghiệm dựng khác (chỉ tác giả đầu, đếm mức bài báo) đã chạy một lần và chưa được chạy lại, xem `graph_match_note.md`.
* **26.1% nút (34,908 nút) không có cạnh đi ra.** Random walk dừng sớm ở các nút này nếu không có trạng thái nhảy, xem `docs/gen_walks_note.md` ở nhánh `task-c-deepcas-model`.
* **Định dạng `global_graph.txt`** hiện dùng một dấu tab và xuống dòng CRLF. File gốc của tác giả DeepCas dùng hai tab giữa mã nút và danh sách hàng xóm, nên cần chốt một quy ước chung cho cả nhóm.
* **Không `pickle.load` file `.pkl` lấy từ nguồn không tin cậy.** Hai file `.pkl` trong `outp/` do chính nhóm sinh ra; người ngoài nhóm nên dùng `global_graph.txt` và `author_id_map.tsv`.

---

## 7. Task C: Huấn luyện & Đánh giá Mô hình DeepCas (Thành Đạt)

* **Mã nguồn & tài liệu:** [`task_c/README.md`](task_c/README.md), [`docs/gen_walks_note.md`](docs/gen_walks_note.md), [`docs/report/task_c_thanh_dat.md`](docs/report/task_c_thanh_dat.md), tổng hợp kết quả [`task_c/results/runs_summary.csv`](task_c/results/runs_summary.csv).
* **Cấu hình chung:** `seed = 42`, `K = 200`, `T = 10`, `B = 5`, `α = 0.01`, `emb_dim = 50`, `gru_hidden = 32` (`Bi-GRU = 64`), `mlp_dims = (32, 16)`, `Adam(lr=2e-3)`, `batch_size = 256`, `eval_batch_size = 1024`, `epochs = 6`, trần thời gian `--time-limit 360` giây trên CPU (`Intel Core i7-6700`, không GPU).
* **Quy ước lọc dữ liệu:** tập `val` và `test` giữ 100% dữ liệu của Task B (`test` chỉ đánh giá 1 lần ở cuối bằng checkpoint có `val_mse` tốt nhất); tập `train` dùng `--max-train 12000` (lấy mẫu ngẫu nhiên không hoàn lại theo `seed = 42`, **giả định của nhóm** để khống chế thời gian chạy CPU).

| Lần chạy | Bộ dữ liệu | Chế độ walk | Seed | Thời gian train (tổng) | Best epoch | Train MSE | Val MSE | Test MSE |
|---|---|---|---:|---|---:|---:|---:|---:|
| **(a)** `run_a_legacy_degG` | Bản cũ 5 cột (`644d4e8e`, 248k/60k/62k) | `deg_G` | 42 | 398.54s (509.81s, chạm trần 360s ở ep 6) | 1 | 0.556151 | 0.514155 | 0.495306 |
| **(b)** `run_b_final_degG` | Bản cuối 7 cột (`outp/cascades`, 122k/21.9k/21.3k) | `deg_G` | 42 | 249.02s (293.32s) | 2 | 0.809585 | 0.654055 | 0.620137 |
| **(c)** `run_c_final_edge` | Bản cuối 7 cột (`outp/cascades`, 122k/21.9k/21.3k) | `edge` | 42 | 251.72s (296.28s) | 2 | 0.792358 | 0.645779 | 0.610506 |

Lệnh chạy lại trên dữ liệu bản cuối (cần đặt `outp/cascades/cascade_{train,val,test}.txt` từ nhánh `task-b-cascades`):

```bash
python task_c/train_deepcas.py --run-name run_b_final_degG --cascade-dir outp/cascades --walk-mode deg_G --max-train 12000 --epochs 6 --batch-size 256 --eval-batch-size 1024 --lr 2e-3 --time-limit 360 --seed 42
```

