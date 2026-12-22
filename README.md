# Task A: Xử lý Dữ liệu Thô AMiner DBLP & Dựng Đồ thị Toàn cục $G$ (1992–2002)

> **Đồ án:** Dự đoán lan truyền thông tin (information cascade) bằng mô hình học sâu end-to-end DeepCas, cài bằng PyTorch  
> **Bài báo gốc tham chiếu:** *DeepCas: an End-to-end Predictor of Information Cascades* (Cheng Li et al., WWW 2017)  
> **Bộ dữ liệu:** [AMiner DBLP Citation Network V8](https://aminer.org/citation)

> **Task C – Mô hình DeepCas (PyTorch):** xem [`task_c/README.md`](task_c/README.md), gồm random walk, mô hình, test và cách chạy. Tài liệu nằm trong [`docs/`](docs/): [tóm tắt bài](docs/Tom_tat_DeepCas.md) và [đối chiếu với `gen_walks` của tác giả](docs/gen_walks_note.md).

---

## Trạng thái hoàn thành của đồ án

**Kết luận:** đồ án ở mức hoàn thành, là một bản tái hiện gần đúng và minh bạch của DeepCas trên AMiner DBLP V8 (t = 1 năm, Δt = 1 năm). Các giả định và hạn chế được nêu rõ bên dưới.

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Đồ thị toàn cục G (1992-2002) | Xong | Task A, `outp/global_graph.txt` |
| Cascade và nhãn log2(Δs+1) | Xong, gần đúng | 3,979 / 443 / 405 (bài báo 3,044 / 509 / 517), ngưỡng \|V^t\| >= 10 là giả định của nhóm |
| Baseline (Mean, Linear, GBR, Features-deep) | Xong | 3 seed cho GBR và MLP |
| Random walk (3 chế độ) và mô hình DeepCas | Xong | Bi-GRU, attention hai tầng, MSE; kiểm thử `pytest` đạt |
| Embedding node2vec khởi tạo | Xong | `task_c/embed_nodes.py` |
| So sánh mô hình và t-test ghép cặp | Xong | `outp/model_comparison.json` |
| Mở rộng `--size-feature` (ngoài bài báo) | Xong | 3 seed |
| Báo cáo tổng hợp | Xong | [`docs/report/BAO_CAO_TONG_HOP.md`](docs/report/BAO_CAO_TONG_HOP.md) |
| Slide và báo cáo Word | Xong, chỉ lưu trên máy trưởng nhóm | Không đưa lên GitHub |

**Kết quả chính (test MSE, 405 cascade):** Mean 1.684; Linear 1.190; GBR 1.211; Features-deep 1.193; DeepCas đúng bài 1.627 đến 1.635; DeepCas + kích thước 1.352. DeepCas không vượt baseline đặc trưng thủ công trên bộ dữ liệu này.

**Hạn chế còn lại:** quy tắc chọn cascade là giả định; thống kê val/test khác bài báo; DeepCas đúng bài chỉ 1 seed và một số lần chạy bị giới hạn thời gian; chưa cài trạng thái jump khi random walk gặp nút cụt; chưa làm Twitter và t = 2, 3 năm. Chưa chạy lại độc lập kết quả huấn luyện cũ của Đạt trên bộ dữ liệu trước.

**Nhánh:** toàn bộ phần hoàn thiện nằm ở nhánh `pm-complete`, cần trưởng nhóm gộp vào `main`. `docs/REVIEW_TUAN2.md` là biên bản review tuần 2 (lịch sử), các lỗi nêu trong đó đã được xử lý.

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

<!-- TASK_B_STATS_START -->
## Task B: Bộ dữ liệu cascade (2003–2009)

Chạy lại bằng `python build_cascades.py` (có thể đặt `--seed N`). Đầu vào: `dblp.v8/dblp.txt`, `outp/global_graph.txt`, `outp/author_id_map.tsv`. Seed: `403`. Cascade gồm tác giả bài gốc và tác giả các bài trích dẫn trong cửa sổ. Cạnh là đồ thị con cảm sinh từ G: chỉ giữ cạnh có cả hai đầu trong danh sách nút, lấy trọng số từ `global_graph.txt`. Dữ liệu chỉ có năm xuất bản nên cửa sổ thời gian là xấp xỉ theo năm; trích dẫn cùng năm với bài gốc được tính vào V^t. Cấu hình chính: bài gốc 2003–2009 có tác giả đầu thuộc G và **kích thước V^t >= 10**. Ngưỡng kích thước này là **giả định của nhóm**, không được nêu trong bài báo: không có bộ lọc nào trong mục 4.1 giải thích việc Table 1 chỉ có khoảng 3.000 cascade train, và ngưỡng 10 nút cho số cascade train và số nút trung bình gần Table 1 nhất trong các ngưỡng đã thử. Số cascade val và test vẫn thấp hơn bài và số nút trung bình val và test cao hơn bài, nên bộ dữ liệu này là bản tái hiện gần đúng, không khớp hoàn toàn. G hiện tại có 2.266.378 cạnh, gấp 2,69 lần mốc 842.542 cạnh của bài nên số cạnh cascade có thể lệch.

1. Số mẫu sau lọc và downsample: train **3,979** (DeepCas 3,044), val **443** (509), test **405** (517).
2. Số nút trung bình/cascade: train **15.97**, val **16.94**, test **16.07**.
3. Số cạnh trung bình/cascade: train **23.55**, val **16.99**, test **11.87**.
4. Cascade Δs = 0 trước downsampling: **15.67%**.
5. Cascade Δs = 0 sau downsampling: **8.49%**.

Cảnh báo: cascade có bài gốc năm 2007 dùng trích dẫn đến hết năm 2009 để tính nhãn (`t=1`, `Δt=1`).

### Khảo sát giả thuyết lọc mẫu

Số cascade và trung bình kích thước được tính sau khi giảm một nửa cascade có `Δs=0` trong từng tập.

| Giả thuyết | Tập | Số cascade | Nút TB | Cạnh TB |
|---|---:|---:|---:|---:|
| Cấu hình chính: kích thước V^t >= 10 | train | 3,979 | 15.97 | 23.55 |
| Cấu hình chính: kích thước V^t >= 10 | val | 443 | 16.94 | 16.99 |
| Cấu hình chính: kích thước V^t >= 10 | test | 405 | 16.07 | 11.87 |
| Không lọc kích thước (mọi bài gốc có tác giả đầu trong G) | train | 123,820 | 2.86 | 1.93 |
| Không lọc kích thước (mọi bài gốc có tác giả đầu trong G) | val | 22,180 | 2.47 | 0.95 |
| Không lọc kích thước (mọi bài gốc có tác giả đầu trong G) | test | 21,628 | 2.36 | 0.74 |
| Có ít nhất một bài trích dẫn trong cửa sổ t | train | 30,874 | 5.74 | 5.46 |
| Có ít nhất một bài trích dẫn trong cửa sổ t | val | 5,214 | 4.99 | 2.90 |
| Có ít nhất một bài trích dẫn trong cửa sổ t | test | 5,090 | 4.71 | 2.19 |
| Kích thước V^t >= 2 | train | 81,897 | 3.81 | 2.93 |
| Kích thước V^t >= 2 | val | 12,835 | 3.55 | 1.64 |
| Kích thước V^t >= 2 | test | 11,995 | 3.47 | 1.35 |
| Kích thước V^t >= 5 | train | 16,676 | 8.57 | 9.89 |
| Kích thước V^t >= 5 | val | 2,191 | 8.43 | 6.19 |
| Kích thước V^t >= 5 | test | 1,972 | 8.23 | 4.95 |
| Kích thước V^t >= 8 | train | 6,477 | 13.07 | 17.81 |
| Kích thước V^t >= 8 | val | 770 | 13.27 | 12.08 |
| Kích thước V^t >= 8 | test | 694 | 12.91 | 9.00 |
| Kích thước V^t >= 12 | train | 2,643 | 18.76 | 29.90 |
| Kích thước V^t >= 12 | val | 284 | 20.49 | 22.30 |
| Kích thước V^t >= 12 | test | 245 | 19.76 | 15.35 |
| Kích thước V^t >= 10, không tính trích dẫn cùng năm | train | 3,009 | 15.00 | 20.34 |
| Kích thước V^t >= 10, không tính trích dẫn cùng năm | val | 318 | 16.25 | 14.59 |
| Kích thước V^t >= 10, không tính trích dẫn cùng năm | test | 283 | 15.46 | 10.22 |
| Có ít nhất một cạnh cảm sinh từ G | train | 44,030 | 4.86 | 5.46 |
| Có ít nhất một cạnh cảm sinh từ G | val | 5,161 | 4.87 | 4.11 |
| Có ít nhất một cạnh cảm sinh từ G | test | 4,526 | 4.83 | 3.59 |

DeepCas Table 1 (t=1) tham chiếu: 3.044/509/517 cascade; nút trung bình 16,4/10,6/8,8; cạnh trung bình 56,8/29,5/22,6 (train/val/test).
<!-- TASK_B_STATS_END -->

---

## Baseline Dự đoán Quy mô Cascade (Đặc trưng Thủ công)

Chạy lại toàn bộ pipeline bằng **một lệnh duy nhất** (đọc trực tiếp 3 tệp cascade chuẩn 7 trường trong `docs/CASCADE_FORMAT.md`, sử dụng `outp/author_id_map.tsv` và `outp/global_node_metrics.pkl`; không lọc thêm mẫu ngoài bộ chia train/val/test của Task B):

```bash
python baseline_cascade.py --cascade-dir outp/cascades --seed 42
```

* **Nhãn mục tiêu:** $y = \log_2(\Delta s + 1)$ (cùng công thức MSE với DeepCas).
* **Số mẫu:** train **3,979**, val **443**, test **405** (`seed = 42`, bộ cascade bản cuối với ngưỡng kích thước V^t >= 10; kết quả lưu tại `outp/baseline_results.json`).
* **Đặc trưng đầu vào (8 đặc trưng):** `num_nodes`, `num_edges`, `density`, `mean_degree_G`, `mean_in_degree_G`, `mean_out_degree_G`, `mean_pagerank_G`, `max_pagerank_G`.

| Mô hình Baseline | Train MSE | Val MSE | Test MSE | Ghi chú cấu hình |
|---|---:|---:|---:|---|
| **Mean Baseline** (trung bình tập train) | 1.783616 | 1.872682 | 1.684266 | Dự đoán hằng số $\bar{y}_{\text{train}} = 2.634452$ |
| **Linear Regression** | 1.364419 | 1.791931 | **1.190214** | `StandardScaler + LinearRegression`; Val MSE cao hơn nhiều Test MSE |
| **Gradient Boosting Regressor** *(tốt nhất theo val)* | 1.009750 | **1.260552** | 1.222993 | `n_estimators=200, lr=0.05, max_depth=4, subsample=0.8, random_state=42` |

Baseline mạng nơ-ron (Features-deep) và kiểm định t ghép cặp với DeepCas: `python compare_models.py`.

---

## 6. Hạn chế đã biết

* **Tên tác giả chưa được chuẩn hóa.** Nút là chuỗi tên thô của AMiner nên cùng một người có thể có nhiều cách viết (nhiều nút), và có nút nhiễu (ví dụ tên bắt đầu bằng dấu nháy `'Maseka Lesaoana`). Đã đo tác động bằng `python analyze_name_normalization.py` (không tạo lại `author_id_map.tsv`, chi tiết tại `docs/NAME_NORMALIZATION.md`): khi bỏ dấu nháy đầu, gộp khoảng trắng và viết thường, số nút giảm từ **133,857** xuống **133,828** (gộp **29 cặp** tên, tương ứng 0.02%).
* **Số cạnh gấp 2.69 lần bài** (2,266,378 so với 842,542). Hai thử nghiệm dựng khác (chỉ tác giả đầu: `71,991` nút / `348,646` cạnh; mức bài báo không lọc tác giả: `309,761` nút / `717,353` cạnh) đã được chạy lại bằng `python run_graph_experiments.py` và xác nhận lặp lại hoàn toàn, xem `graph_match_note.md`.
* **26.1% nút (34,908 nút) không có cạnh đi ra.** Random walk dừng sớm ở các nút này nếu không có trạng thái nhảy, xem `docs/gen_walks_note.md`.
* **Định dạng `global_graph.txt`** đã được chuẩn hóa sang xuống dòng **LF** (giữ nguyên 1 dấu tab và 133,857 nút `0..133,856`), kèm `.gitattributes` để giữ LF trên Windows.
* **Không `pickle.load` file `.pkl` lấy từ nguồn không tin cậy.** Hai file `.pkl` trong `outp/` do chính nhóm sinh ra; người ngoài nhóm nên dùng `global_graph.txt` và `author_id_map.tsv`.

---

## 7. Task C: Huấn luyện & Đánh giá Mô hình DeepCas (Thành Đạt)

* **Mã nguồn & tài liệu:** [`task_c/README.md`](task_c/README.md), [`docs/gen_walks_note.md`](docs/gen_walks_note.md), [`docs/report/task_c_thanh_dat.md`](docs/report/task_c_thanh_dat.md), tổng hợp kết quả [`task_c/results/runs_summary.csv`](task_c/results/runs_summary.csv).
* **Lưu ý:** bảng dưới đây là các lần chạy đầu tiên trên bộ cascade **cũ** (122,797 mẫu train, ngưỡng kích thước chưa áp dụng) và chỉ giữ làm lịch sử. Kết quả trên bộ cascade bản cuối nằm ở mục 8 và `task_c/README.md` mục "Cập nhật cuối".
* **Cấu hình chung (các lần chạy cũ):** `seed = 42`, `K = 200`, `T = 10`, `B = 5`, `α = 0.01`, `emb_dim = 50`, `gru_hidden = 32` (`Bi-GRU = 64`), `mlp_dims = (32, 16)`, `Adam(lr=2e-3)`, `batch_size = 256`, `eval_batch_size = 1024`, `epochs = 6`, trần thời gian `--time-limit 360` giây trên CPU (`Intel Core i7-6700`, không GPU).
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

---

## 8. Kết quả tổng hợp và chạy lại từ đầu

* **Báo cáo tổng hợp:** [`docs/report/BAO_CAO_TONG_HOP.md`](docs/report/BAO_CAO_TONG_HOP.md) (dữ liệu, mô hình, bảng MSE, kiểm định t ghép cặp, hạn chế).
* **Kết quả chính (test MSE trên log2(Δs + 1), 405 cascade):** dự đoán hằng số 1.684; hồi quy tuyến tính 1.190; Gradient Boosting 1.211 (3 seed); Features-deep (MLP) 1.193 (3 seed); DeepCas đúng bài 1.627 đến 1.635; DeepCas + kích thước cascade (mở rộng của nhóm) 1.352 ± 0.039 (3 seed). Trên bộ dữ liệu này DeepCas không vượt baseline đặc trưng thủ công, kể cả bản mở rộng.
* **Bộ cascade:** tái hiện gần đúng Table 1 với ngưỡng kích thước V^t >= 10 (giả định của nhóm), xem mục Task B ở trên.
* **Chạy lại:** xem mục 7 của báo cáo tổng hợp. Kiểm thử: `python -m unittest test_build_cascades test_baseline_cascade` và `cd task_c && pytest -q`.
