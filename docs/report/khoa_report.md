# Báo cáo phần việc của Đăng Khoa: Đồ thị toàn cục $G$, Hạn chế dữ liệu và Baseline

**Thành viên:** Đăng Khoa  
**Mã nguồn chính:** `build_global_graph.py`, `run_graph_experiments.py`, `analyze_name_normalization.py`, `baseline_cascade.py`, `test_baseline_cascade.py`

---

## 1. Dựng đồ thị toàn cục $G$ (1992–2002) và đối sánh với bài báo

Theo mô tả tại Mục 4.1 của bài báo DeepCas (Li et al., WWW 2017), đồ thị nền toàn cục $G$ được xây dựng từ tập dữ liệu AMiner DBLP V8 (`dblp.v8/dblp.txt`, 3,177,882 bài báo) trên giai đoạn `1992 <= year <= 2002`. Mỗi nút của $G$ là một tác giả (trích từ trường `#@`), và một cạnh có hướng $a \to b$ được tạo khi bài báo $P$ (tác giả $b \in B$) trích dẫn bài báo $R$ (tác giả $a \in A$, với $a \neq b$). Trọng số cạnh bằng số cặp $(R, P)$ nối từ $a$ đến $b$. Kết quả xuất ra gồm `outp/global_graph_1992_2002.pkl`, `outp/global_node_metrics.pkl`, `outp/author_id_map.tsv`, và `outp/global_graph.txt` (đã chuẩn hóa về xuống dòng `LF`, 133,857 dòng, 1 tab).

So với số liệu Table 1 của bài báo gốc (`131,415` nút, `842,542` cạnh):
* **Số nút đạt 133,857** (lệch **+1.86%**), phù hợp với định nghĩa nút là tác giả.
* **Số cạnh đạt 2,266,378** (gấp **2.69 lần** con số `842,542` của bài; tổng trọng số toàn đồ thị là `3,456,651`, trọng số lớn nhất `236`, in-degree tối đa `752` của Philip S. Yu). Chênh lệch cạnh nhiều khả năng đến từ tích Descartes $|A| \times |B|$ giữa nhóm đồng tác giả; nhóm chưa tách riêng yếu tố này để kiểm chứng.

Để kiểm chứng các giả thuyết khác và xác nhận tính lặp lại, mình đã viết và chạy lại `python run_graph_experiments.py` trên `dblp.v8/dblp.txt` (lần xác nhận cuối chạy trong khoảng 33.3 giây):
* **Thử nghiệm 1 (chỉ lấy tác giả đầu $a_0 \to b_0$):** thu được **71,991 nút** (-45.22%) và **348,646 cạnh** (-58.62%), khớp hoàn toàn số liệu đã ghi trước đó nhưng mất gần một nửa số tác giả.
* **Thử nghiệm 2 (đếm ở mức bài báo `rid -> pid`):** nếu không lọc bài thiếu tác giả thu được **309,761 nút** (+135.71%) và **717,353 cạnh** (-14.86%), khớp hoàn toàn số liệu đã ghi (`graph_match_note.md`); nếu yêu cầu cả hai bài có tác giả thì còn **163,522 nút** và **493,422 cạnh**. Phương án này gần mốc cạnh nhưng sai thực thể nút của bài báo. Do đó nhóm giữ nguyên đồ thị tác giả đầy đủ và ghi nhận thẳng độ lệch cạnh là một hạn chế của dữ liệu V8.

---

## 2. Các hạn chế đã đo được của đồ thị $G$

1. **Tên tác giả chưa chuẩn hóa:** Chạy `python analyze_name_normalization.py` đọc trực tiếp từ `outp/author_id_map.tsv` (giữ nguyên toàn bộ `node_id`, không ghi đè file ánh xạ) để đo tác động của 3 bước chuẩn hóa cơ bản (bỏ dấu nháy đầu, gộp khoảng trắng, đưa về chữ thường). Kết quả cho thấy số nút chỉ giảm từ **133,857** xuống **133,828** (giảm **29 nút**, tương ứng **0.02%**, tạo thành **29 cặp** gộp lại như `Danah Boyd`/`danah boyd`, `ByungHoon Kang`/`Byunghoon Kang` : `14691`/`14700`, và 1 tên có dấu nháy đầu `'Maseka Lesaoana`). Như vậy chuẩn hóa chuỗi đơn giản chỉ xử lý được một phần rất nhỏ; phần chênh lệch +1.86% số nút nhiều khả năng đến từ phiên bản dữ liệu hoặc phân giải đồng âm sâu hơn.
2. **Độ lệch số cạnh (2.69x) và nút cụt:** Do tích Descartes đồng tác giả, đồ thị dày hơn mốc bài báo gốc, ảnh hưởng trực tiếp tới số cạnh cảm sinh của cascade ở Task B. Ngoài ra, **34,908 nút (26.1%)** không có cạnh đi ra (`null` trong `global_graph.txt`), làm random walk dừng sớm nếu không dùng cơ chế nhảy.

---

## 3. Kết quả mô hình Baseline trên dữ liệu Cascade thật

Bộ cascade được dựng lại ở đợt hoàn thiện cuối (ngưỡng kích thước V^t >= 10, xem `docs/report/task_b_tien_duc.md`), nên các con số baseline bên dưới thay thế bản chạy trên bộ cascade cũ (122,797 mẫu train, MSE trung bình 0.634).

Bộ đọc cascade riêng tuân thủ 7 trường trong `docs/CASCADE_FORMAT.md` (`baseline_cascade.py`, kiểm thử `python -m unittest test_baseline_cascade.py` đạt 5/5). Chạy trên cùng bộ chia của Task B (train **3,979**, val **443**, test **405**).

* **Lệnh chạy lại:** `python baseline_cascade.py --cascade-dir outp/cascades --seed 42`
* **Đặc trưng sử dụng (8 đặc trưng):** `num_nodes`, `num_edges`, mật độ đồ thị con `density`, bậc trung bình trong $G$ (`mean_degree_G`, `mean_in_degree_G`, `mean_out_degree_G`) và PageRank trong $G$ (`mean_pagerank_G`, `max_pagerank_G`) lấy từ `outp/global_node_metrics.pkl`.
* **Thước đo:** MSE trên nhãn $y = \log_2(\Delta s + 1)$.

| Mô hình Baseline | Train MSE | Val MSE | Test MSE |
|---|---:|---:|---:|
| **Mean Baseline** ($\bar{y}_{\text{train}} = 2.634452$) | 1.783616 | 1.872682 | 1.684266 |
| **Linear Regression** (`StandardScaler`) | 1.364419 | 1.791931 | **1.190214** |
| **Gradient Boosting Regressor** (`n_estimators=200, lr=0.05, max_depth=4, subsample=0.8, seed=42`) | 1.009750 | **1.260552** | 1.222993 |

Chọn theo Val MSE thì Gradient Boosting Regressor tốt nhất (Val 1.2606, Test 1.2230). Hồi quy tuyến tính có Test MSE thấp nhất (1.1902) nhưng Val MSE cao hơn nhiều (1.7919), tức là chênh lệch giữa val và test của mô hình này lớn, nên không dùng nó để chọn mô hình. Trong cây GBDT, `num_nodes` vẫn là đặc trưng quan trọng nhất (44.4%), tiếp theo là mật độ cạnh (11.6%) và bậc ra trung bình trong $G$ (9.6%). So sánh công bằng với DeepCas, gồm baseline mạng nơ-ron trên cùng đặc trưng và kiểm định t ghép cặp, nằm trong `compare_models.py` và `outp/model_comparison.json`.
