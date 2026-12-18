# Ghi Chú: Mức Độ Khớp Với Bài Báo Gốc (DeepCas - Table 1)

> **Căn cứ đề bài Task A (Bước 4):** So sánh số nút và số cạnh với bài báo DeepCas (131,415 nút, 842,542 cạnh), ghi nhận xét ngắn về mức độ khớp.

---

## 1. Loại Đồ Thị Xây Dựng: Mạng Trích Dẫn Tác Giả (Author Citation Network)

* **Thực thể nút (Nodes):** Tên tác giả (trường `#@` trong AMiner DBLP).
* **Quan hệ cạnh (Edges):** Cạnh có hướng $A \to B$ biểu diễn **tác giả $A$ được tác giả $B$ trích dẫn** (chiều lan truyền thông tin / ảnh hưởng: cited $\to$ citing).
* **Phạm vi thời gian:** Giai đoạn lịch sử `1992 <= Year <= 2002`. Cả bài trích dẫn và bài được trích dẫn đều thuộc phạm vi này.

---

## 2. Bảng Đối Soát Số Liệu Thực Nghiệm

| Chỉ số mạng toàn cục $G$ | Kết quả của Nhóm | Mục tiêu DeepCas (Table 1) | Mức độ khớp & Đánh giá |
| :--- | :---: | :---: | :--- |
| **Số Nút (Tác giả)** | **133,857** | **131,415** | ✅ **Phù hợp** (lệch +1.86%) |
| **Số Cạnh (Quan hệ tác giả)** | **2,266,378** | **842,542** | ℹ️ Cao hơn 2.69x do hiệu ứng tích Descartes đồng tác giả |
| **Lượt trích dẫn bài báo gốc** | **718,679 – 931,324** | **842,542** | ✅ Con số 842,542 của bài nằm trọn trong khoảng này |
| **Thời gian chạy pipeline** | **~53 giây** | n/a | Tối ưu hóa stream parsing line-by-line |

---

## 3. Thử Nghiệm Các Cách Dựng Đồ Thị Khác (Tuần 2: Kiểm Tra Lệch Số Cạnh)

Nhằm kiểm tra xem số cạnh **842,542** trong Table 1 của DeepCas có đạt được bằng cách dựng khác hay không (ngưỡng mục tiêu: lọt vào khoảng **±20%** của `842,542`, tức `674,034 – 1,011,050` cạnh, đồng thời giữ đúng bản chất đồ thị và số nút ~`131,415`), nhóm đã chạy đối chiếu các phương án trên cùng dữ liệu `dblp.v8/dblp.txt` (1992–2002) và chạy lại xác nhận tính lặp lại bằng `python run_graph_experiments.py`:

| Phương án dựng đồ thị | Số Nút | Sai lệch Nút vs `131,415` | Số Cạnh | Sai lệch Cạnh vs `842,542` | Lọt ±20% Cạnh? | Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Bản hiện tại (All Authors Cartesian)** | **133,857** | **+1.86%** | **2,266,378** | **+168.99%** | ❌ Không | Khớp sát nút tác giả (98.2%), đúng định nghĩa bài báo |
| **Thử nghiệm 1: Chỉ lấy tác giả đầu (`a0 -> b0`)** | 71,991 | -45.22% | 348,646 | -58.62% | ❌ Không | Mất gần nửa số tác giả và thiếu nhiều cạnh (đã chạy lại, khớp 100%) |
| **Thử nghiệm 2: Đếm ở mức bài báo (`rid -> pid`, không lọc tác giả)** | 309,761 | +135.71% | 717,353 | -14.86% | ✅ Có (chỉ xét cạnh) | Sai thực thể nút (bài báo thay vì tác giả), lệch nút +135.7% (đã chạy lại, khớp 100%; nếu lọc có tác giả thì còn 163,522 nút / 493,422 cạnh) |

### Kết luận & Lý do giữ bản hiện tại
* **Thử nghiệm 1 (chỉ tác giả đầu):** Không đạt ngưỡng ±20% cạnh (-58.62%) và làm hụt 45.22% số nút tác giả.
* **Thử nghiệm 2 (mức bài báo):** Dù số cạnh mức bài báo (`717,353`) nằm trong ±20% của `842,542`, số nút lên tới `309,761` (+135.71%), không khớp mốc `131,415` nút và trái với định nghĩa của DeepCas (Mục 4.1: nút là **tác giả**).
* **Quyết định:** **Giữ nguyên bản đồ thị tác giả hiện tại** (133,857 nút, 2,266,378 cạnh), đồng thời bổ sung **trọng số cạnh** (tổng số cặp `(bài được trích dẫn, bài trích dẫn)` nối hai tác giả; tổng trọng số toàn đồ thị = `3,456,651`, lớn nhất = `236`) và xuất ra định dạng chuẩn DeepCas (`outp/global_graph.txt`, `outp/author_id_map.tsv`).

---

## 4. Nhận Xét Mức Độ Khớp (2–3 Dòng Chuẩn Báo Cáo)

1. **Về số lượng nút (Tác giả):** Kết quả đạt **133,857 nút**, lệch +1.86% so với mốc **131,415 nút** trong Table 1 của bài báo DeepCas. Con số này **phù hợp với** việc nút của $G$ là **tác giả** (không phải bài báo), cùng định nghĩa với bài. Phần chênh 1.86% **có thể do** khác phiên bản dữ liệu hoặc cách xử lý tên tác giả; nhóm chưa kiểm chứng nguyên nhân. Tên tác giả chưa được chuẩn hóa nên một số nút là cùng một người hoặc là nút nhiễu.
2. **Về số lượng cạnh (Quan hệ trích dẫn):** Đồ thị của nhóm đạt **2,266,378 cạnh**, cao hơn con số 842,542 do hiệu ứng tích Descartes giữa các nhóm đồng tác giả ($|A_{\text{cited}}| \times |B_{\text{citing}}|$ cạnh cho mỗi bài báo nhiều tác giả). Con số 842,542 của bài **có thể** là số liên kết ở mức bài báo (trong dữ liệu DBLP, số trích dẫn giữa các bài nằm trong khoảng 718k đến 931k), nhưng bài không nói rõ cách đếm nên đây chỉ là giả thuyết chưa xác nhận. Thử nghiệm 2 (717,353 cạnh mức bài báo) là cách duy nhất gần mốc cạnh, nhưng nút lại là bài báo nên sai thực thể.

---

## 5. Các Thông Số Mạng Nổi Bật

> Mô tả lĩnh vực của từng học giả dưới đây là hiểu biết chung, chưa đối chiếu với dữ liệu.

* **Phân phối bậc:** In-degree tối đa là **752** (trung bình: **16.93**).
* **Top 5 học giả được trích dẫn nhiều nhất (giai đoạn 1992–2002):**
  1. **Philip S. Yu** (752 lượt trích dẫn): Học giả tiên phong về Khai phá Dữ liệu (Data Mining).
  2. **Kang G. Shin** (717 lượt trích dẫn): Hệ thống phân tán và mạng máy tính.
  3. **Alok N. Choudhary** (712 lượt trích dẫn): Tính toán hiệu năng cao.
  4. **Mahmut T. Kandemir** (662 lượt trích dẫn): Kiến trúc máy tính và biên dịch.
  5. **Ian T. Foster** (650 lượt trích dẫn): Người đặt nền móng cho tính toán lưới (Grid Computing).
* **Đường dẫn tệp bàn giao:**
  * Đồ thị nền $G$ (NetworkX + `weight`): `outp/global_graph_1992_2002.pkl`
  * Bảng tra cứu chỉ số mạng: `outp/global_node_metrics.pkl`
  * Đồ thị định dạng chuẩn DeepCas: `outp/global_graph.txt`
  * Bảng ánh xạ tên tác giả $\leftrightarrow$ mã số nguyên: `outp/author_id_map.tsv`
