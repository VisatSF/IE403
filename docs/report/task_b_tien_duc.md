# Báo cáo Task B: Bộ cascade, nhãn và chia tập (Tiến Đức)

> Ghi chú về tác giả: phần pipeline gốc (`build_cascades.py`, định dạng 7 trường, bảng giả thuyết) do Tiến Đức viết. Bản này cập nhật theo kết quả chạy lại trên dữ liệu thô V8 ở đợt hoàn thiện cuối (xem mục 4), do quản lý dự án thực hiện.

## 1. Định nghĩa cascade và nhãn

- **Nút:** tác giả. Chỉ giữ tác giả có trong đồ thị toàn cục G (133,857 nút).
- **Bài gốc:** bài báo AMiner V8 xuất bản 2003 đến 2009 có tác giả đầu thuộc G. Nút xuất phát là tác giả đầu.
- **V^t (t = 1 năm):** tác giả bài gốc và tác giả các bài trích dẫn nó trong các năm y đến y+1. Dữ liệu chỉ có năm nên trích dẫn cùng năm được tính vào V^t (tuỳ chọn `--exclude-same-year` để bỏ).
- **V^(t+Δt) (Δt = 1 năm):** mở rộng đến năm y+2.
- **Cạnh:** đồ thị con của G cảm sinh bởi V^t, đúng định nghĩa E_c^t ở mục 3.1 của bài. Trọng số lấy từ `global_graph.txt`.
- **Nhãn:** Δs = |V^(t+Δt)| - |V^t|, y = log2(Δs + 1).
- **Giảm mẫu:** giữ ngẫu nhiên một nửa cascade Δs = 0, thực hiện riêng trong từng tập (seed cố định).
- **Chia tập theo năm bài gốc:** train 2003 đến 2007, val 2008, test 2009.
- Định dạng file: 7 trường, xem `docs/CASCADE_FORMAT.md`.

## 2. Vì sao số cascade từng lệch bài gấp 40 đến 120 lần

Bài báo chỉ nêu cascade của một bài gồm mọi tác giả đã viết hoặc trích dẫn bài đó, và chia tập theo năm. Mục 4.1 không nêu ngưỡng kích thước hay bộ lọc nào khác, trong khi số bài V8 xuất bản 2003 đến 2007 và có tác giả đầu thuộc G lên tới hơn một trăm nghìn. Table 1 chỉ có 3,044 cascade train với 16.4 nút trung bình.

Nhóm quét lại toàn bộ dump V8 (3,272,991 bản ghi có `#index`) và thử các ngưỡng kích thước tối thiểu của V^t. Kết quả (sau giảm mẫu, so với Table 1):

| Cấu hình | Train | Val | Test | Nút TB train |
|---|---:|---:|---:|---:|
| Table 1 (bài) | 3,044 | 509 | 517 | 16.4 |
| Không lọc kích thước | 123,820 | 22,180 | 21,628 | 2.86 |
| Kích thước V^t >= 5 | 16,676 | 2,191 | 1,972 | 8.57 |
| Kích thước V^t >= 8 | 6,477 | 770 | 694 | 13.07 |
| **Kích thước V^t >= 10 (cấu hình chính)** | **3,979** | **443** | **405** | **15.97** |
| Kích thước V^t >= 12 | 2,643 | 284 | 245 | 18.76 |
| Kích thước V^t >= 10, không tính trích dẫn cùng năm | 3,009 | 318 | 283 | 15.00 |

Bảng đầy đủ (kèm số cạnh trung bình) nằm trong README mục "Khảo sát giả thuyết lọc mẫu".

**Kết luận:** ngưỡng |V^t| >= 10 là cách đơn giản nhất đưa số cascade train và số nút trung bình về gần Table 1. Đây là **giả định của nhóm**, không phải điều kiện được nêu trong bài. Phần còn lệch:
- Val và test: 443 và 405 cascade (bài 509 và 517), nhưng nút trung bình khoảng 16 (bài 10.6 và 8.8). Table 1 cho thấy cascade val và test nhỏ dần theo năm, còn V8 của nhóm thì không.
- Số cạnh trung bình (23.6 / 17.0 / 11.9) thấp hơn bài (56.8 / 29.5 / 22.6), trong khi G của nhóm lại dày hơn G của bài (2.27 triệu so với 0.84 triệu cạnh). Điều này cho thấy hai đồ thị cascade khác nhau ở cách xác định tập nút, và nhóm không có cách kiểm chứng cách bài làm.
- Vì vậy bộ dữ liệu là **bản tái hiện gần đúng, không khớp hoàn toàn Table 1**. Không so MSE tuyệt đối với Table 2 của bài.

## 3. Thống kê (5 dòng theo yêu cầu)

1. Số mẫu: train 3,979, val 443, test 405.
2. Nút trung bình: 15.97 / 16.94 / 16.07.
3. Cạnh trung bình: 23.55 / 16.99 / 11.87.
4. Cascade Δs = 0 trước khi giảm: 15.67%.
5. Cascade Δs = 0 sau khi giảm: 8.49%.

Tỉ lệ Δs = 0 giảm mạnh so với bản cũ (85% xuống 74%) vì ngưỡng kích thước loại hầu hết cascade nhỏ không có trích dẫn.

Biểu đồ phân phối Δs trước và sau giảm mẫu: `outp/cascades/cascade_growth_distribution.png` (hai panel: trước và sau khi giảm 50% cascade Δs = 0). Nhãn sau biến đổi log2(Δs + 1) có trung bình 2.63 (train), 2.46 (val), 2.57 (test).

## 4. Hạn chế và cách chạy lại

- Nhãn của bài gốc 2007 dùng trích dẫn đến hết 2009, lấn sang năm của tập val và test. Bài cũng chia theo năm xuất bản nên điều này có thể giống bài, nhưng cần ghi nhận.
- Cửa sổ thời gian chỉ chính xác đến năm, không phải ngày.
- Tên tác giả chưa chuẩn hóa nên một số tác giả bị tách thành nhiều nút (phân tích trong `docs/NAME_NORMALIZATION.md`: chỉ 29 cặp gộp được bằng chuẩn hóa chuỗi đơn giản).
- Chạy lại: `python build_cascades.py --input dblp.v8/dblp.txt` (khoảng 3 phút, khoảng 1 GB RAM, nhờ quét dump hai lượt và chỉ giữ tập số nguyên). Kiểm thử: `python -m unittest test_build_cascades`.
- Dữ liệu thô V8 tải từ trang AMiner (`dblp.v8.tgz`, 275 MB nén, 817 MB sau giải nén) và không đưa lên GitHub.
