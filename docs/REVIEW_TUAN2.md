# Review tuần 2 (14/12/2026)

Người review: quản lý dự án. Mọi con số dưới đây do người review tự chạy lại từ repo (clone mọi nhánh), không lấy từ README của thành viên.

## 1. Ai đã làm gì (so với bảng phân công tuần 2)

Nhánh: `main` (Khoa), `task-b-cascades` (Đức), `task-c-deepcas-model` (Đạt). Cả ba nhánh chưa được merge.

| Người | Việc | Trạng thái | Bằng chứng |
| --- | --- | --- | --- |
| Khoa | Thử 2 cách dựng đồ thị khác, ghi lý do giữ bản cũ | Xong | `graph_match_note.md`: chỉ tác giả đầu 71,991 nút / 348,646 cạnh; mức bài báo 309,761 nút / 717,353 cạnh. Chưa chạy lại để kiểm tra độ lặp |
| Khoa | Trọng số cạnh | Xong | Đếm lại `outp/global_graph.txt`: 2,266,378 cạnh, tổng trọng số 3,456,651, lớn nhất 236, không cạnh tự trỏ hay trùng |
| Khoa | Xuất `global_graph.txt` và file ánh xạ | Xong, lệch định dạng nhỏ | 133,857 nút, mã 0..133,856 liền mạch, 34,908 nút (26.1%) ghi `null`. File dùng 1 tab và CRLF, bản gốc của tác giả dùng 2 tab |
| Đức | Đẩy việc tuần 1 lên GitHub | Xong | Nhánh `task-b-cascades` (commit 644d4e8, 07/12) và `IE403-taskB` (demo cũ) |
| Đức | Đối chiếu số cascade với Table 1 | Làm nhưng KHÔNG khớp, chưa giải thích | train 248,179 / val 60,060 / test 62,098 so với 3,044 / 509 / 517 (gấp khoảng 80 đến 120 lần). Nút TB 2.27 / 2.05 / 1.97 so với 16.4 / 10.6 / 8.8. Cạnh TB 5.50 / 5.71 / 3.81 so với 56.8 / 29.5 / 22.6 |
| Đức | Nhãn log2(Δs+1), giảm 50% Δs=0, chia 2003-2007 / 2008 / 2009 | Xong về mặt code | `build_cascades.py`. Tự đọc 3 file: không trùng mã, mọi mã nút nằm trong file ánh xạ, nhãn đều ứng với Δs nguyên. Tỉ lệ Δs=0 sau giảm 75.78% / 77.03% / 77.32%, gộp 76.24% khớp README |
| Đức | Xuất 3 file cascade | Có file, có 2 lỗi nội dung | Xem mục 2 |
| Đức | Biểu đồ phân phối Δs trước và sau log | Có | `outp/cascades/cascade_growth_distribution.png` (vẽ theo tập đã giảm mẫu, chưa có bản "trước khi giảm") |
| Đức | 5 dòng thống kê README | Có | Nhưng README nhánh này vẫn mở đầu bằng "Task A", và số liệu lệch xa bài |
| Đạt | Sửa bản tóm tắt theo công thức (4), WWW 2017, p_geo | Xong | `docs/Tom_tat_DeepCas.md`: hình học trên nhóm B=5, đa thức λ trên T vị trí, a_c = p_geo^floor(log2(sz+1)), đã ghi WWW 2017 |
| Đạt | Mô hình PyTorch, test hình dạng, overfit 20 mẫu | Xong, đã chạy lại | `pytest`: 35 test đạt (Python 3.12, torch 2.15.0+cpu). `deepcas_model.py`: (4,200,10) thành h(g_c) (4,64) thành f (4,), 23,814 tham số, MSE 20.84 xuống 0.000000 sau 300 bước |
| Đạt | 5 dòng đối chiếu gen_walks | Xong | `docs/gen_walks_note.md`: nút cụt, cách chọn nút xuất phát, điểm nút xuất phát, trọng số edge, cascade không cạnh |

Lưu ý khi chạy lại: `python deepcas_model.py` trên Windows (console cp1252) báo UnicodeEncodeError ở dòng in tiếng Việt. Chạy với `PYTHONIOENCODING=utf-8` thì bình thường. Đạt nên thêm `sys.stdout.reconfigure(encoding="utf-8")`.

## 2. Vấn đề cần sửa

### Đức (quan trọng nhất)

1. **Số cascade gấp 80 đến 120 lần bài.** Bài chỉ nêu "cascade của một bài gồm mọi tác giả đã viết hoặc trích dẫn bài đó" và chia theo năm, không nêu bộ lọc nào khác trong mục 4.1. Vì vậy chênh lệch này chưa giải thích được. Cần thử từng giả thuyết (bài có ít nhất 1 trích dẫn trong cửa sổ, bộ lọc theo kích thước, bộ lọc theo tập tác giả có trong G) và ghi kết quả từng thử nghiệm. Không được chọn bộ lọc chỉ để "vừa số".
2. **Cạnh của cascade không phải đồ thị con cảm sinh của G.** Bài (mục 3.1) định nghĩa E_c^t là các cạnh của G có cả hai đầu nằm trong V_c^t. Code của Đức tự sinh cạnh từ trích dẫn trong cửa sổ, và tạo clique giữa các tác giả cùng một bài trích dẫn (nên trong file có cả u:v và v:u giữa đồng tác giả). Cần dựng cạnh bằng cách lấy cạnh của G (kèm trọng số của G).
3. **Nút không có cạnh bị mất.** 82.4% cascade ghi cạnh là `null` và 204,482/248,179 cascade train có số nút lớn hơn số nút xuất hiện trong danh sách cạnh. Định dạng chung chỉ liệt kê cạnh nên các nút cô lập không có chỗ để lưu, và Đạt không thể dựng lại đủ nút. Cần chốt cách ghi (thêm trường danh sách nút hoặc ghi cạnh tự trỏ).
4. **Nút xuất phát sai nghĩa.** Code lấy nút có mã nhỏ nhất làm nút xuất phát. Cần dùng tác giả đầu của bài gốc (hoặc ghi rõ quy ước nếu bài gốc có nhiều tác giả).
5. **Mã cascade là mã bài của AMiner** (chuỗi hex), không phải số. Chấp nhận được nếu Đạt đọc theo kiểu chuỗi.
6. **Nhãn của bài gốc 2007 dùng trích dẫn đến hết 2009**, lấn sang giai đoạn val và test. Bài cũng chia theo năm xuất bản nên có thể giống bài, nhưng cần ghi vào README như một giới hạn.
7. Số liệu của bản chạy hiện tại **chưa thể kiểm chứng độc lập** vì không có `dblp.txt` (V8) trên máy review. Đức cần ghi sẵn lệnh chạy lại và thời gian chạy.

### Đạt

1. Walk vẫn cắt chuỗi khi gặp nút cụt (đã ghi trong `gen_walks_note.md`, trùng với code tác giả nhưng khác bài). Vì 26.1% nút của G không có cạnh đi ra, cần đo thực tế độ dài trung bình của chuỗi trên cascade thật rồi mới quyết định có cài trạng thái nhảy hay không.
2. Chưa có script đọc `cascade_*.txt` thành tensor, chưa có vòng huấn luyện và đánh giá MSE. Đây là việc của tuần 3, phụ thuộc vào việc Đức sửa file.
3. Ghi chú về định dạng nhóm cần chốt (xem mục 3).

### Khoa (đã sửa trong nhánh `pm-review-fixes`)

- README: dòng đề tài ghi "đặc trưng thủ công" và Task C ghi "trích xuất đặc trưng và huấn luyện ML", lệch với hướng DeepCas end-to-end. Đã sửa.
- README ghi 6 panel còn `HUONG_DAN_CHAY.md` ghi 8 panel. `visualize_global_graph.py` tạo lưới 4x2 nên đúng là 8. Đã sửa README.
- `graph_match_note.md`: bỏ chữ "khẳng định 100%", đổi "do cập nhật DBLP V8" thành "có thể do", thêm ghi chú thử nghiệm chưa chạy lại.
- Thêm mục "Hạn chế đã biết" vào README (tên tác giả chưa chuẩn hóa, nút nhiễu, số cạnh gấp 2.69 lần, 26.1% nút cụt, lệch định dạng 1 tab).

## 3. Định dạng chung cần chốt trong tuần 3

- `global_graph.txt`: 1 tab hay 2 tab, LF hay CRLF. Đề xuất: giữ 1 tab và LF, vì Đạt tự viết bộ đọc. Khoa đổi CRLF thành LF.
- `cascade_*.txt`: giữ 5 trường như bảng phân công (mã cascade, nút xuất phát, số nút, cạnh, nhãn) hay 6 trường như tác giả. Đề xuất: giữ 5 trường, thêm quy ước nút cô lập (mục 2, điểm 3 của Đức).
- Trường nhãn: bảng phân công ghi nhãn log2(Δs+1). Nên ghi thêm Δs thô để kiểm tra lại.

## 4. Việc giao cho tuần 3 (mỗi việc khoảng 1 ngày)

- **Đức:** sửa 4 điểm đầu ở mục 2 (cạnh cảm sinh từ G, nút cô lập, nút xuất phát, điều tra nguyên nhân số cascade). Ghi vào README bảng "thử nghiệm bộ lọc nào cho ra số nào". Hạn: 1 ngày sau khi chốt định dạng.
- **Đạt:** viết bộ đọc `cascade_*.txt` và `global_graph.txt`, vòng huấn luyện và đánh giá MSE trên tập val, chạy thử trên 1,000 cascade của Đức (có thể dùng bản hiện tại). Đo độ dài chuỗi thực tế.
- **Khoa:** đổi CRLF thành LF, chạy lại hai thử nghiệm dựng đồ thị để xác nhận kết quả lặp lại, và thử chuẩn hóa tên (bỏ dấu nháy đầu, gộp khoảng trắng, chữ hoa chữ thường) rồi đo số nút còn lại.

## 5. Câu hỏi chờ trưởng nhóm

1. Đề tài chốt là DeepCas end-to-end (đã sửa README theo hướng này). Nếu thầy muốn đặc trưng thủ công làm baseline thì giữ bảng chỉ số mạng của Khoa cho mục đích đó.
2. Hạn nộp của thầy, và thầy có yêu cầu công nghệ hay mức độ "so sánh với bài" cụ thể không.
3. Bản V19 để train và test trên V8: không làm (rò rỉ nhãn). Nếu làm, tách thành thí nghiệm riêng.
