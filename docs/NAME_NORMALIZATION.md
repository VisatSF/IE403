# Phân tích chuẩn hóa tên tác giả

> **Lưu ý:** Chỉ phân tích đọc từ `outp/author_id_map.tsv`, **tuyệt đối không** tạo lại hay sửa đổi `outp/author_id_map.tsv` để giữ nguyên toàn bộ `node_id` cho các task còn lại.

## 1. Quy tắc chuẩn hóa áp dụng

Mỗi tên tác giả gốc được biến đổi qua 3 bước:
1. Bỏ dấu nháy ở đầu tên (`'`, `"`, `` ` ``, `‘`, `’`, `“`, `”`).
2. Gộp nhiều khoảng trắng liên tiếp thành một dấu cách và cắt khoảng trắng hai đầu.
3. Đưa toàn bộ về chữ thường (`.lower()`).

Lệnh chạy lại:
```bash
python analyze_name_normalization.py
```

## 2. Kết quả thống kê

| Chỉ số | Giá trị |
|---|---:|
| Tổng số nút gốc (`author_id_map.tsv`) | **133,857** |
| Số nút còn lại sau chuẩn hóa | **133,828** |
| Số nút giảm (số lượt gộp `k - 1`) | **29** (0.02%) |
| Số nhóm tên trùng sau chuẩn hóa (`k >= 2`) | **29** |
| Tổng số cặp tên gộp lại (`sum C(k, 2)`) | **29** |
| Số tên có dấu nháy đầu bị loại bỏ | **1** |
| Số tên có khoảng trắng thừa/liên tiếp | **0** |

## 3. 20 ví dụ cặp/nhóm tên được gộp lại

| STT | Tên chuẩn hóa | Số biến thể | Các tên gốc (`node_id`: `author_name`) |
|---:|---|---:|---|
| 1 | `byunghoon kang` | 2 | `14691`: `ByungHoon Kang`; `14700`: `Byunghoon Kang` |
| 2 | `chen-chau chu` | 2 | `17367`: `Chen-Chau Chu`; `17396`: `Chen-chau Chu` |
| 3 | `chun-hong chen` | 2 | `20177`: `Chun-Hong Chen`; `20223`: `Chun-hong Chen` |
| 4 | `danah boyd` | 2 | `22970`: `Danah Boyd`; `133730`: `danah boyd` |
| 5 | `dz-ching ju` | 2 | `29488`: `Dz-Ching Ju`; `29490`: `Dz-ching Ju` |
| 6 | `feng-hsiung hsu` | 2 | `34285`: `Feng-Hsiung Hsu`; `34294`: `Feng-hsiung Hsu` |
| 7 | `francis lepage` | 2 | `35073`: `Francis LePage`; `35074`: `Francis Lepage` |
| 8 | `frans de jong` | 2 | `35789`: `Frans De Jong`; `35805`: `Frans de Jong` |
| 9 | `ghassan al-qaimari` | 2 | `39165`: `Ghassan Al-Qaimari`; `39176`: `Ghassan al-Qaimari` |
| 10 | `ho-fung leung` | 2 | `45907`: `Ho-Fung Leung`; `45919`: `Ho-fung Leung` |
| 11 | `jae-hoon kim` | 2 | `50914`: `Jae-Hoon Kim`; `50948`: `Jae-hoon Kim` |
| 12 | `jin-fuw lee` | 2 | `56291`: `Jin-Fuw Lee`; `56341`: `Jin-fuw Lee` |
| 13 | `jin-soo kim` | 2 | `56324`: `Jin-Soo Kim`; `56346`: `Jin-soo Kim` |
| 14 | `jiu-lun fan` | 2 | `56670`: `Jiu-Lun Fan`; `56673`: `Jiu-lun Fan` |
| 15 | `jiung-yao huang` | 2 | `56683`: `Jiung-Yao Huang`; `56684`: `Jiung-yao Huang` |
| 16 | `kuang-hua chen` | 2 | `68342`: `Kuang-Hua Chen`; `68349`: `Kuang-hua Chen` |
| 17 | `kuu-young young` | 2 | `68639`: `Kuu-Young Young`; `68640`: `Kuu-young Young` |
| 18 | `larry j. leblanc` | 2 | `69504`: `Larry J. LeBlanc`; `69505`: `Larry J. Leblanc` |
| 19 | `miguel de miguel` | 2 | `83720`: `Miguel De Miguel`; `83769`: `Miguel de Miguel` |
| 20 | `nelson l. s. da fonseca` | 2 | `87751`: `Nelson L. S. Da Fonseca`; `87752`: `Nelson L. S. da Fonseca` |

## 4. Ghi chú về tên có dấu nháy đầu

Trong dữ liệu gốc có **1** tên bắt đầu bằng dấu nháy. Ví dụ:
- `0`: `'Maseka Lesaoana` -> `maseka lesaoana`
