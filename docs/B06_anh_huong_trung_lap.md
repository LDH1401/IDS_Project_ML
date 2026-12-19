# B6 · Ảnh hưởng của bản ghi trùng lặp (S1 so với S2)

> **Notebook:** [notebooks/B03_scenarios_s3_s4.ipynb](file:///d:/IDS_Project_ML/notebooks/B03_scenarios_s3_s4.ipynb) (Mục 1)  
> **Bảng & Hình:** [b6_s1-vs-s2.csv](file:///d:/IDS_Project_ML/results/metrics/b6_s1-vs-s2.csv), [b6_s1-vs-s2-by-family.csv](file:///d:/IDS_Project_ML/results/metrics/b6_s1-vs-s2-by-family.csv), `results/figures/b6_s1-vs-s2.png`, `b6_s1-vs-s2-by-family.png`

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Vì sao phải so sánh S1 và S2?
Đây là bước trả lời nửa đầu của câu hỏi trung tâm **“Accuracy 99% có thật không?”**:
- **Kịch bản S1:** Chia train/test ngẫu nhiên trên dữ liệu **giữ nguyên bản ghi trùng lặp** (giống phần lớn các bài báo ML trên mạng). Sau khi bỏ `DNS_QUERY_ID` ở bước C1, tỉ lệ trùng lặp thật trong dữ liệu là **69,38% (UNSW)** và **77,44% (mẫu CIC-2018)**.
- **Kịch bản S2:** Khử sạch các bản trùng lặp trên 39 đặc trưng + `label_family` trước khi chia (`0%` bản test trùng với train/cal).

---

## 2. Cách xử lý trong code (`B03_scenarios_s3_s4.ipynb`, mục 1)
Notebook tự động gộp cả **2 nhóm mô hình** trên dữ liệu 39 đặc trưng:
1. **7 bộ phân loại có giám sát (A6):** đọc chỉ số mới nhất từ [results/logs/experiments_A.csv](file:///d:/IDS_Project_ML/results/logs/experiments_A.csv) (không sửa file log của A).
2. **4 bộ phát hiện bất thường (B5):** đọc trực tiếp file dự đoán `results/preds/{ds}_{S1,S2}_{model}.parquet` và đánh giá lại bằng cùng hàm `evaluate.evaluate()`.
3. Tính chênh lệch $\Delta = \text{S2} - \text{S1}$ cả ở mức tổng thể lẫn chi tiết theo từng `label_family`.

---

## 3. Kết quả nổi bật khi chuyển từ S1 → S2

### Với 7 bộ phân loại có giám sát (A6)
- **UNSW:** Tất cả 7 mô hình **tụt mạnh Macro-F1** khi bỏ trùng lặp:
  - `xgb`: `0,6954 → 0,5942` (**-0,1012**) · `rf`: `0,6934 → 0,5651` (**-0,1282**) · `dt`: `0,6921 → 0,5461` (**-0,1460**) · `knn`: `0,6426 → 0,5113` (**-0,1313**) · `lr`: `0,5642 → 0,4163` (**-0,1479**).
  - *Nguyên nhân:* Trong S1, các họ trùng nhiều như `bot-backdoor`, `other`, `recon` được mô hình “học thuộc lòng” rồi gặp lại bản sao y hệt ở test; sang S2 Recall tụt tới 20–57 điểm %.
- **CIC-2018:** Do `class_weight="balanced"` trong A6 kết hợp với việc S1 có tới hàng trăm nghìn flow `Benign` DNS trùng lặp khiến cây/tuyến tính bị phạt sai vào Benign (`xgb` S1 FPR lên tới `31,0%`). Khi sang S2 khử trùng `Benign`, FPR giảm còn `11,5%` nên Macro-F1 của `xgb` tăng `0,6428 → 0,7296` (nhưng Recall các họ hiếm/khó như `other`, `exploit-web` vẫn giảm).

### Với 4 bộ phát hiện bất thường (B5)
- **UNSW:** `ocsvm` tụt mạnh **DR `77,09% → 17,85%`** (`-59,24` điểm %), **PR-AUC `0,7552 → 0,4656`**; `kmeans` tụt **DR `43,14% → 23,33%`**; `iforest` tụt **DR `32,29% → 22,29%`**.
- **CIC-2018:** `ocsvm` tụt **DR `34,76% → 11,22%`**, `iforest` tụt **DR `22,40% → 16,94%`**; nhưng **PR-AUC của cả 4 mô hình tăng lên rõ rệt** (`iforest`: `0,6986 → 0,8108`, `kmeans`: `0,6681 → 0,7456`, `lof`: `0,2716 → 0,5391`) vì không gian `Benign` sau khi khử trùng DNS trở nên sạch và đồng đều hơn.
