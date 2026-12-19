# B10 — Phân tích Dịch chuyển phân phối (Distribution Shift) giữa UNSW và CIC-2018

> Tài liệu giải thích phần **B10**: giải đáp câu hỏi *“Vì sao cùng dùng chung 100% schema 39 đặc trưng NetFlow v2 mà mô hình train ở mạng này lại sụp đổ khi đem sang mạng kia ở S4?”*
> File liên quan: [src/shift.py](file:///d:/IDS_Project_ML/src/shift.py), [B04_shift_analysis.ipynb](file:///d:/IDS_Project_ML/notebooks/B04_shift_analysis.ipynb), [b10_adv-validation.csv](file:///d:/IDS_Project_ML/results/metrics/b10_adv-validation.csv), [b10_ks-table.csv](file:///d:/IDS_Project_ML/results/metrics/b10_ks-table.csv), [b10_adv-importance.png](file:///d:/IDS_Project_ML/results/figures/b10_adv-importance.png), [b10_ks-top-features.png](file:///d:/IDS_Project_ML/results/figures/b10_ks-top-features.png), [b10_feature-shift-overlay.png](file:///d:/IDS_Project_ML/results/figures/b10_feature-shift-overlay.png).

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Tại sao chỉ so sánh trên tập `Benign`?

Nếu ta đem **toàn bộ** dữ liệu (gồm cả tấn công) của 2 mạng ra so sánh, sự khác biệt có thể do CIC có `bruteforce` còn UNSW có `recon`. Khi **chỉ lọc riêng `Benign`** (lưu lượng bình thường đã khử trùng lặp của hai mạng), về mặt lý thuyết lưu lượng bình thường phải có đặc điểm tương đồng nếu muốn mô hình không bị phụ thuộc môi trường.

Nếu ngay cả `Benign` của 2 mạng cũng khác nhau một trời một vực → toàn bộ không gian chuẩn đã bị **dịch chuyển nền (covariate shift)**.

---

## 2. Hai công cụ đo độ dịch chuyển trong `src/shift.py`

### Công cụ 1 — Adversarial Validation (`adversarial_validation`)
- **Ý tưởng cực kỳ trực quan:** Gán nhãn **`0` cho Benign UNSW** và **`1` cho Benign CIC-2018**, rồi huấn luyện một bộ `RandomForestClassifier` (5-fold CV) để đoán xem một flow bình thường bất kỳ **đến từ mạng nào**.
  - Nếu 2 mạng giống nhau: mô hình chỉ đoán mò → **`ROC-AUC ≈ 0,50`**.
  - Nếu 2 mạng khác nhau: mô hình đoán trúng gần hết → **`ROC-AUC ≈ 1,00`**, và `feature_importances_` tự động chỉ mặt đặt tên những cột nào đang làm lộ “quốc tịch” của flow!
- **Kết quả đo được trên 39 đặc trưng:** **`CV ROC-AUC = 0,999999`** (gần như tách biệt hoàn toàn 100%).

### Công cụ 2 — Kiểm định Kolmogorov–Smirnov (`ks_table`)
- **Ý tưởng thống kê:** Với từng đặc trưng $j$, vẽ hàm phân phối tích luỹ thực nghiệm (ECDF) của UNSW Benign và CIC-2018 Benign. Thống kê `KS statistic` chính là **khoảng cách thẳng đứng lớn nhất** giữa hai đường cong ECDF đó (từ `0` = giống hệt tới `1` = không chồng lấn).
- **Kết quả đo được:** Có tới **24 / 39 đặc trưng** đạt mức dịch chuyển lớn **`KS ≥ 0,50`**.

---

## 3. Thủ phạm chính gây ra sự sụp đổ S4

| Hạng | Đặc trưng | KS statistic | Adv Importance | Nhóm | Giải thích bản chất |
|---|---|---:|---:|---|---|
| 1 | `L4_DST_PORT` | **0,8479** | **0,1145** | `port` shortcut | Dải cổng dịch vụ giả lập ở AWS (CIC) và UNSW lab khác nhau |
| 2 | `RETRANSMITTED_OUT_PKTS` | **0,8423** | **0,1084** | TCP/gói | Cấu hình TCP stack & tỷ lệ truyền lại khác nhau giữa 2 phòng lab |
| 3 | `RETRANSMITTED_IN_BYTES` | **0,8223** | **0,1070** | TCP/gói | Tương tự ở chiều vào |
| 4 | `MIN_TTL` | **0,7432** | **0,0907** | `ttl` shortcut | UNSW Benign cố định ở `TTL=31`; CIC-2018 tập trung ở `0/128` |
| 5 | `RETRANSMITTED_OUT_BYTES` | **0,8188** | **0,0817** | TCP/gói | Khác biệt kích thước gói truyền lại |
| 6 | `MAX_TTL` | **0,7429** | **0,0809** | `ttl` shortcut | Đi cặp với `MIN_TTL` |
| 7 | `MIN_IP_PKT_LEN` | **0,7435** | **0,0705** | TCP/gói | Cấu trúc MTU/gói nhỏ nhất khác nhau |

### Liên hệ trực tiếp tới S4 & Conformal:
- Vì mô hình cây (`XGBoost`, `Random Forest`) dựa rất mạnh vào `TTL` và `L4_DST_PORT` để phân biệt Benign vs Attack trong cùng một mạng, khi qua mạng mới có phân phối hoàn toàn khác (`AUC = 0,999999`), ranh giới đó gãy vụn (`xgb` DR chỉ còn `6,89%` và `2,30%`).
- Với Tầng 1 Conformal, giả định “dữ liệu mới cùng phân phối với `cal`” bị vi phạm nặng nề → `iforest` FPR nhảy từ `~1%` lên `11,57%` / `42,90%`.

---

## 4. Điểm nhấn kỹ thuật trong code `src/shift.py`

1. **Chặn ngưỡng `FLOAT32_MAX`:** Ở CIC-2018, một số cột tốc độ như `SRC_TO_DST_SECOND_BYTES` có giá trị lên tới `6.6e304`, nếu đưa thẳng vào `RandomForestClassifier` của `sklearn` sẽ bị ép sang `float32` gây lỗi vô cực. Hàm `_prepare_numeric_array` dùng `np.nan_to_num` + `np.clip(..., -FLOAT32_MAX, FLOAT32_MAX)` giống `src/preprocessing.py`.
2. **Dùng chung danh sách cột sạch:** Gọi `preprocessing.feature_columns` để bảo đảm loại bỏ hoàn toàn các cột nhãn, `row_id` và `DNS_QUERY_ID`.
