# Khung đề mục & Số liệu viết Báo cáo cho Thành viên B (`B_report`)

> File này tổng hợp sẵn đề mục, bảng số liệu chuẩn 39 đặc trưng, tên file hình cần chèn (`results/figures/...`) và các luận điểm chính để Thành viên B dán và hoàn thiện nhanh vào [Google Docs báo cáo](https://docs.google.com/document/d/1PWkizUIBAZn_pZc29BnB8rvbn9BH37Zu/edit).

---

## Chương 2 · Dữ liệu *(A đã viết nháp bản Word ngày 07/12 — B cần review & cập nhật số liệu mới sau C1)*
- **Các điểm B cần kiểm tra khi review Chương 2 của A:**
  - Xác nhận đã cập nhật số liệu **sau bước C1 (bỏ `DNS_QUERY_ID`, còn 39 đặc trưng)**:
    - Tỉ lệ trùng lặp: UNSW `69,38%`; CIC-2018 `89,23%` trên file gốc / `77,44%` trên mẫu 1 triệu flow.
    - Kích thước tập chia S2: UNSW (`train` 414.924, `cal` 96.678, `test` 219.258), CIC-2018 (`train` 134.105, `cal` 23.491, `test` 67.542).
  - Hình B2 cần có trong mục EDA CIC-2018: `b2_class-distribution.png`, `b2_features-by-family.png`, `b2_correlation.png`, `b2_pca.png`, `b2_duplicates.png`, `b2_unsw-vs-cic.png`.

---

## Chương 3 · Phương pháp *(Phần của B: 3.3 Bộ phát hiện bất thường, 3.4 Conformal, 3.5 Hệ lai)*

### 3.3 Bộ phát hiện bất thường không giám sát (Tầng 1 — B5)
- **Nguyên tắc huấn luyện:** Chỉ sử dụng **80% flow `Benign`** của tập `train` (20% `Benign` còn lại tách làm tập hiệu chuẩn `cal`), tiền xử lý theo nhánh `distance` (`log1p` cột độ lớn + `StandardScaler` + one-hot `PROTOCOL`, `L7_PROTO`).
- **4 mô hình khảo sát:**
  1. **Isolation Forest (`iforest`):** 200 cây, `max_samples=256`.
  2. **One-Class SVM (`ocsvm`):** `Nystroem(kernel="rbf", n_components=300)` + `SGDOneClassSVM(nu=0.05)` (xấp xỉ tuyến tính chạy được trên hàng trăm nghìn flow).
  3. **Local Outlier Factor (`lof`):** `n_neighbors=20`, `novelty=True`, fit trên mẫu 10.000 flow Benign và chấm điểm theo lô 25.000 dòng.
  4. **K-Means (`KMeansDetector`):** $k = 8$ tâm cụm, điểm bất thường = khoảng cách Euclid tới tâm cụm gần nhất.
- **Quy ước chuẩn hoá điểm:** Đổi dấu `score_samples` của `sklearn` để điểm bất thường $s(x)$ càng cao càng đáng nghi.

### 3.4 Đặt ngưỡng bằng Conformal Anomaly Detection *(tóm tắt công thức dùng ở Chương 3, phân tích sâu ở Chương 6)*
- Công thức p-value: $p(x) = \frac{1 + \#\{s_i \in \text{cal} : s_i \ge s(x)\}}{n + 1}$. Cảnh báo khi $p(x) \le \alpha$ ($\alpha = 0{,}01$).

### 3.5 Kiến trúc Hệ lai 2 tầng (B7)
- **Thứ tự xử lý:** Tầng 2 (`XGBoost`) phân loại trước $\rightarrow$ chỉ những flow được Tầng 2 gán `Benign` mới đi qua Tầng 1 (`Isolation Forest` + Conformal $\alpha = 0{,}01$). Nếu $p(x) \le \alpha$, gắn nhãn cảnh báo `"unknown"` (nghi ngờ zero-day).
- **Tính chất:** Bảo toàn 100% cảnh báo có tên của Tầng 2 ($\text{DR}_{\text{hybrid}} \ge \text{DR}_{\text{clf}}$), chỉ đánh đổi tối đa $\alpha = 1\%$ FPR ở tầng 1 khi cùng phân phối.

---

## Chương 4 · Kết quả thực nghiệm (S1–S4) *(B viết chính)*

### 4.1 Thiết lập thí nghiệm *(A đã viết nháp ngày 07/12 — B đối chiếu lại)*

### 4.2 Ảnh hưởng của bản ghi trùng lặp: S1 so với S2 (B6)
- **Hình chèn:** `results/figures/b6_s1-vs-s2.png`, `results/figures/b6_s1-vs-s2-by-family.png`.
- **Bảng số liệu nguồn:** `results/metrics/b6_s1-vs-s2.csv` (22 dòng: 7 mô hình A6 + 4 mô hình B5 × 2 bộ).
- **Ý chính cần viết:**
  - Trên **UNSW**, toàn bộ 7 mô hình có giám sát sụt `0,10–0,16` điểm Macro-F1 từ S1 → S2 (`xgb`: `0,6954 → 0,5942`, `rf`: `0,6934 → 0,5651`); mô hình không giám sát `ocsvm` tụt **59,24 điểm % DR** (`77,09% → 17,85%`).
  - Trên **CIC-2018**, vì `class_weight="balanced"` kết hợp trùng lặp `Benign` DNS khiến bộ phân loại S1 báo nhầm mạnh (`xgb` S1 FPR = 31,0%), nên sang S2 FPR giảm xuống `11,5%` và Macro-F1 tăng `0,6428 → 0,7296`; trong khi đó 4 bộ B5 tăng mạnh `PR-AUC` (`iforest` `0,6986 → 0,8108`) nhờ tập `Benign` sạch trùng lặp.

### 4.3 Kết quả 4 bộ phát hiện bất thường và Hệ lai trên S1/S2 (B5, B7)
- **Hình chèn:** `results/figures/b5_detectors-s2.png`, `results/figures/b5_alert-rate-by-family.png`, `results/figures/b5_score-by-family.png`, `results/figures/b7_hybrid-vs-clf.png`.
- **Bảng số liệu nguồn:** `results/metrics/b5_anomaly-s1-s2.csv`, `results/metrics/b7_hybrid-s1-s2.csv`.
- **Ý chính cần viết:**
  - Cả 4 mô hình B5 giữ vững `FPR ≈ 1,0%` (`0,96%–1,05%`) ở S1 lẫn S2.
  - Khả năng phát hiện phân hoá theo họ tấn công (`bruteforce` CIC đạt `85,21%`, `bot-backdoor` UNSW đạt `72,88%`, `recon` UNSW đạt `56,92%`, nhưng `other`/*Infilteration* CIC chỉ `1,08%` vì chồng lấn hoàn toàn với Benign).
  - Khi ghép hệ lai trên S1/S2 (B7), `DR` tăng nhẹ (`99,84% → 99,89%` ở UNSW S2, `97,73% → 97,76%` ở CIC S2) và `FPR` chỉ tăng đúng `+0,77%` đến `+0,95%`.

---
*(Các mục **4.4 Kết quả S3 & S4**, **5.x Confusion Matrix & Dịch chuyển phân phối**, **6.x Conformal & B13** sẽ được điền tiếp ngay sau các mốc B8–B13.)*
