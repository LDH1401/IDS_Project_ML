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
  - Số liệu từ 19/12: bộ phân loại không xử lý mất cân bằng (`DEFAULT_IMBALANCE = "none"`, A7).
  - Trên **UNSW**, toàn bộ 7 mô hình có giám sát sụt `0,10–0,16` điểm Macro-F1 từ S1 → S2 (`xgb`: `0,7018 → 0,5814`, `rf`: `0,6994 → 0,5703`); mô hình không giám sát `ocsvm` tụt **59,24 điểm % DR** (`77,09% → 17,85%`).
  - Trên **CIC-2018**, mức giảm nhỏ hơn: 6/7 bộ phân loại giảm `0,002–0,053` (`xgb` `0,7916 → 0,7689`), riêng `nb` tăng. Bản trọng số lớp từng cho S1 thấp hơn S2 (`xgb` S1 FPR = 31,0%) vì Benign DNS giống hệt Infilteration bị nhân bản; không trọng số lớp thì FPR của `xgb` chỉ `0,02%` (S1) và `0,15%` (S2). 4 bộ B5 tăng `PR-AUC` (`iforest` `0,6986 → 0,8108`) nhờ tập `Benign` sạch trùng lặp.

### 4.3 Kết quả 4 bộ phát hiện bất thường và Hệ lai trên S1/S2 (B5, B7)
- **Hình chèn:** `results/figures/b5_detectors-s2.png`, `results/figures/b5_alert-rate-by-family.png`, `results/figures/b5_score-by-family.png`, `results/figures/b7_hybrid-vs-clf.png`.
- **Bảng số liệu nguồn:** `results/metrics/b5_anomaly-s1-s2.csv`, `results/metrics/b7_hybrid-s1-s2.csv`.
- **Ý chính cần viết:**
  - Cả 4 mô hình B5 giữ vững `FPR ≈ 1,0%` (`0,96%–1,05%`) ở S1 lẫn S2.
  - Khả năng phát hiện phân hoá theo họ tấn công (`bruteforce` CIC đạt `85,21%`, `bot-backdoor` UNSW đạt `72,88%`, `recon` UNSW đạt `56,92%`, nhưng `other`/*Infilteration* CIC chỉ `1,08%` vì chồng lấn hoàn toàn với Benign).
  - Khi ghép hệ lai trên S1/S2 (B7), `DR` tăng nhẹ (`94,40% → 95,60%` ở UNSW S2, `94,22% → 94,26%` ở CIC S2) và `FPR` tăng `0,86–0,96` điểm % (UNSW S2 `0,49% → 1,35%`, CIC S2 `0,15% → 1,10%`): phần lớn báo động giả của hệ lai đến từ Tầng 1.

### 4.4 Kịch bản S3 (Zero-day) và S4 (Cross-dataset) (B8)
- **Hình chèn:** `results/figures/b8_s3-zeroday.png`, `results/figures/b8_s4-cross-dataset.png`.
- **Bảng số liệu nguồn:** `results/metrics/b8_s3-zeroday.csv` (72 dòng: 12 mô hình × 6 kịch bản S3), `results/metrics/b8_s4-cross-dataset.csv` (24 dòng: 12 mô hình × 2 chiều S4).
- **Ý chính cần viết:**
  - **Ở S3 (Zero-day hold-out):** Khi ẩn họ tấn công hoàn toàn mới (`cic2018 S3-bruteforce`), `xgb` chỉ bắt được **`0,89%`**, nhưng hệ lai `hybrid` nâng **`DR_zeroday` lên `85,73%`** (FPR `0,21% → 1,16%`). Ở `cic2018 S3-dos`, `hybrid` nâng DR từ **`31,66% → 48,55%`**; ở `unsw S3-exploit-web`, nâng **`44,33% → 53,46%`**. Với `cic2018 S3-other` (*Infilteration*), vì hành vi trùng `Benign`, cả `xgb` (`0,15%`) lẫn Tầng 1 và hệ lai (`1,21%`) gần như không bắt được. So với bản trọng số lớp, `xgb` bắt ít zero-day hơn nhưng báo nhầm ít hơn hẳn (`cic2018 S3-bruteforce` FPR `12,39% → 0,21%`).
  - **Ở S4 (Cross-dataset):** Cả 7 bộ phân loại có giám sát đều sụp đổ (`xgb` DR chỉ **`6,64%`** chiều UNSW → CIC và **`1,15%`** chiều CIC → UNSW; `rf` **`1,95%`** và **`0,02%`**). Đồng thời Tầng 1 mất kiểm soát Conformal (`iforest` FPR **`11,57%` / `42,90%`**, `ocsvm` **`72,32%` / `69,38%`**, `kmeans` **`71,00%` / `50,14%`**).

---

## Chương 5 · Phân tích sai sót & Dịch chuyển phân phối

### 5.1 Ma trận nhầm lẫn trên S2, S3 và S4 (B9)
- **Hình chèn:** `results/figures/b9_confusion-s2.png`, `results/figures/b9_confusion-s3-s4.png`.
- **Bảng số liệu nguồn:** `results/metrics/b9_top-confusions.csv` (28 cặp nhầm lẫn nổi bật `support >= 50`).
- **Ý chính cần viết:**
  - **S2 (`xgb`):** Trên CIC-2018, cặp lỗi lớn nhất là `other -> benign` (**990 flow, 71,07%** Infilteration) và `exploit-web -> dos` (**578 flow, 87,31%**); `benign -> other` chỉ còn **73 flow** (bản trọng số lớp: 5.540 flow). Trên UNSW, nhầm lẫn tập trung ở `benign -> exploit-web` (**919 flow**), `dos -> exploit-web` (**523 flow, 45,72%**), `exploit-web -> benign` (**441 flow**), `recon -> benign` (**130 flow, 29,02%**) và `bot-backdoor -> recon` (**84 flow**).
  - **S3 (`cic2018 S3-bruteforce`):** `xgb` để lọt **`1.674 / 1.689` flow (`99,11%`)** vào cột `benign`; `hybrid` chuyển **`1.433` flow (`84,84%`)** sang cột cảnh báo `unknown`.
  - **S4 (`xgb`):** **`93,36%`** tấn công CIC (`53.540` flow) và **`98,85%`** tấn công UNSW (`39.837` flow) bị phân loại nhầm thành `benign`.

### 5.2 Phân tích Dịch chuyển phân phối giữa UNSW và CIC-2018 (B10)
- **Hình chèn:** `results/figures/b10_adv-importance.png`, `results/figures/b10_ks-top-features.png`, `results/figures/b10_feature-shift-overlay.png`.
- **Bảng số liệu nguồn:** `results/metrics/b10_adv-validation.csv`, `results/metrics/b10_ks-table.csv`.
- **Ý chính cần viết:**
  - Chỉ dùng riêng traffic `Benign` (đã khử trùng lặp) của 2 mạng, **Adversarial Validation** (Random Forest, 5-fold CV) đạt **`ROC-AUC = 0,999999`**, chứng minh hai mạng tách biệt gần như hoàn toàn về phân phối nền.
  - Kiểm định **Kolmogorov–Smirnov** cho thấy **24 / 39 đặc trưng** có `KS ≥ 0,50` (`p ≈ 0`). Các đặc trưng dịch chuyển mạnh nhất gồm cả nhóm **shortcut môi trường** (`L4_DST_PORT` `KS=0,8479`, `MIN_TTL` `0,7432`, `MAX_TTL` `0,7429`) và nhóm **cấu trúc gói/TCP của phòng lab** (`RETRANSMITTED_OUT_PKTS` `0,8423`, `RETRANSMITTED_IN_BYTES` `0,8223`, `RETRANSMITTED_OUT_BYTES` `0,8188`, `MIN_IP_PKT_LEN` `0,7435`).
  - Hệ quả kép: các mô hình cây mất hiệu lực khi đổi mạng (`S4`) và tập hiệu chuẩn `cal` của mạng nguồn không còn đại diện cho `Benign` mạng đích, làm Conformal Anomaly Detection mất bảo đảm `FPR ≤ α`. *(Ghi chú: Đối chiếu với top đặc trưng SHAP của A9 sẽ bổ sung sau khi A9 merge.)*

---

## Chương 6 · Conformal Anomaly Detection, Độ bền đối kháng & So sánh kiến trúc hệ lai

### 6.1 Kiểm chứng bảo đảm `FPR ≤ α` của Conformal trên S1/S2 và sự phá vỡ ở S4 (B11)
- **Hình chèn:** `results/figures/b11_conformal-fpr-s1-s2.png`, `results/figures/b11_conformal-s4-breakdown.png`.
- **Bảng số liệu nguồn:** `results/metrics/b11_conformal-s1-s2.csv` (80 dòng), `results/metrics/b11_conformal-s4.csv` (40 dòng).
- **Ý chính cần viết:**
  - Khi kiểm tra trên 5 mức ngưỡng $\alpha \in \{0,005; 0,01; 0,02; 0,05; 0,10\}$ ở S1 và S2, toàn bộ 4 bộ phát hiện bất thường (`iforest`, `ocsvm`, `lof`, `kmeans`) đều có `actual_fpr` bám sát đường $y = \alpha$ (tại $\alpha = 0,01$ trên S2 đạt **`0,99%–1,05%`** ở UNSW và **`0,96%–1,04%`** ở CIC-2018).
  - Ngược lại, ở S4 (`b11_conformal-s4.csv`), do giả định hoán vị bị phá vỡ vì dịch chuyển phân phối, ở $\alpha = 0,01$: chiều `unsw → cic2018` làm `iforest` tăng FPR lên **`11,57%`** (`11,6x`), `kmeans` **`71,00%`** (`71x`), `ocsvm` **`72,32%`**, `lof` **`79,05%`**; chiều `cic2018 → unsw` đẩy `iforest` lên **`42,90%`** (`42,9x`), `kmeans` **`50,14%`**, `ocsvm` **`69,38%`**. Điều này chứng minh phải hiệu chuẩn lại Conformal trên chính traffic Benign tại mạng triển khai.

### 6.2 Đánh giá đối kháng mức 2 (B12 — *(chờ A12)*)
- *(Điền sau khi nhận bộ flow đối kháng từ nhiệm vụ A12 của Thành viên A để chạy kiểm tra trong `B05_conformal.ipynb` mục 3.)*

### 6.3 So sánh hai thứ tự kết hợp Hệ lai: Phân loại trước vs Lọc bất thường trước (B13)
- **Hình chèn:** `results/figures/b13_order-comparison.png`.
- **Bảng số liệu nguồn:** `results/metrics/b13_order-comparison.csv` (24 dòng: 3 kiến trúc × 8 kịch bản S2 & S3).
- **Ý chính cần viết:**
  - Kiến trúc `filter_first` (`combine_filter_first`) đặt Tầng 1 lên trước làm nút cổ chai, đánh rơi toàn bộ các tấn công đã biết có điểm bất thường dưới ngưỡng $\alpha = 0,01$: `DR` trên S2 tụt từ **`95,60% → 22,29%`** (UNSW) và **`94,26% → 16,94%`** (CIC-2018); `Macro-F1` sụt mạnh (`0,5807 → 0,3094` và `0,7682 → 0,3625`).
  - Kiến trúc **`classify_first` (`combine`)** kết hợp theo phép hợp cảnh báo, vừa bảo toàn toàn bộ `DR` tấn công đã biết vừa cứu zero-day (`cic2018 S3-bruteforce`: `85,73%` so với `84,84%` của `filter_first`; `cic2018 S3-dos`: `48,55%` so với `16,90%`).

### 6.4 Mở rộng: Autoencoder (PyTorch) so với Isolation Forest (B14)
- **Hình chèn:** `results/figures/b14_ae-vs-iforest-s1-s4.png`, `results/figures/b14_alert-rate-by-family.png`, `results/figures/b14_hybrid-s3-zeroday.png`, `results/figures/b14_loss-and-conformal.png`.
- **Bảng số liệu nguồn:** `results/metrics/b14_ae-vs-iforest.csv`, `b14_alert-rate-by-family.csv`, `b14_hybrid-ae-vs-iforest.csv`, `b14_conformal-sweep.csv`, `b14_loss-curves.csv`.
- **Ý chính cần viết:**
  - Xây dựng `AutoencoderDetector` (`64→32→16→32→64`, `LayerNorm`, `Dropout(0.1)`, `AdamW`, early stopping trên 10% nội bộ `Benign` train), chấm điểm bằng `MSE` tái tạo kết hợp Conformal p-value. Mô hình chưa hội tụ: tối đa 20 epoch, epoch tốt nhất luôn là 19 hoặc 20 nên early stopping chưa kích hoạt lần nào.
  - **Trong cùng mạng (S1/S2):** Autoencoder vượt xa `iforest` về cả DR, PR-AUC và tốc độ suy luận: UNSW S1 **`84,36%` vs `32,29%`** (`PR-AUC 0,7889` vs `0,4253`), UNSW S2 **`57,34%` vs `22,29%`**, CIC-2018 S1 **`53,49%` vs `22,40%`**, CIC-2018 S2 **`40,90%` vs `16,94%`**; thời gian `predict` nhanh hơn `3,0×–6,6×` (đổi lại `fit` trên CPU chậm hơn `7,2×–18,5×`).
  - **Hệ lai 2 tầng trên S3 Zero-day:** Thay `iforest` bằng `autoencoder` nâng mạnh DR ở `unsw S3-exploit-web` (**`53,46% → 76,26%`**, `+22,80` điểm %) và `cic2018 S3-dos` (**`48,55% → 72,81%`**, `+24,26` điểm %), FPR còn thấp hơn chút (`1,07%` / `1,14%` so với `1,09%` / `1,19%`). Riêng `unsw S3-recon`, `iforest` đơn lẻ nhỉnh hơn (`59,26%` vs `41,81%`), còn `cic2018 S3-other` (*Infilteration*) vẫn là điểm mù của NetFlow (`1,21%` vs `2,67%`).
  - **Đánh đổi S4:** Do bám sát manifold `Benign` mạng nguồn, Autoencoder làm Conformal vỡ nặng hơn hẳn `iforest` trên S4 (`FPR = 98,82%` UNSW→CIC và `95,82%` CIC→UNSW so với `11,57%` / `42,90%`).

---

## Checklist đầu việc còn chờ Thành viên A để chốt đồ án (B15, B16)
- [x] **B12:** Nhận flow đối kháng từ A12 để chạy mục 3 `B05_conformal.ipynb` + sinh `b12_*.png` (19/12: `b12_recapture.csv`, `b12_recapture.png`; threat `stack`: Isolation Forest chỉ bắt lại 3,9% / 11,6% flow đã né XGBoost).
- [x] **Đối chiếu A9 SHAP:** Liên kết top đặc trưng SHAP của A9 với bảng KS/Adv ở cuối `B04_shift_analysis.ipynb` (19/12, mục 3 và ý 4: 83,8% / 65,4% tổng |SHAP| ở S1 nằm trên các cột KS ≥ 0,5).
- [x] **B14:** Autoencoder (PyTorch) so với Isolation Forest trên S1–S4 (`B06_autoencoder.ipynb`, `b14_*.csv`, `b14_*.png`, `docs/B14_autoencoder.md`).
- [x] **B15:** Ghép kết quả A + B vào bảng tổng hợp toàn hệ thống, hình `b15_*.png` (19/12: `make report` → `b15_main-table.csv`, `b15_dr-fpr.csv`, `b15_s1-s4-drop.png`; notebook `C01_results_summary` mục 1–3).
- [ ] **B16:** Viết hoàn chỉnh Google Docs và slide thuyết trình.
