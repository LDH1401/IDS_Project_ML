# Ghi chú quan trọng cho Slide (Thành viên B)

> Tài liệu này được cập nhật tăng dần sau từng mốc B5 → B13 để giữ lại những con số “đắt” nhất, bẫy cần tránh và thông điệp chính cho **6 slide của B** (Slide 3, 6, 7, 8, 10, 13) + 4 slide chung (1, 2, 14, 15).

---

## Slide 2 (Chung) & Slide 3 (B · Dữ liệu và lý do chọn 2 bộ NetFlow chuẩn hoá)
- **Con số gây ấn tượng ngay lập tức:**
  - Bộ gốc rất lớn & lệch cực mạnh: `NF-UNSW-NB15-v2` (2,39 triệu flow, chỉ 3,98% tấn công) và `NF-CSE-CIC-IDS2018-v2` (18,89 triệu flow → subsample phân tầng còn 1 triệu flow, giữ 100% các lớp hiếm như SQL Injection 432 flow).
  - **Phát hiện C1 (`DNS_QUERY_ID`):** Chỉ một mã truy vấn DNS ngẫu nhiên làm S2 trước đó bị lọt trùng! Khi bỏ `DNS_QUERY_ID` (còn **39 đặc trưng**), tỉ lệ trùng lặp thật lộ ra: **UNSW 69,38%**, **CIC-2018 gốc 89,23%** (trên mẫu 77,44%).
  - **Điểm đắt để chuyển ý sang S1/S2 & S4:** Cả 2 bộ dùng chung 100% schema 39 cột NetFlow v2 (nên chạy được S4), nhưng **ngay cả traffic Benign của 2 mạng cũng khác hẳn nhau** (98% Benign UNSW có TTL=31; Benign CIC chủ yếu TTL=0 hoặc 128) + `FLOW_DURATION_MILLISECONDS` bị lỗi tràn số 32-bit (~4,29 triệu ms).

## Nhắc nhở chung khi vẽ & nói về B5 (tầng không giám sát)
- **Đừng để người nghe hiểu nhầm “Unsupervised yếu hơn Supervised”:**
  - Khi đứng một mình ở ngưỡng cực gắt `FPR = 1%`, `iforest` chỉ đạt DR **22,3% (UNSW)** và **16,9% (CIC)** — nhưng **PR-AUC của `iforest` trên CIC đạt tới `0,8108`** và bắt riêng **`bruteforce` tới `85,21%`**!
  - Lý do DR tổng thấp là vì tập test CIC S2 bị áp đảo bởi `dos` (14.607 flow) và `other` (*Infilteration*, 1.393 flow giống hệt Benign).
  - Thông điệp slide: *Tầng 1 không sinh ra để thay thế Tầng 2, mà để **cứu những ca zero-day mà Tầng 2 bỏ sót** với chi phí báo động giả thêm tối đa 1%.*
- **Điểm nhấn B6 (S1 vs S2):**
  - Trên UNSW, bỏ trùng lặp làm **toàn bộ 7 mô hình có giám sát giảm 0,10–0,16 Macro-F1** (`xgb`: `0,702 → 0,581`), và **`ocsvm` giảm 59,2 điểm % DR** (`77,1% → 17,9%`).
  - Hình nên đưa lên slide/báo cáo: `results/figures/b6_s1-vs-s2.png` và `b6_s1-vs-s2-by-family.png`.

## Lưu ý cho phần Hệ lai 2 tầng (B7 — nền cho Slide 4 & Slide 8)
- **Con số để giải thích cơ chế đánh đổi (cập nhật 19/12, `xgb` không trọng số lớp theo A7):** Trên S1/S2, ghép thêm `iforest` + Conformal (`α = 0,01`) vào sau `xgb` luôn giữ `DR(hybrid) >= DR(xgb)` và làm **FPR tăng thêm `0,86` đến `0,96` điểm %** (đúng mức `α` trên các flow `xgb` cho là Benign).
- **Nếu bị hỏi FPR hệ lai:** `xgb` tự nó báo nhầm rất ít (`0,49%` ở UNSW S2, `0,15%` ở CIC S2), nên FPR hệ lai (`1,35%`, `1,10%`) chủ yếu là phần `≈ 1%` của Tầng 1. Ở S1/S2 Tầng 1 bắt thêm rất ít (145 và 6 flow tấn công ở S2); giá trị của nó nằm ở S3.
- Hình tham khảo: `results/figures/b7_hybrid-vs-clf.png`.

## Slide 6 (B · S1 vs S2 & Ảnh hưởng trùng lặp — B6)
- **Thông điệp chốt hạ:** “Đừng tin điểm F1 đẹp ở S1 khi chưa khử trùng lặp (C1: 69,38% trùng ở UNSW, 77,44% trên mẫu CIC).”
- **Con số đối xứng:** UNSW giảm đều cả 7 supervised (`xgb`: `0,695 → 0,594`) và `ocsvm` sụt `59,2` điểm % DR (`77,1% → 17,9%`). CIC-2018 khử trùng giúp `iforest` tăng mạnh `PR-AUC` từ `0,699 → 0,811`.
- **Hình đẹp:** `results/figures/b6_s1-vs-s2.png` (2 panel ngang rất dễ nhìn).

## Slide 7 (B · Kịch bản S3 Zero-day & Ma trận nhầm lẫn — B8, B9)
- **Ca trình diễn đắt giá nhất của cả đồ án (`cic2018 S3-bruteforce`):**
  - `XGBoost` đứng một mình bỏ lọt **99,11%** (`DR = 0,89%`).
  - `Hybrid 2 tầng` kéo **84,84%** từ ô `benign` sang ô `unknown` → **DR nhảy lên `85,73%`**, FPR `0,21% → 1,16%`.
- **Insight để trả lời phản biện (`S3-other`):** *Infilteration* trùng đặc trưng với `Benign` (không thể tách bằng NetFlow thuần), nên `xgb` chỉ bắt `0,15%`, Tầng 1 và hệ lai `1,21%`.
- **Đánh đổi của trọng số lớp:** bản `class_weight` bắt nhiều zero-day hơn (`cic2018 S3-dos` `65,1%` so với `31,7%`) nhưng báo nhầm Benign tới `12,4%`; bản `none` (mặc định từ A7) gần như không báo nhầm, hệ lai bù lại một phần (`48,6%`).
- **Hình khuyên dùng:** `results/figures/b8_s3-zeroday.png` và `results/figures/b9_confusion-s3-s4.png` (panel `xgb` vs `hybrid` trên `S3-bruteforce` nhìn phát hiểu ngay).

## Slide 8 (B · Hệ lai 2 tầng & Cú sốc S4 Cross-dataset — B7, B8)
- **Sơ đồ 2 tầng rõ ràng:** Flow → Tầng 2 (`XGBoost`, đặt tên họ đã biết) → nếu gán `Benign` mới sang Tầng 1 (`Isolation Forest` + Conformal $\alpha=0,01$) → cảnh báo `unknown`.
- **Chuyển tiếp sang Slide 10 (S4 Cross-dataset):** Khi đổi sang mạng khác (S4), **cả hai tầng đều gãy**: `xgb` DR tụt còn `6,64%` (UNSW→CIC) và `1,15%` (CIC→UNSW); còn Conformal Tầng 1 vỡ cam kết FPR (`iforest` `11,6% / 42,9%`, `ocsvm` `72,3% / 69,4%`).
- **Hình khuyên dùng:** `results/figures/b8_s4-cross-dataset.png`.

## Slide 10 (B · Vì sao S4 thất bại? Phân tích Dịch chuyển phân phối — B10)
- **Con số giật gân mở màn slide:** “Ngay cả chỉ xét lưu lượng **bình thường (`Benign`)** trên cùng 39 cột NetFlow, mô hình Random Forest phân biệt UNSW với CIC-2018 đạt **`ROC-AUC = 0,999999`** (gần 1,00 tuyệt đối)!”
- **Ba nhóm thủ phạm lộ diện ngay trên biểu đồ:**
  1. `L4_DST_PORT` (**`KS = 0,848`**, `#1` quan trọng nhất).
  2. Nhóm truyền lại TCP (`RETRANSMITTED_*`: **`KS = 0,819–0,842`**).
  3. Nhóm `TTL` (`MIN_TTL` / `MAX_TTL`: **`KS = 0,743`** — UNSW cố định `TTL=31` còn CIC ở `0/128`).
- **Tổng số cột lệch nặng:** **24 / 39 đặc trưng** có `KS ≥ 0,50`.
- **Hình nên đưa lên slide:** `results/figures/b10_ks-top-features.png` (tô đỏ sẵn nhóm shortcut!) và `results/figures/b10_feature-shift-overlay.png` (6 đường ECDF tách đôi rõ mồn một).

## Slide 13 (B · Conformal kiểm soát báo động giả & So sánh thứ tự lọc — B11, B13)
- **Định lý thực nghiệm rất đẹp (`b11_conformal-fpr-s1-s2.png`):**
  - Quét $\alpha$ từ `0,5% → 10%` trên cả S1 & S2 và cả 4 mô hình: **`actual_fpr` bám sát đường lý thuyết $y = \alpha$** (ví dụ $\alpha = 1\%$ ra đúng `0,96%–1,05%`).
  - Nhưng ở S4 (`b11_conformal-s4-breakdown.png`), `iforest` nhảy lên **`11,6% / 42,9%`**, `ocsvm` **`72,3% / 69,4%`**, `lof` tới **`79,0%`** — minh hoạ sống động hậu quả của dịch chuyển phân phối (`AUC = 0,999999`).
- **Chốt hạ kiến trúc hệ lai từ B13 (`b13_order-comparison.png`):**
  - Nếu xếp ngược **Lọc bất thường trước (`filter_first`)**, `DR` tổng sụp từ **`95,60% → 22,29%`** (UNSW S2) và **`94,26% → 16,94%`** (CIC S2)! Vậy **phải Phân loại trước (`combine`)**.
- **B12, đối kháng mức 2 (`b12_recapture.png`; ghép với slide đối kháng của A nếu thiếu chỗ):** 1.000 flow tấn công mà XGBoost vốn bắt đúng, bị sửa TTL ban đầu và cửa sổ TCP (threat `stack`): XGBoost bị né ở **`100%`** (UNSW) và **`91,7%`** (CIC-2018). `Isolation Forest` chỉ bắt lại **`3,9%`** và **`11,6%`** số flow đã né (trước khi bị sửa, nó báo động `21,4%` số flow đó ở UNSW) → Recall của hệ lai trên mẫu chỉ **`3,9%`** và **`18,9%`**. Thông điệp: tầng bất thường **không** phải lớp phòng vệ đối kháng.

## Slide 14 & Slide 15 (Chung · Tổng hợp kết quả, hạn chế & Hướng phát triển)
- **4 thông điệp tổng kết có số liệu cụ thể của B:**
  1. Dữ liệu sạch trùng lặp + bỏ `DNS_QUERY_ID` (C1) là bắt buộc để không ảo tưởng điểm cao ở S1.
  2. Hệ lai **Phân loại trước (`XGBoost`) → Bất thường sau (`Isolation Forest` + Conformal $\alpha=1\%$)** giữ nguyên DR tấn công đã biết (`≥ 94,3%` ở S2), cứu `S3-bruteforce` từ **`0,89% → 85,73%`** với khoảng `+1` điểm % FPR.
  3. **Điểm mù tự nhiên của NetFlow:** Tấn công giả dạng Benign như *Infilteration* (`S3-other`) chỉ bắt được `1,21%` dù dùng Supervised hay Unsupervised → cần kết hợp đặc trưng chuỗi thời gian / payload.
  4. **Chuyển mạng (S4) là bài toán dịch chuyển phân phối (`AUC ≈ 1,0`):** Cần hiệu chuẩn Conformal lại trực tiếp trên tập `cal` Benign tại chính mạng đích thay vì bê nguyên ngưỡng từ mạng phòng lab.
  5. **Đối kháng (B12):** sửa TTL và cửa sổ TCP để né XGBoost cũng làm flow trông bình thường hơn với `Isolation Forest`, nên hệ lai chỉ còn Recall `3,9%` (UNSW) và `18,9%` (CIC-2018) trên mẫu.
- **Hình và bảng tổng hợp (B15, `make report`, notebook `C01_results_summary`):** `results/figures/b15_s1-s4-drop.png` (Detection Rate và FPR theo S1 → S4, tô màu XGBoost, Isolation Forest, hệ lai); bảng macro-F1 `b15_main-table.csv` và Detection Rate/FPR `b15_dr-fpr.csv`. Khi trình bày: macro-F1 ở S3 của bộ phân loại và hệ lai bị chặn khoảng `0,5` (không thể gọi đúng tên họ chưa từng thấy) → so S3 bằng Detection Rate.

## B14 (Mở rộng / Phụ lục / Phản biện · Autoencoder PyTorch vs Isolation Forest)
- **Con số ấn tượng nhất để nhấn mạnh trong Q&A hoặc slide phụ lục:**
  - Trong cùng mạng (`FPR ≈ 1%`), Autoencoder **thắng áp đảo** Isolation Forest: **UNSW S1 `85,09%` vs `32,29%`**, **UNSW S2 `63,42%` vs `22,29%`**, **CIC S2 `50,74%` vs `16,94%`**; khi ghép hệ lai trên zero-day, `unsw S3-exploit-web` nhảy **`53,46% → 80,80%`**, `cic2018 S3-dos` nhảy **`48,55% → 85,58%`** (thậm chí `predict` nhanh hơn `3,1×–6,4×`!).
  - **Nghịch lý đắt giá ở S4:** Học càng sát manifold `Benign` mạng nguồn thì sang mạng mới càng vỡ nặng — **FPR của Autoencoder nổ lên `99,23%` / `99,17%`** (tệ hơn hẳn `iforest` `11,57%` / `42,90%`).
  - **Nếu bị hỏi về độ chắc của số:** Autoencoder được train tới khi early stopping tự dừng, không bị chặn cứng như bản 20 epoch ban đầu: mọi lần train dừng ở epoch 38–141 (epoch tốt nhất 34–137, giới hạn 200). Từ 20 epoch tới khi dừng, DR tăng nhưng kết luận so với Isolation Forest không đổi.
- **Hình nên dùng:** `results/figures/b14_ae-vs-iforest-s1-s4.png`, `b14_hybrid-s3-zeroday.png`, `b14_loss-and-conformal.png`.
