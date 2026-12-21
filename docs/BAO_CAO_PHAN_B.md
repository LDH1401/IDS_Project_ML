# Tài liệu Hướng dẫn Viết Báo cáo Phần B (`BAO_CAO_PHAN_B`)

> **Mục tiêu:** Tổng hợp toàn bộ nội dung **Thành viên B** (gồm **B1–B15** đã hoàn thành và phần đóng góp chung **C2, C4**) theo đúng khung chương của [Google Docs báo cáo](https://docs.google.com/document/d/1PWkizUIBAZn_pZc29BnB8rvbn9BH37Zu/edit) và [PhanCong.md](PhanCong.md), được **cắt gọn hợp lý (~10–12 trang)** để báo cáo súc tích, không lặp lại phần Thành viên A đã viết.
> **Lưu ý số liệu:** Mọi con số dưới đây đều là **bản đồng bộ cuối cùng** dùng bộ phân loại mặc định **`none` (không xử lý mất cân bằng, sau A7)** — **không** lấy số từ bản `class_weight` cũ. Số B14 là bản chạy lại ngày 21/12 trên cùng máy với các kết quả khác; XGBoost của hệ lai lấy từ dự đoán đã lưu của `make classify`, nên `hybrid_iforest` trùng đúng số B7/B8.
> **Cập nhật 21/12 · khớp khung báo cáo:** số mục, bảng và hình dưới đây theo đúng mục lục hiện có của file báo cáo. Khung đã có sẵn **Bảng 4.1, 4.3, 4.4, 5.2, 6.3** và **Hình 4.2, 5.1** cho phần của B. Chú thích bảng, hình trong báo cáo được **đánh số tay** (không có trường tự đánh số): chèn thêm bảng hoặc hình vào giữa một chương thì phải tự đánh lại số các bảng, hình phía sau và mọi chỗ nhắc tới chúng.

---

## 0. Bản đồ phân bổ dung lượng & Quy tắc giữ báo cáo không quá dài

| Mục trong báo cáo | Nội dung B viết | Dung lượng gợi ý | Bảng / Hình trong khung |
|---|---|---:|---|
| **2.2** Lý do chọn hai bộ dữ liệu *(C2)* | Rà soát số liệu sau C1 + lý do chọn 2 bộ NetFlow v2 | **~0,5 trang** | *(dùng lại hình sẵn có)* |
| **3.4** Bộ phát hiện bất thường · **3.5** Hệ lai | 4 bộ bất thường, công thức Conformal (B5, B11); hệ lai và lý do phân loại trước (B7, B13) | **~1,5–2 trang** | Bảng 3.2 *(đã có: quy tắc gộp)* |
| **4.2** Kết quả chính *(phần còn thiếu)* · **4.3** · **4.4** *(bổ sung)* · **4.5** · **4.6** | Bảng 4.1 cột S3, S4 và các dòng Tầng 1, hệ lai; Tầng 1 và hệ lai ở S2 (B5, B7); sụt giảm S1 → S4 (B15); trùng lặp với Tầng 1 (B6); S3, S4 (B8) | **~3,5–4 trang** | Bảng 4.1, Hình 4.2, Bảng 4.3, Bảng 4.4 |
| **5.1** Confusion matrix · **5.5** Dịch chuyển phân phối | B9; B10 + đối chiếu SHAP của A9 | **~2 trang** | Hình 5.1, Bảng 5.2 |
| **6.4** Conformal · **6.5** Đối kháng mức 2 · *(đề xuất)* **6.6** Autoencoder | B11, B12, B14 | **~2,5–3 trang** | Bảng 6.3 + 1 hình mới ở 6.5 |
| **7.1** Trả lời câu hỏi nghiên cứu *(C4)* | Phần của B trong Bảng 7.1 + hạn chế | **~0,5 trang** | Bảng 7.1 |
| **Tổng phần B** | | **~10–12 trang** | |

**Không viết vào các mục của A:** 4.1, phần bảy bộ phân loại ở 4.2 (Bảng 4.2, Hình 4.1), 5.2 SHAP, 5.3 loại bỏ lối tắt, 5.4 case study, 6.1 threat model, 6.2 tấn công lẩn tránh, 6.3 phòng vệ.

### 3 nguyên tắc vàng để báo cáo gọn và chuyên nghiệp
1. **Không dán cả bảng CSV gốc:** Ngoài các bảng đã có khung trong báo cáo, mỗi mục chỉ giữ bảng ngắn cho **3–4 mô hình đại diện** (`xgb`, `iforest`, `hybrid`, và `autoencoder` ở 6.6); các bảng dài (22–80 dòng) chỉ dẫn link repo/Phụ lục.
2. **Tách rõ hình thân bài và Phụ lục:** Ưu tiên các hình đã có chỗ trong khung (xem Mục 7 cuối file); hình thêm mới phải đánh số tay.
3. **Không diễn giải lại số của A:** Chỉ nối mạch từ A6/A7 (`xgb` mặc định `none`) và A9 (`SHAP`) sang phần đánh giá của B.

---

## 1. Chương 2 · Dữ liệu *(Review bản nháp A & bổ sung C2 ở mục 2.2 — ~0,5 trang)*

### Checklist rà soát nhanh khi đọc Chương 2 của A
- Đã cập nhật số liệu **sau C1 (bỏ `DNS_QUERY_ID`, còn 39 đặc trưng)**:
  - Tỉ lệ trùng lặp: UNSW **`69,38%`**; CIC-2018 **`89,23%`** trên file gốc (18,89M flow) / **`77,44%`** trên mẫu phân tầng 1 triệu flow.
  - Kích thước S2 sau khử trùng: UNSW (`train` 414.924 · `cal` 96.678 · `test` 219.258); CIC-2018 (`train` 134.105 · `cal` 23.491 · `test` 67.542).
  - Các hình EDA CIC-2018 đã có sẵn: `b2_class-distribution.png`, `b2_features-by-family.png`, `b2_correlation.png`, `b2_pca.png`, `b2_duplicates.png`, `b2_unsw-vs-cic.png`.

### 2.2 Đoạn mẫu ngắn gọn cho C2 (Lý do chọn 2 bộ dữ liệu NetFlow v2)
> Đề tài lựa chọn cặp dữ liệu **NF-UNSW-NB15-v2** và **NF-CSE-CIC-IDS2018-v2** (Sarhan et al., 2022) vì ba lý do: (1) cả hai đều được chuẩn hoá về **cùng 100% schema 39 đặc trưng NetFlow v2** (sau khi bỏ IP, cổng nguồn và `DNS_QUERY_ID`), cho phép huấn luyện trên mạng này và kiểm thử chéo trực tiếp trên mạng kia ở kịch bản S4 mà không cần tự suy diễn lại cột; (2) đại diện cho **hai môi trường mạng, thời điểm và tập tấn công khác hẳn nhau** (lab UNSW Canberra 2015 với 2,39M flow, chỉ 3,98% tấn công; mạng AWS CSE/CIC 2018 với 18,89M flow gốc, lấy mẫu phân tầng còn 1M flow giữ trọn lớp hiếm); và (3) thể hiện rõ các vấn đề thực tế của dữ liệu an ninh mạng như **mất cân bằng nặng**, **trùng lặp rất cao (69–89%)** và **sự tồn tại của các cột lối tắt (`TTL`, `L4_DST_PORT`, tràn số `FLOW_DURATION_MILLISECONDS`)**.

---

## 2. Chương 3 · Phương pháp *(Mục 3.4 & 3.5 — ~1,5–2 trang)*

### 3.4 Bộ phát hiện bất thường (tầng 1) & Ngưỡng Conformal (B5, B11)
- **Nguyên tắc chống rò rỉ dữ liệu:** Tầng 1 chỉ huấn luyện trên **80% flow `Benign`** của tập `train` (20% `Benign` còn lại tách thành tập hiệu chuẩn **`cal`**, không chạm tấn công hay `test`). Toàn bộ 4 mô hình dùng chung pipeline tiền xử lý nhánh `distance` (`log1p` cột độ lớn + `StandardScaler` + one-hot `PROTOCOL`, `L7_PROTO`) để tránh cột byte/gói lớn lấn át khoảng cách.
- **Tóm tắt 4 bộ phát hiện bất thường nền tảng (B5):**
  > ⚠ Báo cáo **đã có Bảng 3.2** (quy tắc gộp, mục 3.5). Nếu chèn bảng dưới vào 3.4 thì nó thành Bảng 3.2, các Bảng 3.2–3.6 hiện có lùi thành 3.3–3.7, và phải sửa mọi chỗ nhắc tới chúng (mục 3.5, các đoạn trong mục 3.6, ghi chú dưới Bảng 4.1, hướng dẫn mục 4.5). Cách gọn hơn: viết 4 bộ thành danh sách, không đánh số bảng.

| Mô hình | Nguyên lý phát hiện | Cấu hình chính (`src/models/anomaly.py`) | Lý do chọn / Tối ưu |
|---|---|---|---|
| **Isolation Forest (`iforest`)** | Cô lập điểm ngoại lai bằng cây chia ngẫu nhiên (điểm càng nông càng bất thường) | 200 cây, `max_samples=256` | Nhanh, ít phụ thuộc giả định khoảng cách; được chọn làm **Tầng 1 mặc định của hệ lai** |
| **One-Class SVM (`ocsvm`)** | Tìm siêu phẳng / bao lồi ôm trọn vùng `Benign` | `Nystroem(RBF, 300)` + `SGDOneClassSVM(nu=0,05)` | Xấp xỉ tuyến tính chạy được trên hàng trăm nghìn flow thay cho SVM bậc 2–3 |
| **LOF (`lof`)** | So mật độ cục bộ của điểm với $k$ láng giềng `Benign` | `n_neighbors=20`, `novelty=True`, fit 10.000 mẫu | Phát hiện tốt cụm thưa cục bộ; lấy mẫu xác định + chấm theo lô tránh tràn RAM |
| **K-Means (`kmeans`)** | Khoảng cách Euclid tới tâm cụm `Benign` gần nhất | $k = 8$ tâm cụm (`MiniBatchKMeans` khi $>20\text{k}$ dòng) | Đơn giản, diễn giải trực quan, chạy nhanh |

- **Quy ước chuẩn hoá điểm & Conformal p-value (B11):** Đổi dấu `score_samples` của `sklearn` để điểm bất thường $s(x)$ **càng cao càng đáng nghi**. Để so sánh công bằng giữa các thang điểm khác nhau và kiểm soát báo động giả cho đội SOC, đề tài áp dụng **Inductive Conformal Anomaly Detection** (báo cáo đã có sẵn công thức ở 3.4):
  $$p(x) = \frac{1 + \#\{s_i \in \text{cal} : s_i \ge s(x)\}}{n + 1}$$
  Cảnh báo khi $p(x) \le \alpha$ (mặc định $\alpha = 0{,}01$). Khi dữ liệu mới hoán vị được (*exchangeable*) với `cal`, xác suất báo nhầm `Benign` không vượt quá $\alpha$.

### 3.5 Hệ lai (B7, B13)
- **Thứ tự xử lý (Phân loại trước → Bất thường sau, `hybrid.combine`, đúng Bảng 3.2 của báo cáo):**
  1. Nếu Tầng 2 (`XGBoost`, mặc định `none`) đoán là họ tấn công $X \rightarrow$ **giữ nhãn $X$** (cảnh báo có tên).
  2. Nếu Tầng 2 đoán `Benign`, chuyển tiếp sang Tầng 1 (`Isolation Forest` + Conformal $\alpha = 0{,}01$): nếu $p(x) \le \alpha \rightarrow$ gắn nhãn **`unknown`** (nghi ngờ zero-day); ngược lại $\rightarrow$ **`benign`**.
- **Hai tính chất cốt lõi (mục 3.5 yêu cầu):**
  - Tầng 1 chỉ **bổ sung** cảnh báo, không bao giờ xoá cảnh báo của Tầng 2 ($\text{DR}_{\text{hybrid}} \ge \text{DR}_{\text{clf}}$). Nhãn `unknown` được tính là cảnh báo khi đo `DR`/`FPR`, nhưng không được coi là một lớp đúng khi tính `Macro-F1`.
  - $\text{FPR}_{\text{hybrid}} \le \text{FPR}_{\text{clf}} + \text{FPR}_{\text{tầng 1}}$, và $\text{FPR}_{\text{tầng 1}} \approx \alpha$ khi traffic `Benign` mới cùng phân phối với `cal`. Ở S2: UNSW `1,35%` ≤ `0,49%` + `0,99%`; CIC-2018 `1,10%` ≤ `0,15%` + `0,96%`. Ở S4 bảo đảm này mất vì FPR của Tầng 1 vượt xa α (mục 6.4).
- **Vì sao phân loại trước (B13, `b13_order-comparison.csv`; hình `b13_order-comparison.png` để Phụ lục):** Đặt Tầng 1 lên trước (`combine_filter_first`) biến Tầng 1 thành **nút cổ chai cứng** ($\text{DR}_{\text{filter\_first}} \le \text{DR}_{\text{anomaly}}$), làm rơi phần lớn tấn công mà bộ phân loại vốn bắt được: **UNSW S2 `95,60% → 22,29%`**, **CIC-2018 S2 `94,26% → 16,94%`**, **CIC-2018 `S3-dos` `48,55% → 16,90%`** (chỉ `cic2018 S3-bruteforce` gần bằng: `85,73%` vs `84,84%`). Một câu và một con số là đủ cho mục 3.5.

---

## 3. Chương 4 · Kết quả trên bốn kịch bản *(Mục 4.2–4.6 — ~3,5–4 trang)*

> **Khớp đánh số với khung báo cáo:** **Bảng 4.1** (macro-F1 mọi mô hình × 4 kịch bản) ở 4.2; **Bảng 4.2** và **Hình 4.1** (bảy bộ phân loại ở S2) là của A; **Hình 4.2** (`b15_s1-s4-drop.png`) ở 4.3; **Hình 4.3** (A, bảy bộ phân loại S1 vs S2) ở 4.4; **Bảng 4.3** (S3) ở 4.5; **Bảng 4.4** (S4) ở 4.6.

### 4.2 Kết quả chính — phần còn thiếu của Bảng 4.1 (B15) và Tầng 1, hệ lai ở S2 (B5, B7)
- **Bảng 4.1 — Macro-F1 của các mô hình trên bốn kịch bản** (nguồn `results/metrics/b15_main-table.csv`, notebook `C01_results_summary`; S3 là trung bình các họ bị giấu; S4 của một bộ là train trên bộ đó, test trên bộ kia):
  > ⚠ Cột S1, S2 của bảy bộ phân loại đang điền trong báo cáo là **số bản `class_weight` cũ** (ví dụ XGBoost UNSW S2 `0,594`, CIC-2018 S2 `0,730`). Thay bằng số dưới đây (báo A để cập nhật cả Bảng 4.2 và các đoạn của A đi kèm).

| Mô hình | UNSW S1 | UNSW S2 | UNSW S3 | UNSW S4 | CIC-2018 S1 | CIC-2018 S2 | CIC-2018 S3 | CIC-2018 S4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,541 | 0,382 | 0,490 | 0,441 | 0,747 | 0,744 | 0,465 | 0,494 |
| Naive Bayes | 0,359 | 0,197 | 0,446 | 0,504 | 0,520 | 0,602 | 0,358 | 0,607 |
| KNN | 0,643 | 0,511 | 0,492 | 0,426 | 0,775 | 0,758 | 0,447 | 0,476 |
| Decision Tree | 0,688 | 0,547 | 0,492 | 0,319 | 0,783 | 0,731 | 0,443 | 0,620 |
| SVM | 0,566 | 0,462 | 0,493 | 0,419 | 0,732 | 0,731 | 0,448 | 0,476 |
| Random Forest | 0,699 | 0,570 | 0,492 | 0,402 | 0,791 | 0,738 | 0,445 | 0,486 |
| XGBoost | 0,702 | 0,581 | 0,492 | 0,460 | 0,792 | 0,769 | 0,448 | 0,497 |
| Isolation Forest | 0,697 | 0,647 | 0,654 | 0,620 | 0,638 | 0,577 | 0,626 | 0,373 |
| One-Class SVM | 0,879 | 0,618 | 0,617 | 0,439 | 0,716 | 0,530 | 0,602 | 0,250 |
| LOF | 0,515 | 0,653 | 0,626 | 0,262 | 0,453 | 0,428 | 0,442 | 0,557 |
| K-Means | 0,751 | 0,652 | 0,644 | 0,444 | 0,517 | 0,508 | 0,593 | 0,350 |
| Hệ lai (XGBoost + Isolation Forest) | 0,701 | 0,581 | 0,491 | 0,578 | 0,791 | 0,768 | 0,456 | 0,373 |

  - **Ghi chú cần đặt dưới Bảng 4.1:** macro-F1 chỉ so được trong cùng một nhóm mô hình. Bộ phân loại và hệ lai chấm theo họ tấn công ở S1–S3 (ở S3 bị chặn quanh `0,5` vì không thể gọi đúng tên họ chưa từng thấy; nhãn `unknown` cũng tính là sai tên), nhị phân ở S4; bộ phát hiện bất thường luôn chấm nhị phân. So sánh giữa các nhóm dùng Detection Rate và FPR (Hình 4.2, `b15_dr-fpr.csv`).
- **4 bộ phát hiện bất thường ở S2 (B5):** Cả 4 mô hình đều giữ khít **`FPR ≈ 1%` (`0,96%–1,05%`)**, đạt DR tổng `17,85%–23,51%` (UNSW) và `0,34%–16,94%` (CIC-2018); PR-AUC cao nhất là `kmeans` (`0,560`, UNSW) và `iforest` (`0,811`, CIC-2018). DR tổng thấp do áp đảo của các họ lẫn với `Benign`, trong khi Tầng 1 bắt rất tốt các họ dị biệt như **`bruteforce` CIC (`85,21%`)**, **`bot-backdoor` UNSW (`72,88%`)**, **`recon` UNSW (`56,92%`)**. *(Khác hoàn toàn *Infilteration* CIC chỉ `1,08%`.)* Hình gợi ý: `b5_alert-rate-by-family.png` (hình mới, đánh số tay).
- **Hệ lai trên S2 (B7):** Ghép `xgb + iforest (α = 0,01)` tăng nhẹ DR (**UNSW `94,40% → 95,60%`**, **CIC `94,22% → 94,26%`**) với FPR tăng thêm `0,86–0,96` điểm % (**`0,49% → 1,35%`** UNSW; **`0,15% → 1,10%`** CIC) — phần lớn báo động giả đến từ Tầng 1.

### 4.3 Mức sụt giảm từ S1 đến S4 (B15)
- **Hình 4.2:** `results/figures/b15_s1-s4-drop.png`.
  > ⚠ Chú thích đang có trong báo cáo là *“Hình 4.2. Macro-F1 của các mô hình từ S1 đến S4”*, nhưng hình vẽ **Detection Rate và FPR**. Sửa thành: *“Hình 4.2. Detection Rate và FPR (trục log) của các mô hình từ S1 đến S4”*.
- **Bảng tổng hợp gọn 3 mô hình trụ cột (`b15_main-table.csv` & `b15_dr-fpr.csv`):**

| Bộ | Mô hình | `S1` (F1 · DR / FPR) | `S2` (F1 · DR / FPR) | `S3` *(TB)* (F1 · DR / FPR) | `S4` (F1 · DR / FPR) |
|---|---|---|---|---|---|
| **UNSW** | `xgb` | `0,702` · `97,79%` / `0,16%` | `0,581` · `94,40%` / `0,49%` | `0,492` · `71,71%` / `0,44%` | `0,460` · `6,64%` / `8,43%` |
| **UNSW** | `iforest` | `0,697` · `32,29%` / `1,00%` | `0,647` · `22,29%` / `0,99%` | `0,654` · `35,59%` / `0,99%` | `0,620` · `33,67%` / **`11,57%`** |
| **UNSW** | `hybrid` | `0,701` · `97,93%` / `1,12%` | `0,581` · `95,60%` / `1,35%` | `0,491` · **`75,63%`** / `1,30%` | `0,578` · `34,99%` / **`19,81%`** |
| **CIC-2018** | `xgb` | `0,792` · `96,05%` / `0,02%` | `0,769` · `94,22%` / `0,15%` | `0,448` · `10,90%` / `0,15%` | `0,497` · `1,15%` / `0,01%` |
| **CIC-2018** | `iforest` | `0,638` · `22,40%` / `0,96%` | `0,577` · `16,94%` / `0,96%` | `0,626` · `34,32%` / `0,96%` | `0,373` · `17,03%` / **`42,90%`** |
| **CIC-2018** | `hybrid` | `0,791` · `96,10%` / `0,98%` | `0,768` · `94,26%` / `1,10%` | `0,456` · **`45,16%`** / `1,10%` | `0,373` · `17,53%` / **`42,90%`** |

- **Trả lời ba câu hỏi của mục 4.3 (theo Detection Rate):**
  - **Giảm mạnh nhất ở bước nào:** UNSW ở **S3 → S4** (XGBoost `71,71% → 6,64%`, RF `73,78% → 1,95%`); CIC-2018 ở **S2 → S3** (XGBoost `94,22% → 10,90%`: zero-day của CIC gần như không bị gọi là tấn công).
  - **Mô hình giảm nhiều nhất:** Random Forest (`97,90% → 1,95%` UNSW, `96,14% → 0,02%` CIC-2018) và XGBoost (`97,79% → 6,64%`, `96,05% → 1,15%`). Ngoại lệ là Naive Bayes: DR ở S4 vẫn `96,39%` (UNSW → CIC) chỉ vì báo động gần như mọi thứ (FPR `65,33%`).
  - **Hệ lai có giảm ít hơn không:** Có — từ S1 đến S4 DR của hệ lai giảm `62,94` điểm % (UNSW) và `78,57` điểm % (CIC-2018), so với `91,15` và `94,90` của XGBoost; nhưng phần giữ lại ở S4 phải trả bằng FPR `19,81%` / `42,90%`.
- **Lưu ý trình bày quan trọng:** Ở `S3`, `Macro-F1` của bộ phân loại và hệ lai bị **chặn trần quanh `0,5`** vì không thể gọi đúng *tên* họ tấn công chưa từng thấy khi train — do đó **phải so sánh S3 bằng `Detection Rate`**, không dùng `Macro-F1`.

### 4.4 Ảnh hưởng của trùng lặp (S1 so với S2) — bổ sung Tầng 1 và hệ lai (B6)
- Báo cáo đã có đoạn và **Hình 4.3** cho bảy bộ phân loại. B chỉ **bổ sung** bộ phát hiện bất thường và hệ lai (`b6_s1-vs-s2.csv`, notebook `B03_scenarios_s3_s4` mục 1).
  > ⚠ Đoạn CIC-2018 đang có trong báo cáo (*“kết quả lại ngược chiều… XGBoost 0,643 so với 0,730”*) là số bản `class_weight`. Với bản `none`, **6/7 bộ phân loại có macro-F1 ở S1 cao hơn S2** (giảm `0,002–0,053`, XGBoost `0,792 → 0,769`), chỉ Naive Bayes tăng (`0,520 → 0,602`) → cần báo A viết lại đoạn này.
- **Ý bổ sung của B:**
  - **UNSW:** bảy bộ phân loại giảm `0,10–0,16` macro-F1 (`xgb`: `0,702 → 0,581`; `rf`: `0,699 → 0,570`); `ocsvm` tụt **`59,24` điểm % DR** (`77,09% → 17,85%`), `iforest` `32,29% → 22,29%`, `kmeans` `43,14% → 23,33%`, riêng `lof` tăng (`3,50% → 23,51%`).
  - **CIC-2018:** 4 bộ bất thường đều **tăng PR-AUC** (`iforest`: `0,699 → 0,811`, `ocsvm` `0,594 → 0,718`) nhờ loại bỏ cụm `Benign` DNS lặp, dù DR ở α = 0,01 của `iforest`, `ocsvm` giảm.
  - **Hệ lai:** macro-F1 `0,701 → 0,581` (UNSW) và `0,791 → 0,768` (CIC-2018), giảm theo đúng XGBoost ở tầng 2.

### 4.5 Phát hiện tấn công chưa biết (S3) — Bảng 4.3 (B8)
- **Bảng 4.3 — Phát hiện họ tấn công bị giấu ở kịch bản S3** (đúng các cột của khung báo cáo; nguồn `b8_s3-zeroday.csv`; DR tính trên chính họ bị giấu; bộ phân loại là XGBoost; cột cuối thêm nếu muốn so với Tầng 1 đứng một mình):

| Bộ dữ liệu | Họ bị giấu | DR bộ phân loại | DR hệ lai | FPR hệ lai | *(thêm)* DR Isolation Forest |
|---|---|---:|---:|---:|---:|
| UNSW | dos | `92,68%` | `94,36%` | `1,42%` | `30,66%` |
| UNSW | exploit-web | `44,33%` | **`53,46%`** | `1,09%` | `16,84%` |
| UNSW | recon | `78,13%` | `79,06%` | `1,41%` | `59,26%` |
| CIC-2018 | dos | `31,66%` | **`48,55%`** | `1,19%` | `16,90%` |
| CIC-2018 | bruteforce | `0,89%` | **`85,73%`** | `1,16%` | `84,84%` |
| CIC-2018 | other (*Infilteration*) | `0,15%` | `1,21%` | `0,96%` | `1,21%` |

  - FPR của XGBoost đơn lẻ ở S3 (nếu cần): `0,59%` / `0,16%` / `0,58%` (UNSW dos / exploit-web / recon), `0,23%` / `0,21%` / `0,00%` (CIC dos / bruteforce / other).
- **Ý chính:**
  - **Ca điển hình `cic2018 S3-bruteforce`:** XGBoost gần như mù (`0,89%`), Tầng 1 cứu gần hết (`85,73%`).
  - Hệ lai bù thêm **`+16,89` điểm %** ở `cic2018 S3-dos` và **`+9,13` điểm %** ở `unsw S3-exploit-web`, với FPR `1,1–1,4%`.
  - `unsw S3-dos`: XGBoost vẫn báo động `92,68%` flow dos nhưng dưới tên một họ khác (đúng là tấn công, sai tên).
- **Hai lưu ý bắt buộc theo hướng dẫn của mục 4.5:**
  - **S3-recon:** `60,9%` flow recon trùng đặc trưng với một họ đã biết, nên DR `78,13%` (XGBoost) / `79,06%` (hệ lai) là con số lạc quan.
  - **S3-other (CIC-2018):** so với mức trần khoảng `66,5%` (mục 3.6.1): hệ lai chỉ đạt `1,21%`, còn rất xa trần → điểm mù của NetFlow thuần (hành vi giống `Benign`).

### 4.6 Tổng quát hoá sang mạng khác (S4) — Bảng 4.4 (B8)
- **Bảng 4.4 — Kết quả kịch bản S4** (đúng các cột của khung báo cáo; nguồn `b15_main-table.csv`, `b15_dr-fpr.csv`; bộ phân loại là XGBoost):

| Hướng | Macro-F1 bộ phân loại | Macro-F1 hệ lai | DR hệ lai | FPR hệ lai |
|---|---:|---:|---:|---:|
| Train UNSW → test CIC-2018 | `0,460` | `0,578` | `34,99%` | `19,81%` |
| Train CIC-2018 → test UNSW | `0,497` | `0,373` | `17,53%` | `42,90%` |

- **7 bộ có giám sát sụp đổ DR:** `xgb` chỉ bắt được **`6,64%`** (`UNSW → CIC`, FPR `8,43%`) và **`1,15%`** (`CIC → UNSW`, FPR `0,01%`); `rf` còn **`1,95%`** và **`0,02%`**.
- **Tầng 1 vỡ cam kết FPR ≤ 1%:** `iforest` tăng FPR lên **`11,57%`** (`UNSW → CIC`) và **`42,90%`** (`CIC → UNSW`); `ocsvm` lên **`72,32%` / `69,38%`**; `kmeans` lên **`71,00%` / `50,14%`**. Liên hệ mục 5.5 (dịch chuyển phân phối) như hướng dẫn của mục 4.6.

---

## 4. Chương 5 · Phân tích lỗi *(Mục 5.1 & 5.5 — ~2 trang)*

### 5.1 Confusion matrix theo kịch bản (B9)
- **Hình 5.1** (khung có sẵn): B có hai hình `results/figures/b9_confusion-s2.png` và `results/figures/b9_confusion-s3-s4.png` → ghép thành **Hình 5.1 (a) S2, (b) S3–S4**, hoặc thêm một hình mới và đánh lại số **Hình 5.2** (SHAP, của A) thành 5.3.
- **Các cặp lỗi cốt lõi (`b9_top-confusions.csv`, không cần chép đủ 28 dòng):**
  - **CIC-2018 S2 (`xgb`, bản `none`):** `other -> benign` chiếm **`71,07%` (990 flow)** *Infilteration*; `exploit-web -> dos` chiếm **`87,31%` (578 flow)** (vẫn báo đúng là tấn công); lỗi `benign -> other` giảm mạnh từ `5.540` (bản `class_weight`) xuống chỉ còn **73 flow**.
  - **UNSW S2 (`xgb`):** `benign -> exploit-web` (`919` flow), nhầm chéo `dos -> exploit-web` (`523` flow, `45,72%`), `bot-backdoor -> recon` (`84` flow), và bỏ sót `exploit-web -> benign` (`441` flow), `recon -> benign` (`130` flow, `29,02%`).
  - **`cic2018 · S3-bruteforce`:** `xgb` đổ **`1.674 / 1.689` flow (`99,11%`)** vào `benign`; `hybrid` kéo **`1.433` flow (`84,84%`)** sang cột `unknown`.
  - **S4 (`xgb`):** **`93,36%`** (53.540 flow) tấn công CIC và **`98,85%`** (39.837 flow) tấn công UNSW sập thẳng vào `benign`.

### 5.5 Dịch chuyển phân phối giữa hai mạng & Đối chiếu SHAP (B10 + A9) — Bảng 5.2
- **Bảng 5.2 — Các đặc trưng dịch chuyển nhiều nhất giữa Benign của hai mạng** (đúng các cột của khung báo cáo; nguồn `b10_ks-table.csv`, `b10_adv-validation.csv`; 8 cột này đứng đầu ở cả hai cách xếp hạng):

| Đặc trưng | KS statistic | Độ quan trọng (adversarial validation) |
|---|---:|---:|
| `L4_DST_PORT` | 0,8479 | 0,1145 |
| `RETRANSMITTED_OUT_PKTS` | 0,8423 | 0,1084 |
| `RETRANSMITTED_IN_BYTES` | 0,8223 | 0,1070 |
| `RETRANSMITTED_OUT_BYTES` | 0,8188 | 0,0817 |
| `MIN_IP_PKT_LEN` | 0,7435 | 0,0705 |
| `MIN_TTL` | 0,7432 | 0,0907 |
| `MAX_TTL` | 0,7429 | 0,0809 |
| `SHORTEST_FLOW_PKT` | 0,7345 | 0,0445 |

- **Hình gợi ý:** `results/figures/b10_ks-top-features.png` *(hình mới, đánh số tay; đưa `b10_adv-importance.png`, `b10_feature-shift-overlay.png` sang Phụ lục nếu thiếu trang)*.
- **3 con số chốt hạ:**
  1. Chỉ xét riêng lưu lượng **`Benign`** của hai mạng, **Adversarial Validation** (Random Forest 5-fold CV) đạt **`ROC-AUC = 0,999999`** (phân biệt gần tuyệt đối).
  2. Kiểm định **Kolmogorov–Smirnov** cho thấy **`24 / 39` đặc trưng có `KS ≥ 0,50` (`p ≈ 0`)**. Đứng đầu là nhóm shortcut hạ tầng (**`L4_DST_PORT` `0,8479`**, **`MIN_TTL` `0,7432`**, **`MAX_TTL` `0,7429`**) và nhóm cấu trúc gói/TCP phòng lab (**`RETRANSMITTED_OUT_PKTS` `0,8423`**, **`RETRANSMITTED_IN_BYTES` `0,8223`**, **`RETRANSMITTED_OUT_BYTES` `0,8188`**, **`MIN_IP_PKT_LEN` `0,7435`**).
  3. **Liên kết trực tiếp với SHAP (A9):** **`83,8%` (UNSW)** và **`65,4%` (CIC-2018)** tổng `|SHAP|` của `xgb` ở S1 nằm đúng trên **24 cột có `KS ≥ 0,50`** — chứng minh mô hình dựa mạnh vào chính các đặc trưng lệ thuộc môi trường, dẫn đến sụp đổ S4 và vỡ Conformal.

---

## 5. Chương 6 · Mở rộng: độ bền và độ tin cậy *(Mục 6.4, 6.5 và đề xuất 6.6 — ~2,5–3 trang)*

> 6.1 threat model, 6.2 tấn công lẩn tránh (Bảng 6.2, Hình 6.1) và 6.3 phòng vệ là phần của A. B viết 6.4, 6.5 và (nếu nhóm đồng ý) 6.6.

### 6.4 Conformal anomaly detection: Bảo đảm FPR và khi nào bị phá vỡ (B11) — Bảng 6.3
- **Bảng 6.3 — FPR thực tế của bộ phát hiện bất thường so với α** (đúng các cột của khung báo cáo; Isolation Forest, tầng 1 của hệ lai; nguồn `b11_conformal-s1-s2.csv`, `b11_conformal-s4.csv`):

| Kịch bản | α | FPR thực tế (UNSW) | FPR thực tế (CIC-2018) |
|---|---:|---:|---:|
| S1 | 0,01 | `1,00%` | `0,96%` |
| S2 | 0,01 | `0,99%` | `0,96%` |
| S4 | 0,01 | **`11,57%`** (train UNSW, test CIC-2018) | **`42,90%`** (train CIC-2018, test UNSW) |

  - Ghi chú dưới bảng: ở S1, S2 cả 4 bộ phát hiện đều trong khoảng `0,96%–1,05%`; ở S4 cột ghi theo bộ dùng để train và hiệu chuẩn.
- **Hình gợi ý:** `results/figures/b11_conformal-s4-breakdown.png` *(hình mới, đánh số tay; có thể đặt `b11_conformal-fpr-s1-s2.png` ở Phụ lục)*.
- **Kết quả chính (`b11_conformal-s1-s2.csv`, `b11_conformal-s4.csv`):**
  - **S1 & S2:** Quét $\alpha \in \{0{,}005; 0{,}01; 0{,}02; 0{,}05; 0{,}10\}$ trên cả 4 bộ bất thường, `actual_fpr` bám sát đường $y = \alpha$ (chỉ vượt $\alpha$ tối đa **`0,22` điểm %**; ở $\alpha = 0{,}01$ trên S2 đạt **`0,96%–1,05%`**).
  - **S4 (`α = 0,01`):** Giả định *exchangeability* bị phá vỡ → FPR tăng từ 4 đến 79 lần: `unsw → cic2018` (`iforest` **`11,57%`**, `kmeans` **`71,00%`**, `ocsvm` **`72,32%`**, `lof` **`79,05%`**); `cic2018 → unsw` (`lof` `4,23%`, `iforest` **`42,90%`**, `kmeans` **`50,14%`**, `ocsvm` **`69,38%`**). **Hệ quả:** triển khai mạng mới bắt buộc phải có tập `cal` `Benign` ngay tại mạng đích để hiệu chuẩn lại (giải thích bằng dịch chuyển phân phối ở mục 5.5).

### 6.5 Đánh giá đối kháng mức 2: Tầng 1 có bắt lại được flow đã né XGBoost? (B12)
- **Hình mới:** `results/figures/b12_recapture.png` (đánh số tiếp theo trong chương 6, ví dụ Hình 6.2 nếu mục 6.3, 6.4 không thêm hình).
- **Thiết lập:** Lấy 1.000 flow tấn công S2 mà `xgb` vốn bắt đúng, sửa bằng tấn công greedy từ A12 (mục 6.2) theo 2 threat, rồi cho các flow đã né XGBoost đi qua Tầng 1 (`iforest`, α = 0,01; nguồn `b12_recapture.csv`, notebook `B05_conformal` mục 3).
- **Theo từng ε (mục 6.5 yêu cầu):**

| Threat | ε | UNSW: né XGBoost → bị `iforest` bắt lại | CIC-2018: né XGBoost → bị `iforest` bắt lại |
|---|---:|---:|---:|
| `volume` | 0,05 | 3 → 2 | 0 → – |
| `volume` | 0,1 | 16 → 4 | 1 → 0 |
| `volume` | 0,2 | 37 → 19 | 1 → 0 |
| `volume` | 0,5 | 42 → 21 | 1 → 0 |
| `stack` | mọi ε (kể cả 0) | 1.000 → 39 (`3,9%`) | 917 → 106 (`11,6%`) |

- **Threat `volume` (chỉ tăng thời lượng/byte/gói):** `xgb` gần như miễn nhiễm; số ít flow lọt qua (UNSW $\epsilon \ge 0{,}2$: 37–42 flow) được `iforest` bắt lại **khoảng một nửa** (`50%–51,4%`).
- **Threat `stack` (đổi TTL ban đầu + cửa sổ TCP):** `xgb` bị né **`100%` (UNSW)** và **`91,7%` (CIC-2018)**. **`iforest` chỉ bắt lại được `3,9%` (UNSW) và `11,6%` (CIC-2018)**; ở UNSW, trên chính 1.000 flow đó khi chưa bị sửa `iforest` báo động `21,4%`, tức tấn công còn làm flow trông bình thường hơn với Tầng 1 → Recall hệ lai chỉ còn **`3,9%`** và **`18,9%`**. (`lof` bắt lại `43,0%` ở UNSW nhưng **`0%`** ở CIC-2018.) **Kết luận:** *Tầng 1 không phải lớp phòng vệ đối kháng.*

### 6.6 *(Đề xuất — mục lục chưa có)* Khảo sát bổ sung: Autoencoder PyTorch so với Isolation Forest (B14)
> Mục lục báo cáo chưa có chỗ cho B14 (và B13, đã đưa vào 3.5). Đề xuất thêm mục **6.6** (sửa cả mục lục và Bảng 1.2) hoặc đưa vào **Phụ lục**; cần thống nhất với A trước khi viết.

- **Hình gợi ý:** `results/figures/b14_ae-vs-iforest-s1-s4.png` *(đưa `b14_alert-rate-by-family.png`, `b14_hybrid-s3-zeroday.png`, `b14_loss-and-conformal.png` sang Phụ lục)*.
- **Bảng gọn đối chiếu (`b14_ae-vs-iforest.csv`, `b14_hybrid-ae-vs-iforest.csv`, `α = 0,01`):**

| Kịch bản | `iforest` DR (PR-AUC / FPR) | `autoencoder` DR (PR-AUC / FPR) | Ghi chú (hệ lai = `xgb` + Tầng 1) |
|---|---|---|---|
| `unsw · S1` | `32,29%` (`0,425` / `1,00%`) | **`84,36%`** (`0,789` / `0,98%`) | AE hơn IF `+52,07` điểm % DR |
| `unsw · S2` | `22,29%` (`0,483` / `0,99%`) | **`57,34%`** (`0,719` / `1,01%`) | Hệ lai: `hyb_ae 95,32%`, thấp hơn `hyb_if 95,60%` |
| `unsw · S3-exploit-web` | `16,84%` (`0,671` / `0,99%`) | **`58,21%`** (`0,866` / `1,01%`) | Hệ lai: `xgb 44,33%` → `hyb_if 53,46%` → **`hyb_ae 76,26%`** |
| `cic2018 · S2` | `16,94%` (`0,811` / `0,96%`) | **`40,90%`** (`0,868` / `0,91%`) | AE hơn IF `+23,95` điểm % DR |
| `cic2018 · S3-dos` | `16,90%` (`0,934` / `0,96%`) | **`43,99%`** (`0,965` / `0,91%`) | Hệ lai: `xgb 31,66%` → `hyb_if 48,55%` → **`hyb_ae 72,81%`** |
| `unsw · S4` / `cic2018 · S4` | `33,67%` (FPR `11,57%`) / `17,03%` (FPR `42,90%`) | FPR **`98,82%`** / **`95,82%`** | Quá nhạy với dịch chuyển → Conformal vỡ nặng hơn IF |

- **Thông điệp chốt:** Trong cùng một mạng có thể hiệu chuẩn lại tại chỗ, **Autoencoder bắt được nhiều hơn hẳn** (`+23,95` đến `+52,07` điểm % DR ở S1/S2; hệ lai ở zero-day `unsw S3-exploit-web` `53,46% → 76,26%`, `cic2018 S3-dos` `48,55% → 72,81%`; `predict` nhanh hơn `3,0×–6,6×`, `fit` chậm hơn `7,2×–18,5×`). Tuy nhiên khi chưa kịp hiệu chuẩn lại trên mạng mới (`S4`), Autoencoder báo nhầm gần hết `Benign` (FPR `98,82%` / `95,82%`), nên `iforest` an toàn hơn.
- **Hạn chế cần ghi:** Autoencoder chỉ train tối đa `20` epoch; epoch tốt nhất luôn là epoch 19 hoặc 20 nên early stopping (`patience = 4`) chưa lần nào kích hoạt, và ở CIC-2018 (S2) `val_mse` vẫn giảm `22%` trong 5 epoch cuối → mô hình chưa hội tụ, số của Autoencoder có thể còn tăng nếu train lâu hơn.

---

## 6. Chương 7 · Đóng góp phần B cho 7.1 Trả lời câu hỏi nghiên cứu & 7.2 Hạn chế *(C4 — ~0,5 trang)*

**Bảng 7.1 — phần của B** (câu hỏi theo đúng Bảng 1.1 của báo cáo; cột “Bằng chứng” theo khung Bảng 7.1):

| Mã | Câu hỏi (Bảng 1.1) | Câu trả lời ngắn có số liệu của B | Bằng chứng |
|---|---|---|---|
| **RQ1** | Hiệu năng của các mô hình giảm bao nhiêu khi chuyển từ đánh giá ngẫu nhiên (S1) sang các kịch bản sát thực tế (S2–S4)? | Giảm rất mạnh, chủ yếu ở S3 và S4: DR của XGBoost `97,79% → 94,40% → 71,71% → 6,64%` (UNSW) và `96,05% → 94,22% → 10,90% → 1,15%` (CIC-2018). Riêng S1 → S2 (khử trùng lặp; 69–89% flow trùng): UNSW giảm `0,10–0,16` macro-F1 (7 bộ có giám sát), `ocsvm` tụt `59,2` điểm % DR. Hệ lai giảm ít hơn (DR ở S4 `34,99%` / `17,53%`) nhưng FPR lên `19,81%` / `42,90%`. | Bảng 4.1, Hình 4.2 |
| **RQ2** | Bộ phát hiện bất thường và hệ lai phát hiện được bao nhiêu tấn công chưa từng thấy (S3)? | Hệ lai *Phân loại trước* cứu mạnh zero-day dị biệt (`cic2018 S3-bruteforce`: `0,89% → 85,73%`; `S3-dos` `31,66% → 48,55%`; `unsw S3-exploit-web` `44,33% → 53,46%`) với FPR `1,1–1,4%`; thay Tầng 1 bằng `autoencoder` (B14) đẩy `S3-exploit-web` / `S3-dos` lên `76,26%` / `72,81%`. Bất lực với *Infilteration* giống `Benign` (`1,21%` với Isolation Forest, `2,67%` với Autoencoder, so với trần `66,5%`). | Bảng 4.3 |
| **RQ3** | Vì sao mô hình sai: do lối tắt, do dịch chuyển phân phối giữa hai mạng hay do đặc điểm của từng họ tấn công? | Cả ba. Phần của B: (1) **dịch chuyển phân phối** — `Benign` của hai mạng phân biệt được với AUC `0,999999`, 24/39 cột `KS ≥ 0,50`, và `83,8%` / `65,4%` tổng `|SHAP|` của XGBoost (A9) nằm trên các cột này → S4 sụp, Conformal vỡ (`iforest` FPR `11,6%–42,9%`, Autoencoder `98,82%` / `95,82%`); (2) **đặc điểm từng họ** — *Infilteration* giống `Benign` (`71,07%` bị gán `benign` ở CIC S2), các họ chồng đặc trưng bị nhầm tên dù vẫn bị báo động (`exploit-web → dos` `87,31%` ở CIC, `dos → exploit-web` `45,72%` ở UNSW). Lối tắt (TTL, cổng đích): phần của A ở 5.2, 5.3. | Mục 5.1–5.5 |
| **RQ4** | Mô hình bền đến đâu trước tấn công lẩn tránh có ràng buộc, và phòng vệ giúp được bao nhiêu? | Phần của B: tấn công `stack` (sửa TTL ban đầu, cửa sổ TCP) né XGBoost ở `100%` (UNSW) và `91,7%` (CIC-2018) mẫu; Tầng 1 chỉ bắt lại `3,9%` / `11,6%` → Recall hệ lai `3,9%` / `18,9%`: hệ lai **không** thay được phòng vệ. Conformal giữ khít `FPR ≤ α` trong cùng mạng nhưng không chịu được dịch chuyển. Hiệu quả của các cách phòng vệ: phần của A (6.3). | Bảng 6.2, mục 6.3, 6.5 |

**Hạn chế chính & hướng phát triển:** (1) dữ liệu phòng lab mô phỏng, thiếu payload và chuỗi thời gian nên khó bắt *Infilteration*; (2) tấn công đối kháng thực hiện trong không gian đặc trưng (chưa kiểm tra lại trên pcap sống); (3) Autoencoder (B14) mới train tối đa 20 epoch, chưa hội tụ; (4) hướng tiếp theo: hiệu chuẩn Conformal thích nghi trực tiếp tại mạng đích, học đặc trưng chuỗi phiên (sequence/GNN) và huấn luyện bất biến miền (*domain adaptation*).

---

## 7. Danh mục đối chiếu Hình: Thân bài vs Phụ lục

- **Đã có chỗ trong khung báo cáo:** **Hình 4.2** ← `b15_s1-s4-drop.png` (sửa chú thích, xem 4.3); **Hình 5.1** ← `b9_confusion-s2.png` (+ `b9_confusion-s3-s4.png` ghép thành (a), (b)).
- **Hình thêm mới nên có (đánh số tay, chèn vào thì đánh lại số các hình sau trong cùng chương):** `b12_recapture.png` (6.5 — mục này yêu cầu số liệu theo ε), và nếu còn trang: `b8_s3-zeroday.png` (4.5), `b8_s4-cross-dataset.png` (4.6), `b5_alert-rate-by-family.png` (4.2), `b10_ks-top-features.png` (5.5), `b11_conformal-s4-breakdown.png` (6.4), `b14_ae-vs-iforest-s1-s4.png` (6.6 nếu được thêm).
- **Đưa sang Phụ lục (nếu cần minh hoạ sâu, không làm dài phần chính):** `b5_detectors-s2.png`, `b5_score-by-family.png`, `b6_s1-vs-s2.png`, `b6_s1-vs-s2-by-family.png`, `b7_hybrid-vs-clf.png`, `b10_adv-importance.png`, `b10_feature-shift-overlay.png`, `b11_conformal-fpr-s1-s2.png`, `b13_order-comparison.png`, `b14_alert-rate-by-family.png`, `b14_hybrid-s3-zeroday.png`, `b14_loss-and-conformal.png`.
- **Tài liệu tra cứu chi tiết (không dán nguyên văn vào báo cáo):** `docs/B05_*.md` → `docs/B14_autoencoder.md`, `docs/B_knowledge.md`, `docs/SLIDE_NOTICE.md`.
