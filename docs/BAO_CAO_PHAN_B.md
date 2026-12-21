# Tài liệu Hướng dẫn Viết Báo cáo Phần B (`BAO_CAO_PHAN_B`)

> **Mục tiêu:** Tổng hợp toàn bộ nội dung **Thành viên B** (gồm **B1–B15** đã hoàn thành và phần đóng góp chung **C2, C4**) theo đúng khung chương của [Google Docs báo cáo](https://docs.google.com/document/d/1PWkizUIBAZn_pZc29BnB8rvbn9BH37Zu/edit) và [PhanCong.md](file:///d:/IDS_Project_ML/docs/PhanCong.md), được **cắt gọn hợp lý (~10–12 trang)** để báo cáo súc tích, không lặp lại phần Thành viên A đã viết.  
> **Lưu ý số liệu:** Mọi con số dưới đây đều là **bản đồng bộ cuối cùng (19–20/12)** dùng bộ phân loại mặc định **`none` (không xử lý mất cân bằng, sau A7)** — **không** lấy số từ bản `class_weight` cũ.

---

## 0. Bản đồ phân bổ dung lượng & Quy tắc giữ báo cáo không quá dài

| Chương / Mục (theo Google Docs) | Nội dung B viết | Dung lượng gợi ý | Hình chính đưa vào thân bài |
|---|---|---:|---|
| **Chương 2** *(Review & C2)* | Rà soát số liệu sau C1 + lý do chọn 2 bộ NetFlow v2 | **~0,5 trang** | *(Dùng lại hình A/B2 sẵn có, không chèn thêm)* |
| **Chương 3 · Mục 3.4 & 3.5** | 4 bộ bất thường, công thức Conformal & Hệ lai 2 tầng | **~1,5–2 trang** | *(Sơ đồ kiến trúc hệ lai chung với A ở 3.1/Slide 4)* |
| **Chương 4 · Mục 4.2, 4.3, 4.4** | Ảnh hưởng trùng lặp (B6), S1/S2 B5–B7, S3/S4 (B8), Tổng hợp S1→S4 (B15) | **~3,5–4 trang** | `b6_s1-vs-s2.png`, `b5_alert-rate-by-family.png`, `b8_s3-zeroday.png`, `b8_s4-cross-dataset.png`, `b15_s1-s4-drop.png` (**5 hình**) |
| **Chương 5 · Mục 5.1 & 5.4** | Ma trận nhầm lẫn (B9) & Dịch chuyển phân phối + đối chiếu SHAP (B10) | **~2 trang** | `b9_confusion-s2.png`, `b9_confusion-s3-s4.png`, `b10_ks-top-features.png` (**3 hình**) |
| **Chương 6 · Mục 6.3, 6.4, 6.5** | Conformal (B11), Đối kháng mức 2 (B12), Thứ tự ghép (B13) & Autoencoder (B14) | **~2,5–3 trang** | `b11_conformal-s4-breakdown.png`, `b12_recapture.png`, `b14_ae-vs-iforest-s1-s4.png` (**3 hình**) |
| **Chương 7** *(Đóng góp C4)* | Bảng trả lời RQ1–RQ4 + hạn chế & hướng phát triển | **~0,5 trang** | *(Không cần hình)* |
| **Tổng phần B** | | **~10–12 trang** | **11 hình chính** *(hình còn lại đưa Phụ lục)* |

### 3 nguyên tắc vàng để báo cáo gọn và chuyên nghiệp
1. **Không dán cả bảng CSV gốc:** Mỗi mục chỉ giữ bảng tổng hợp ngắn cho **3–4 mô hình đại diện** (`xgb`, `iforest`, `hybrid`, và `autoencoder` ở 6.5); các bảng dài (22–80 dòng) chỉ dẫn link repo/Phụ lục.
2. **Tách rõ 11 Hình chính vs Phụ lục:** Các hình bổ trợ đưa sang Phụ lục (xem Mục 7 cuối file) để phần chính liền mạch, dễ chấm.
3. **Không diễn giải lại số của A:** Chỉ nối mạch từ A6/A7 (`xgb` mặc định `none`) và A9 (`SHAP`) sang phần đánh giá của B.

---

## 1. Chương 2 · Dữ liệu *(Review bản nháp A & bổ sung C2 — ~0,5 trang)*

### Checklist rà soát nhanh khi đọc Chương 2 của A
- Đã cập nhật số liệu **sau C1 (bỏ `DNS_QUERY_ID`, còn 39 đặc trưng)**:
  - Tỉ lệ trùng lặp: UNSW **`69,38%`**; CIC-2018 **`89,23%`** trên file gốc (18,89M flow) / **`77,44%`** trên mẫu phân tầng 1 triệu flow.
  - Kích thước S2 sau khử trùng: UNSW (`train` 414.924 · `cal` 96.678 · `test` 219.258); CIC-2018 (`train` 134.105 · `cal` 23.491 · `test` 67.542).
  - Các hình EDA CIC-2018 đã có sẵn: `b2_class-distribution.png`, `b2_features-by-family.png`, `b2_correlation.png`, `b2_pca.png`, `b2_duplicates.png`, `b2_unsw-vs-cic.png`.

### Đoạn mẫu ngắn gọn cho C2 (Lý do chọn 2 bộ dữ liệu NetFlow v2)
> Đề tài lựa chọn cặp dữ liệu **NF-UNSW-NB15-v2** và **NF-CSE-CIC-IDS2018-v2** (Sarhan et al., 2022) vì ba lý do: (1) cả hai đều được chuẩn hoá về **cùng 100% schema 39 đặc trưng NetFlow v2** (sau khi bỏ IP, cổng nguồn và `DNS_QUERY_ID`), cho phép huấn luyện trên mạng này và kiểm thử chéo trực tiếp trên mạng kia ở kịch bản S4 mà không cần tự suy diễn lại cột; (2) đại diện cho **hai môi trường mạng, thời điểm và tập tấn công khác hẳn nhau** (lab UNSW Canberra 2015 với 2,39M flow, chỉ 3,98% tấn công; mạng AWS CSE/CIC 2018 với 18,89M flow gốc, lấy mẫu phân tầng còn 1M flow giữ trọn lớp hiếm); và (3) thể hiện rõ các vấn đề thực tế của dữ liệu an ninh mạng như **mất cân bằng nặng**, **trùng lặp rất cao (69–89%)** và **sự tồn tại của các cột lối tắt (`TTL`, `L4_DST_PORT`, tràn số `FLOW_DURATION_MILLISECONDS`)**.

---

## 2. Chương 3 · Phương pháp *(Mục 3.4 & 3.5 — ~1,5–2 trang)*

### 3.4 Bộ phát hiện bất thường không giám sát & Ngưỡng Conformal (B5, B11)
- **Nguyên tắc chống rò rỉ dữ liệu:** Tầng 1 chỉ huấn luyện trên **80% flow `Benign`** của tập `train` (20% `Benign` còn lại tách thành tập hiệu chuẩn **`cal`**, không chạm tấn công hay `test`). Toàn bộ 4 mô hình dùng chung pipeline tiền xử lý nhánh `distance` (`log1p` cột độ lớn + `StandardScaler` + one-hot `PROTOCOL`, `L7_PROTO`) để tránh cột byte/gói lớn lấn át khoảng cách.
- **Bảng 3.2 — Tóm tắt 4 bộ phát hiện bất thường nền tảng (B5):**

| Mô hình | Nguyên lý phát hiện | Cấu hình chính (`src/models/anomaly.py`) | Lý do chọn / Tối ưu |
|---|---|---|---|
| **Isolation Forest (`iforest`)** | Cô lập điểm ngoại lai bằng cây chia ngẫu nhiên (điểm càng nông càng bất thường) | 200 cây, `max_samples=256` | Nhanh, ít phụ thuộc giả định khoảng cách; được chọn làm **Tầng 1 mặc định của hệ lai** |
| **One-Class SVM (`ocsvm`)** | Tìm siêu phẳng / bao lồi ôm trọn vùng `Benign` | `Nystroem(RBF, 300)` + `SGDOneClassSVM(nu=0,05)` | Xấp xỉ tuyến tính chạy được trên hàng trăm nghìn flow thay cho SVM bậc 2–3 |
| **LOF (`lof`)** | So mật độ cục bộ của điểm với $k$ láng giềng `Benign` | `n_neighbors=20`, `novelty=True`, fit 10.000 mẫu | Phát hiện tốt cụm thưa cục bộ; lấy mẫu xác định + chấm theo lô tránh tràn RAM |
| **K-Means (`kmeans`)** | Khoảng cách Euclid tới tâm cụm `Benign` gần nhất | $k = 8$ tâm cụm (`MiniBatchKMeans` khi $>20\text{k}$ dòng) | Đơn giản, diễn giải trực quan, chạy nhanh |

- **Quy ước chuẩn hoá điểm & Conformal p-value (B11):** Đổi dấu `score_samples` của `sklearn` để điểm bất thường $s(x)$ **càng cao càng đáng nghi**. Để so sánh công bằng giữa các thang điểm khác nhau và kiểm soát báo động giả cho đội SOC, đề tài áp dụng **Inductive Conformal Anomaly Detection**:
  $$p(x) = \frac{1 + \#\{s_i \in \text{cal} : s_i \ge s(x)\}}{n + 1}$$
  Cảnh báo khi $p(x) \le \alpha$ (mặc định $\alpha = 0{,}01$). Khi dữ liệu mới hoán vị được (*exchangeable*) với `cal`, xác suất báo nhầm `Benign` không vượt quá $\alpha$.

### 3.5 Kiến trúc Hệ lai 2 tầng (B7)
- **Thứ tự xử lý (Phân loại trước → Bất thường sau, `hybrid.combine`):**
  1. Nếu Tầng 2 (`XGBoost`, mặc định `none`) đoán là họ tấn công $X \rightarrow$ **giữ nhãn $X$** (cảnh báo có tên).
  2. Nếu Tầng 2 đoán `Benign`, chuyển tiếp sang Tầng 1 (`Isolation Forest` + Conformal $\alpha = 0{,}01$): nếu $p(x) \le \alpha \rightarrow$ gắn nhãn **`unknown`** (nghi ngờ zero-day); ngược lại $\rightarrow$ **`benign`**.
- **Tính chất cốt lõi:** Tầng 1 chỉ **bổ sung** cảnh báo, không bao giờ xoá cảnh báo của Tầng 2 ($\text{DR}_{\text{hybrid}} \ge \text{DR}_{\text{clf}}$). Nhãn `unknown` được tính là cảnh báo khi đo `DR`/`FPR`, nhưng không được coi là một lớp đúng khi tính `Macro-F1`. *(Cách xếp ngược lại được đối chứng thực nghiệm ở mục 6.5.1.)*

---

## 3. Chương 4 · Kết quả thực nghiệm S1–S4 *(Mục 4.2–4.4 — ~3,5–4 trang)*

> **Khớp đánh số với A:** Chương 4 của A đã mở **Bảng 4.1–4.2** (kết quả 7 bộ phân loại S1–S2) và **Hình 4.1, 4.3**. B viết tiếp từ phần trùng lặp S1→S2, bộ bất thường/hệ lai, **Bảng 4.3 (S3)**, **Bảng 4.4 (S4)** và **Hình 4.2 (`b15_s1-s4-drop.png`)**.

### 4.2 Ảnh hưởng của trùng lặp (S1 → S2), Tầng 1 và Hệ lai trên S2 (B5, B6, B7)
- **Hình chính:** `results/figures/b6_s1-vs-s2.png`, `results/figures/b5_alert-rate-by-family.png`.
- **Ý chính cô đọng (3 đoạn ngắn):**
  1. **S1 → S2 (B6):** Trên **UNSW**, bỏ trùng lặp làm **toàn bộ 7 bộ phân loại sụt `0,10–0,16` Macro-F1** (`xgb`: `0,702 → 0,581`; `rf`: `0,699 → 0,570`) và `ocsvm` tụt **59,24 điểm % DR** (`77,09% → 17,85%`). Trên **CIC-2018**, bản không trọng số lớp (`none`) giảm nhẹ đúng kỳ vọng ở 6/7 bộ (`0,002–0,053`, `xgb`: `0,792 → 0,769`), trong khi 4 bộ bất thường B5 lại **tăng PR-AUC** (`iforest`: `0,699 → 0,811`) nhờ loại bỏ cụm `Benign` DNS lặp.
  2. **4 bộ phát hiện bất thường ở S2 (B5):** Cả 4 mô hình đều giữ khít **`FPR ≈ 1%` (`0,96%–1,05%`)**, đạt DR tổng `17,85%–23,51%` (UNSW) và `0,34%–16,94%` (CIC-2018); PR-AUC cao nhất là `kmeans` (`0,560`, UNSW) và `iforest` (`0,811`, CIC-2018). DR tổng thấp do áp đảo của các họ lẫn với `Benign`, trong khi Tầng 1 bắt rất tốt các họ dị biệt như **`bruteforce` CIC (`85,21%`)**, **`bot-backdoor` UNSW (`72,88%`)**, **`recon` UNSW (`56,92%`)**. *(Khác hoàn toàn *Infilteration* CIC chỉ `1,08%`.)*
  3. **Hệ lai trên S2 (B7):** Ghép `xgb + iforest (α = 0,01)` tăng nhẹ DR (**UNSW `94,40% → 95,60%`**, **CIC `94,22% → 94,26%`**) với FPR tăng thêm `0,86–0,96` điểm % (**`0,49% → 1,35%`** UNSW; **`0,15% → 1,10%`** CIC) — phần lớn báo động giả đến từ Tầng 1.

### 4.3 Kết quả Zero-day (S3) và Cross-dataset (S4) (B8)
- **Hình chính:** `results/figures/b8_s3-zeroday.png`, `results/figures/b8_s4-cross-dataset.png`.
- **Bảng 4.3 — Hiệu quả Hệ lai cứu Zero-day trên S3 (`DR_zeroday` / `FPR`, nguồn `b8_s3-zeroday.csv`):**

| Kịch bản S3 | `xgb` đơn lẻ | `iforest` đơn lẻ | `hybrid` (2 tầng) | Đánh giá ngắn |
|---|---|---|---|---|
| `cic2018 · S3-bruteforce` | `0,89%` / `0,21%` | `84,84%` / `0,96%` | **`85,73%`** / `1,16%` | **Ca điển hình:** Tầng 1 cứu gần hết zero-day mà `xgb` mù |
| `cic2018 · S3-dos` | `31,66%` / `0,26%` | `16,90%` / `0,96%` | **`48,55%`** / `1,21%` | Hệ lai bù thêm **`+16,89` điểm %** |
| `unsw · S3-exploit-web` | `44,33%` / `0,16%` | `16,84%` / `0,99%` | **`53,46%`** / `1,15%` | Hệ lai bù thêm **`+9,13` điểm %** |
| `cic2018 · S3-other` (*Infilteration*) | `0,15%` / `0,00%` | `1,21%` / `0,96%` | `1,21%` / `0,96%` | Điểm mù của NetFlow thuần (hành vi giống `Benign`) |

- **Bảng 4.4 — Sụp đổ khi đổi mạng S4 (`b8_s4-cross-dataset.csv`, `b15_dr-fpr.csv`):**
  - **7 bộ có giám sát sụp đổ DR:** `xgb` chỉ bắt được **`6,64%`** (`UNSW → CIC`, FPR `8,43%`) và **`1,15%`** (`CIC → UNSW`, FPR `0,01%`); `rf` còn **`1,95%`** và **`0,02%`**.
  - **Tầng 1 vỡ cam kết FPR ≤ 1%:** `iforest` tăng FPR lên **`11,57%`** (`UNSW → CIC`) và **`42,90%`** (`CIC → UNSW`); `ocsvm` lên **`72,32%` / `69,38%`**; `kmeans` lên **`71,00%` / `50,14%`**.

### 4.4 Tổng hợp bức tranh sụt giảm S1 → S4 (B15)
- **Hình chính:** `results/figures/b15_s1-s4-drop.png` *(Hình 4.2 trong khung báo cáo)*.
- **Bảng tổng hợp gọn 3 mô hình trụ cột (`b15_main-table.csv` & `b15_dr-fpr.csv`):**

| Bộ | Mô hình | `S1` (F1 · DR / FPR) | `S2` (F1 · DR / FPR) | `S3` *(TB)* (F1 · DR / FPR) | `S4` (F1 · DR / FPR) |
|---|---|---|---|---|---|
| **UNSW** | `xgb` | `0,702` · `97,79%` / `0,16%` | `0,581` · `94,40%` / `0,49%` | `0,492` · `71,71%` / `0,44%` | `0,460` · `6,64%` / `8,43%` |
| **UNSW** | `iforest` | `0,697` · `32,29%` / `1,00%` | `0,647` · `22,29%` / `0,99%` | `0,654` · `35,59%` / `0,99%` | `0,620` · `33,67%` / **`11,57%`** |
| **UNSW** | `hybrid` | `0,701` · `97,93%` / `1,12%` | `0,581` · `95,60%` / `1,35%` | `0,491` · **`75,63%`** / `1,30%` | `0,578` · `34,99%` / **`19,81%`** |
| **CIC-2018** | `xgb` | `0,792` · `96,05%` / `0,02%` | `0,769` · `94,22%` / `0,15%` | `0,448` · `10,90%` / `0,15%` | `0,497` · `1,15%` / `0,01%` |
| **CIC-2018** | `iforest` | `0,638` · `22,40%` / `0,96%` | `0,577` · `16,94%` / `0,96%` | `0,626` · `34,32%` / `0,96%` | `0,373` · `17,03%` / **`42,90%`** |
| **CIC-2018** | `hybrid` | `0,791` · `96,10%` / `0,98%` | `0,768` · `94,26%` / `1,10%` | `0,456` · **`45,16%`** / `1,10%` | `0,373` · `17,53%` / **`42,90%`** |

- **Lưu ý trình bày quan trọng:** Ở `S3`, `Macro-F1` của bộ phân loại và hệ lai bị **chặn trần quanh `0,5`** vì không thể gọi đúng *tên* họ tấn công chưa từng thấy khi train — do đó **phải so sánh S3 bằng `Detection Rate`**, không dùng `Macro-F1`.

---

## 4. Chương 5 · Phân tích lỗi & Dịch chuyển phân phối *(Mục 5.1 & 5.4 — ~2 trang)*

### 5.1 Ma trận nhầm lẫn trên S2, S3 và S4 (B9)
- **Hình chính:** `results/figures/b9_confusion-s2.png`, `results/figures/b9_confusion-s3-s4.png`.
- **Các cặp lỗi cốt lõi (`b9_top-confusions.csv`, không cần chép đủ 28 dòng):**
  - **CIC-2018 S2 (`xgb`, bản `none`):** `other -> benign` chiếm **`71,07%` (990 flow)** *Infilteration*; `exploit-web -> dos` chiếm **`87,31%` (578 flow)** (vẫn báo đúng là tấn công); lỗi `benign -> other` giảm mạnh từ `5.540` (bản `class_weight`) xuống chỉ còn **73 flow**.
  - **UNSW S2 (`xgb`):** `benign -> exploit-web` (`919` flow), nhầm chéo `dos -> exploit-web` (`523` flow, `45,72%`), `bot-backdoor -> recon` (`84` flow), và bỏ sót `exploit-web -> benign` (`441` flow), `recon -> benign` (`130` flow, `29,02%`).
  - **`cic2018 · S3-bruteforce`:** `xgb` đổ **`1.674 / 1.689` flow (`99,11%`)** vào `benign`; `hybrid` kéo **`1.433` flow (`84,84%`)** sang cột `unknown`.
  - **S4 (`xgb`):** **`93,36%`** (53.540 flow) tấn công CIC và **`98,85%`** (39.837 flow) tấn công UNSW sập thẳng vào `benign`.

### 5.4 Dịch chuyển phân phối giữa hai mạng & Đối chiếu SHAP (B10 + A9)
- **Hình chính:** `results/figures/b10_ks-top-features.png` *(đưa `b10_adv-importance.png`, `b10_feature-shift-overlay.png` sang Phụ lục nếu thiếu trang)*.
- **3 con số chốt hạ:**
  1. Chỉ xét riêng lưu lượng **`Benign`** của hai mạng, **Adversarial Validation** (Random Forest 5-fold CV) đạt **`ROC-AUC = 0,999999`** (phân biệt gần tuyệt đối).
  2. Kiểm định **Kolmogorov–Smirnov** cho thấy **`24 / 39` đặc trưng có `KS ≥ 0,50` (`p ≈ 0`)**. Đứng đầu là nhóm shortcut hạ tầng (**`L4_DST_PORT` `0,8479`**, **`MIN_TTL` `0,7432`**, **`MAX_TTL` `0,7429`**) và nhóm cấu trúc gói/TCP phòng lab (**`RETRANSMITTED_OUT_PKTS` `0,8423`**, **`RETRANSMITTED_IN_BYTES` `0,8223`**, **`RETRANSMITTED_OUT_BYTES` `0,8188`**, **`MIN_IP_PKT_LEN` `0,7435`**).
  3. **Liên kết trực tiếp với SHAP (A9):** **`83,8%` (UNSW)** và **`65,4%` (CIC-2018)** tổng `|SHAP|` của `xgb` ở S1 nằm đúng trên **24 cột có `KS ≥ 0,50`** — chứng minh mô hình dựa mạnh vào chính các đặc trưng lệ thuộc môi trường, dẫn đến sụp đổ S4 và vỡ Conformal.

---

## 5. Chương 6 · Mở rộng: Conformal, Đối kháng mức 2 & Khảo sát bổ sung *(Mục 6.3–6.5 — ~2,5–3 trang)*

### 6.3 Conformal Anomaly Detection: Bảo đảm FPR và khi nào bị phá vỡ (B11)
- **Hình chính:** `results/figures/b11_conformal-s4-breakdown.png` *(có thể đặt `b11_conformal-fpr-s1-s2.png` ở Phụ lục hoặc thu nhỏ ghép ngang)*.
- **Kết quả chính (`b11_conformal-s1-s2.csv`, `b11_conformal-s4.csv`):**
  - **S1 & S2:** Quét $\alpha \in \{0{,}005; 0{,}01; 0{,}02; 0{,}05; 0{,}10\}$ trên cả 4 bộ bất thường, `actual_fpr` bám sát đường $y = \alpha$ (chỉ vượt $\alpha$ tối đa **`0,22` điểm %**; ở $\alpha = 0{,}01$ trên S2 đạt **`0,96%–1,05%`**).
  - **S4 (`α = 0,01`):** Giả định *exchangeability* bị phá vỡ triệt để → FPR tăng gấp nhiều chục lần: `unsw → cic2018` (`iforest` **`11,57%`**, `kmeans` **`71,00%`**, `ocsvm` **`72,32%`**, `lof` **`79,05%`**); `cic2018 → unsw` (`lof` `4,23%`, `iforest` **`42,90%`**, `kmeans` **`50,14%`**, `ocsvm` **`69,38%`**). **Hệ quả:** triển khai mạng mới bắt buộc phải có tập `cal` `Benign` ngay tại mạng đích để hiệu chuẩn lại.

### 6.4 Đánh giá đối kháng mức 2: Tầng 1 có bắt lại được flow đã né XGBoost? (B12)
- **Hình chính:** `results/figures/b12_recapture.png`.
- **Thiết lập & kết quả (`b12_recapture.csv`):** Lấy 1.000 flow tấn công S2 mà `xgb` vốn bắt đúng, sửa bằng tấn công greedy từ A12 theo 2 threat:
  - **Threat `volume` (chỉ tăng thời lượng/byte/gói):** `xgb` gần như miễn nhiễm; số ít flow lọt qua (UNSW $\epsilon \ge 0{,}2$: 37–42 flow) được `iforest` bắt lại **khoảng một nửa** (`50%–51,4%`).
  - **Threat `stack` (đổi TTL ban đầu + cửa sổ TCP):** `xgb` bị né **`100%` (UNSW)** và **`91,7%` (CIC-2018)**. **`iforest` chỉ bắt lại được `3,9%` (UNSW, giảm mạnh từ `21,4%` trước khi sửa!) và `11,6%` (CIC-2018)** → Recall hệ lai chỉ còn **`3,9%`** và **`18,9%`**. (`lof` bắt lại `43,0%` ở UNSW nhưng **`0%`** ở CIC-2018.) **Kết luận:** *Tầng 1 không phải lớp phòng vệ đối kháng.*

### 6.5 Khảo sát bổ sung: Thứ tự ghép (B13) & Autoencoder PyTorch (B14) *(~1 trang)*

#### 6.5.1 So sánh thứ tự ghép: Phân loại trước vs Lọc bất thường trước (B13)
- *(Hình `b13_order-comparison.png` để Phụ lục; giữ 1 bảng gọn 3 dòng trong thân bài từ `b13_order-comparison.csv`):*
  - Đặt Tầng 1 lên trước (`combine_filter_first`) biến Tầng 1 thành **nút cổ chai cứng** ($\text{DR}_{\text{filter\_first}} \le \text{DR}_{\text{anomaly}}$), làm rơi hàng loạt tấn công đã biết: **UNSW S2 `95,60% → 22,29%`**, **CIC-2018 S2 `94,26% → 16,94%`**, **CIC-2018 `S3-dos` `48,55% → 16,90%`** (chỉ có `cic2018 S3-bruteforce` gần bằng `85,73%` vs `84,84%`). Do đó bắt buộc giữ kiến trúc **Phân loại trước (`combine`)**.

#### 6.5.2 Autoencoder (PyTorch) so với Isolation Forest (B14)
- **Hình chính:** `results/figures/b14_ae-vs-iforest-s1-s4.png` *(đưa `b14_alert-rate-by-family.png`, `b14_hybrid-s3-zeroday.png`, `b14_loss-and-conformal.png` sang Phụ lục)*.
- **Bảng gọn đối chiếu (`b14_ae-vs-iforest.csv`, `b14_hybrid-ae-vs-iforest.csv`, `α = 0,01`):**

| Kịch bản | `iforest` DR (PR-AUC / FPR) | `autoencoder` DR (PR-AUC / FPR) | Ghi chú hệ lai (`xgb + Tầng 1`) |
|---|---|---|---|
| `unsw · S1` | `32,29%` (`0,425` / `1,00%`) | **`85,41%`** (`0,787` / `0,98%`) | `+53,12` điểm % DR |
| `unsw · S2` | `22,29%` (`0,483` / `0,99%`) | **`57,35%`** (`0,720` / `1,00%`) | `hybrid_ae` `95,14%` (predict nhanh hơn `5,5×`) |
| `unsw · S3-exploit-web` | `16,84%` (`0,671` / `0,99%`) | **`58,15%`** (`0,865` / `1,00%`) | `xgb 45,23%` → `hyb_if 54,23%` → **`hyb_ae 76,45%`** |
| `cic2018 · S2` | `16,94%` (`0,811` / `0,96%`) | **`39,99%`** (`0,859` / `0,94%`) | `predict` nhanh hơn `6,0×` (`0,2s` vs `1,1s`) |
| `cic2018 · S3-dos` | `16,90%` (`0,934` / `0,96%`) | **`42,88%`** (`0,960` / `0,94%`) | `xgb 32,68%` → `hyb_if 49,56%` → **`hyb_ae 72,75%`** |
| `unsw · S4` / `cic2018 · S4` | `33,67%` (FPR `11,57%`) / `17,03%` (`42,90%`) | FPR **`98,93%`** / **`95,46%`** | Quá nhạy dịch chuyển → Conformal vỡ nặng hơn IF |

- **Thông điệp chốt:** Trong cùng một mạng có thể hiệu chuẩn lại tại chỗ, **Autoencoder vượt trội hoàn toàn** (`+23–53` điểm % DR, `+22–23` điểm % zero-day `exploit-web`/`dos`, suy luận nhanh hơn `3×–6,5×`). Tuy nhiên khi chưa kịp hiệu chuẩn lại trên mạng mới (`S4`), `iforest` an toàn và ổn định hơn nhiều.

---

## 6. Chương 7 · Đóng góp phần B cho Kết luận & Hạn chế *(C4 — ~0,5 trang)*

| Câu hỏi nghiên cứu | Kết luận ngắn có số liệu của B |
|---|---|
| **RQ1 (Accuracy 99% có thật?)** | **Không.** Khử trùng lặp (C1: 69–89% trùng) làm lộ năng lực thật: UNSW giảm `0,10–0,16` Macro-F1 (7 supervised) và `ocsvm` tụt `59,2` điểm % DR. |
| **RQ2 (Zero-day & Hệ lai?)** | Hệ lai *Phân loại trước* cứu mạnh zero-day dị biệt (`cic2018 S3-bruteforce`: `0,89% → 85,73%`; `autoencoder` đẩy `S3-exploit-web`/`S3-dos` lên `76,45%`/`72,75%`), nhưng bất lực với *Infilteration* trùng `Benign` (`1,21%–2,48%`). |
| **RQ3 (Tổng quát sang mạng khác S4?)** | **Thất bại toàn diện.** `xgb` còn DR `6,64%` / `1,15%` và Conformal vỡ (`iforest` FPR `11,6%–42,9%`, `AE` `95,5%–98,9%`) do 24/39 cột `KS ≥ 0,50` (`CV AUC = 0,999999`) trùng khớp `65–84%` `|SHAP|` của A9. |
| **RQ4 (Độ bền & Mở rộng?)** | Conformal giữ khít `FPR ≤ α` trong cùng mạng nhưng không chịu được dịch chuyển; Tầng 1 **không** chống được tấn công đối kháng `stack` (bắt lại chỉ `3,9%` / `11,6%`). |

**Hạn chế chính & hướng phát triển:** (1) dữ liệu phòng lab mô phỏng, thiếu payload và chuỗi thời gian nên khó bắt *Infilteration*; (2) tấn công đối kháng thực hiện trong không gian đặc trưng (chưa kiểm tra lại trên pcap sống); (3) hướng tiếp theo: hiệu chuẩn Conformal thích nghi trực tiếp tại mạng đích, học đặc trưng chuỗi phiên (sequence/GNN) và huấn luyện bất biến miền (*domain adaptation*).

---

## 7. Danh mục đối chiếu Hình: Thân bài vs Phụ lục

- **Đưa vào thân bài (11 hình):** `b6_s1-vs-s2.png`, `b5_alert-rate-by-family.png`, `b8_s3-zeroday.png`, `b8_s4-cross-dataset.png`, `b15_s1-s4-drop.png`, `b9_confusion-s2.png`, `b9_confusion-s3-s4.png`, `b10_ks-top-features.png`, `b11_conformal-s4-breakdown.png`, `b12_recapture.png`, `b14_ae-vs-iforest-s1-s4.png`.
- **Đưa sang Phụ lục (nếu cần minh hoạ sâu, không làm dài phần chính):** `b5_detectors-s2.png`, `b5_score-by-family.png`, `b6_s1-vs-s2-by-family.png`, `b7_hybrid-vs-clf.png`, `b10_adv-importance.png`, `b10_feature-shift-overlay.png`, `b11_conformal-fpr-s1-s2.png`, `b13_order-comparison.png`, `b14_alert-rate-by-family.png`, `b14_hybrid-s3-zeroday.png`, `b14_loss-and-conformal.png`.
- **Tài liệu tra cứu chi tiết (không dán nguyên văn vào báo cáo):** `docs/B05_*.md` → `docs/B14_autoencoder.md`, `docs/B_knowledge.md`, `docs/SLIDE_NOTICE.md`.
