# B8 — Kịch bản S3 (Zero-day) & S4 (Cross-dataset)

> Tài liệu giải thích dễ hiểu cho phần thực nghiệm **B8** trên bộ dữ liệu 39 đặc trưng (đã bỏ `DNS_QUERY_ID`), chạy trên đầy đủ **7 mô hình có giám sát (A6)**, **4 mô hình bất thường (B5)** và **Hệ lai 2 tầng (B7)**.
> File mã nguồn / kết quả liên quan: [B03_scenarios_s3_s4.ipynb](file:///d:/IDS_Project_ML/notebooks/B03_scenarios_s3_s4.ipynb), [b8_s3-zeroday.csv](file:///d:/IDS_Project_ML/results/metrics/b8_s3-zeroday.csv), [b8_s4-cross-dataset.csv](file:///d:/IDS_Project_ML/results/metrics/b8_s4-cross-dataset.csv).

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Mục tiêu của B8: Giả lập hai bài toán khó nhất ngoài thực tế

Ở S1 và S2, tất cả các họ tấn công trong tập `test` đều **đã xuất hiện trong tập `train`**. Nhưng ngoài đời thật, hệ thống phòng thủ mạng (IDS) luôn phải đối mặt với 2 tình huống khắc nghiệt hơn nhiều:

1. **Kịch bản S3 — Tấn công chưa từng biết (Zero-day Hold-out):**
   - **Cách dựng dữ liệu:** Ta chọn 1 họ tấn công $F$, **xoá sạch họ $F$ khỏi `train` và `cal`**, chỉ giữ nguyên $F$ trong `test`.
   - Có 6 bài test S3 (mỗi bộ 3 họ lớn nhất, đủ số mẫu để thống kê ổn định):
     - **UNSW:** `S3-dos` (`3.813` flow), `S3-exploit-web` (`31.835` flow), `S3-recon` (`1.495` flow).
     - **CIC-2018:** `S3-bruteforce` (`1.689` flow), `S3-dos` (`48.690` flow), `S3-other` (*Infilteration*, `4.644` flow).
   - **Metric cốt lõi:** Trên tập `test`, ta tách riêng nhóm flow thuộc họ $F$ bị ẩn để tính **Zero-day Detection Rate (`DR_zeroday`)**: mô hình bắt được bao nhiêu % loại tấn công mới tinh đó? Đồng thời theo dõi **FPR** trên `Benign`.

2. **Kịch bản S4 — Đánh giá chéo hai mạng khác nhau (Cross-dataset):**
   - **Cách dựng dữ liệu:** Huấn luyện hoàn toàn trên mạng này (`train`, `cal` của UNSW) rồi mang thẳng sang kiểm thử trên mạng kia (`test` của CIC-2018), và ngược lại (`CIC-2018 -> UNSW`).
   - Do tập nhãn tấn công của 2 mạng có phần khác nhau (ví dụ CIC có `bruteforce`, UNSW có `recon`), S4 quy về bài toán **nhị phân** (`0 = Benign`, `1 = Attack`) trên **39 đặc trưng chung 100% schema NetFlow v2**.

---

## 2. Kết quả S3 (Zero-day): Khi nào Hệ lai toả sáng, khi nào thất bại?

### Bảng tổng hợp `DR_zeroday` và `FPR` giữa `XGBoost` (Tầng 2), `Isolation Forest` (Tầng 1) và `Hybrid` (2 tầng)

| Kịch bản S3 | Số flow Zero-day | `xgb` DR | `xgb` FPR | `iforest` DR | `iforest` FPR | `hybrid` DR | `hybrid` FPR | Số flow được cứu thành `unknown` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unsw / S3-dos` | 3.813 | 98,71% | 1,05% | 30,66% | 0,97% | **99,42%** | 1,83% | 1.626 |
| `unsw / S3-exploit-web` | 31.835 | 66,72% | 0,52% | 16,84% | 0,98% | **72,90%** | 1,42% | 3.832 |
| `unsw / S3-recon` | 1.495 | 96,59% | 1,02% | 59,26% | 0,97% | **96,86%** | 1,79% | 1.601 |
| `cic2018 / S3-bruteforce` | 1.689 | **0,95%** | 12,39% | **84,84%** | 0,96% | **85,79%** | 13,33% | 1.906 |
| `cic2018 / S3-dos` | 48.690 | 65,14% | 12,26% | 16,90% | 0,99% | **80,13%** | 13,19% | 7.767 |
| `cic2018 / S3-other` | 4.644 | **0,22%** | **0,002%** | 1,01% | 0,96% | 1,23% | 0,96% | 530 |

### Ba bài học lớn rút ra từ S3:

1. **Tình huống “Cứu nguy kinh điển” (`cic2018 S3-bruteforce` & `S3-dos`):**
   - Ở `S3-bruteforce`, `XGBoost` chưa từng thấy SSH/FTP Bruteforce khi train → đoán nhầm tới **99,05%** sang `Benign` (DR chỉ **0,95%**!).
   - Trong khi đó, `Isolation Forest` (và cả `OCSVM`, `KMeans`) chỉ cần học phân phối `Benign` đã thấy `bruteforce` khác hẳn bình thường → bắt ngay **84,84%**.
   - Nhờ ghép hệ lai (`xgb` trước, `iforest` lọc lại những ca `xgb` thả thành `Benign`), **`hybrid` nhảy vọt từ `0,95% → 85,79%`** (`+84,84` điểm %), chỉ cộng thêm đúng `+0,94%` FPR! Ở `S3-dos`, hệ lai cũng cộng thêm **`+14,99` điểm %** (`65,14% → 80,13%`).

2. **Vì sao `XGBoost` vẫn bắt được tới 96–99% ở `unsw S3-dos` hoặc `unsw S3-recon` dù chưa từng thấy tên họ đó?**
   - Vì trong UNSW, hành vi mạng của `dos` (nhiều gói ngắn, thời lượng ngắn) hoặc `recon` (cổng đích lạ, nhiều kết nối) **chồng lấn đặc trưng** với các họ tấn công khác đã giữ lại trong `train` (như `exploit-web`, `other`). Bộ phân loại có giám sát xếp nhầm nó vào nhãn họ *đã biết* (ví dụ xếp `dos` sang `exploit-web`), và trong bài toán **nhị phân phát hiện tấn công**, báo động sai họ vẫn được tính là phát hiện ra tấn công!

3. **Phát hiện “vàng” tại `cic2018 S3-other` (*Infilteration*) — giải mã nguyên nhân FPR 11% ở S2:**
   - Khi ta bỏ họ `other` (*Infilteration*) khỏi tập `train` của CIC-2018, **FPR của `xgb` lập tức sụp từ `11,01%` (ở S2) xuống gần như bằng 0 (`0,002%`)**!
   - Điều này chứng minh dứt điểm: `Infilteration` có hành vi NetFlow **lẫn hoàn toàn vào `Benign`** (tương tự Traffic DNS bình thường). Khi bị ép học lớp `other` với `class_weight="balanced"` (A6), `XGBoost` buộc phải cắt vào vùng `Benign` để cố bắt `other`, làm 5.540 flow `Benign` bị báo oan ở S2. Khi không còn lớp `other` trong `train`, `XGBoost` sạch sẽ nhưng đồng thời **cả Tầng 2 lẫn Tầng 1 đều bó tay** trước `S3-other` (DR tối đa chỉ `1,23%`) — giới hạn tự nhiên của dữ liệu flow không nhìn payload.

---

## 3. Kết quả S4 (Cross-dataset): Sụp đổ toàn diện

| Hướng chuyển mạng | `xgb` DR / FPR | `rf` DR / FPR | `dt` DR / FPR | `iforest` DR / FPR | `ocsvm` DR / FPR | `kmeans` DR / FPR | `hybrid` DR / FPR |
|---|---|---|---|---|---|---|---|
| `unsw -> cic2018` | 6,89% / 10,66% | 2,36% / 11,22% | 1,48% / 3,74% | 33,67% / **11,57%** | 91,63% / **72,32%** | 89,52% / **71,00%** | 35,28% / **21,95%** |
| `cic2018 -> unsw` | 2,30% / 0,11% | 0,08% / 0,01% | 29,24% / 0,68% | 17,03% / **42,90%** | 30,19% / **69,38%** | 26,60% / **50,14%** | 18,57% / **42,91%** |

- **Supervised sụp đổ DR:** Mô hình cây học thuộc cấu trúc mạng gốc (TTL=31, cổng dịch vụ lab) nên sang mạng mới gần như bỏ lọt toàn bộ tấn công (`xgb` chỉ `6,89%` và `2,30%`; `rf` còn `2,36%` và `0,08%`). Một số mô hình như `nb` hoặc `svm` có DR cao ở chiều `unsw -> cic2018` (`96,42%` / `93,57%`) nhưng thực chất là **báo động tràn lan** với FPR lên tới `65,85%` – `72,60%`.
- **Unsupervised mất bảo đảm Conformal `FPR ≤ 1%`:** Cả `train` lẫn `cal` đều thuộc mạng cũ, nên khi đặt vào mạng mới có phân phối `Benign` khác hẳn, Tầng 1 coi chính **traffic bình thường của mạng mới là bất thường** (`iforest` FPR `11,57%` và `42,90%`; `ocsvm` gần `70%`!).

---

## 4. Đoạn code cốt lõi trong `B03_scenarios_s3_s4.ipynb`

Cách tính `DR_zeroday` riêng trên đúng họ $F$ bị ẩn ở S3 (không nhầm với `DR` chung trên toàn tập `test`):

```python
family = sc.removeprefix("S3-")
df = tracking.load_preds(ds, sc, model_name)
y_true = df["y_true"].astype(str).to_numpy()
y_pred = df["y_pred"].astype(str).to_numpy()

mask_zd = (y_true == family)
dr_zeroday = float((y_pred[mask_zd] != config.BENIGN).mean())  # Mọi cảnh báo (kể cả unknown) trên họ F
n_unknown = int((y_pred == config.UNKNOWN).sum())               # Số ca Tầng 1 đứng ra gắn nhãn nghi vấn
```
