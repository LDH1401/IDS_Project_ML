# Dữ liệu

Thư mục này **không đưa lên Git** (trừ file README này). Hai người chia sẻ dữ liệu qua một Kaggle Dataset riêng tư (mục 4).

## 1. Dữ liệu gốc → `data/raw/`

| Bộ | Tên file mong đợi | Người phụ trách |
|---|---|---|
| NF-UNSW-NB15-v2 | `NF-UNSW-NB15-v2.csv` | A (A2) |
| NF-CSE-CIC-IDS2018-v2 | `NF-CSE-CIC-IDS2018-v2.csv` | B (B1) |
| NF-ToN-IoT-v2 (chỉ dùng cho S4 trên ba mạng) | `NF-ToN-IoT-v2.csv` | A (C8) |

- Nguồn: trang [NIDS Datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) của Đại học Queensland, mục NetFlow V2. Tải tự do, không cần đăng ký:
  - NF-UNSW-NB15-v2: <https://rdm.uq.edu.au/files/8c6e2a00-ef9c-11ed-827d-e762de186848>
  - NF-CSE-CIC-IDS2018-v2 (zip 612 MB, CSV 3,2 GB): <https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848>
  - NF-ToN-IoT-v2 (zip 168 MB, CSV 2,7 GB): <https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5>
- File zip có dạng BagIt: file CSV nằm trong thư mục `data/` bên trong. Kiểm tra file sau khi giải nén bằng `sha1sum -c manifest-sha1.txt`, chạy trong thư mục vừa giải nén.
- Phải đúng **bản NetFlow v2** (45 cột, có `Label` và `Attack`), không phải v1 hay v3. Nếu thấy khoảng 80 cột (CICFlowMeter) hoặc nhiều file chia theo ngày, đó là bản gốc, sai bộ.
- Nếu file giải nén có tên khác, sửa `RAW_FILES` trong `src/config.py`, không đổi tên ở chỗ khác.
- File CIC-2018 rất lớn (vài GB): đọc bằng `data.scan_raw()` (Polars, đọc lười), không dùng `pd.read_csv` cho cả file.

## 2. Dữ liệu đã xử lý → `data/processed/{unsw|cic2018|toniot}.parquet`

Tạo bằng `make data` (hai bộ chính); ToN-IoT tạo riêng bằng `python scripts/01_prepare_data.py --dataset toniot`. Các bộ dùng chung một schema:

| Cột | Ý nghĩa |
|---|---|
| `row_id` | số thứ tự dòng 0..n-1; file chia và file dự đoán tham chiếu theo cột này |
| các cột NetFlow | cột đặc trưng gốc, trừ các cột trong `configs/features.yaml → drop` |
| `Attack` | tên tấn công gốc |
| `label_bin` | 0 = Benign, 1 = tấn công |
| `label_family` | họ tấn công chung (`configs/label_mapping.yaml`) |

Ngoài các cột trên, file còn giữ cột `Label` gốc (0/1, trùng với `label_bin`); cột này nằm trong `preprocessing.NON_FEATURE_COLS` nên không bao giờ được dùng làm đặc trưng.

Dữ liệu đã xử lý **vẫn còn bản ghi trùng lặp**: kịch bản S1 cần chúng. Việc khử trùng lặp nằm trong file chia (S2, S3, S4 đánh dấu bản trùng là `drop`).

Kích thước và cách lấy mẫu (`N_SUBSAMPLE` trong `scripts/01_prepare_data.py`):

| Bộ | File gốc | Đã xử lý | Tỉ lệ trùng lặp |
|---|---|---|---|
| UNSW | 2.390.275 flow | giữ toàn bộ, 70 MB | 69,38% |
| CIC-2018 | 18.893.708 flow | giữ toàn bộ (từ C6) | 89,23% (2.035.760 flow phân biệt) |
| ToN-IoT (C8) | 16.940.496 flow | giữ toàn bộ | 88,97% |

- Từ C6, CIC-2018 cũng giữ toàn bộ. `make data` nạp cả file: trên Colab bước này mất 69 giây, RAM đỉnh 12,9 GiB (ước tính trước khi chạy là khoảng 17 GiB); các bước sau cần nhiều hơn, tới 24,5 GiB khi train S1. Vì vậy chạy trên Colab High-RAM (README, mục chạy lại toàn bộ trên Google Colab).
- Máy ít RAM vẫn tạo được mẫu như trước C6: `python scripts/01_prepare_data.py --dataset cic2018 --subsample 1000000`.
  - Lấy mẫu phân tầng theo cột `Attack` (`data.subsample_stratified`, seed 42). Loại tấn công nào có không quá 10.000 flow thì giữ hết. Loại lớn hơn được ít nhất 10.000 flow; phần ngân sách còn lại chia cho các loại lớn theo đúng tỉ lệ của chúng.
  - Với 1 triệu flow, Benign chiếm 83,4% mẫu (88,0% trong file gốc), tỉ lệ trùng lặp trên mẫu là 77,44%.
  - Mẫu có ít bản trùng hơn file gốc: Benign chỉ được bốc 5%, nên hiếm khi hai bản sao của cùng một flow Benign cùng được chọn.
  - `make data` in bảng số flow của từng loại trước và sau khi lấy mẫu. Khi giữ toàn bộ, `make data` in số flow của từng loại.

Cách làm sạch (`data.clean`, dùng chung cho cả hai bộ):

- Cột số đọc dạng Float64 (`data.scan_raw`), vì nhiều trường NetFlow vượt giới hạn Int32.
- Bỏ cột IP nguồn, IP đích, cổng nguồn và `DNS_QUERY_ID` (`features.yaml → drop`); bỏ dòng thiếu `Label` hoặc `Attack`.
- `DNS_QUERY_ID` là mã ngẫu nhiên của từng truy vấn DNS, giống cổng nguồn với từng kết nối. Giữ lại thì hai flow DNS giống hệt nhau vẫn bị coi là khác nhau: tỉ lệ trùng lặp chỉ còn 63,83% ở UNSW và 52,16% ở file gốc CIC-2018, và ở S2 có 15,5% dòng test của UNSW (63,1% của CIC-2018) giống hệt một dòng train/cal, chỉ khác mã này.
- Ở cột đặc trưng số: ±inf đổi thành NaN, mọi NaN điền 0. Không bỏ dòng để tỉ lệ các lớp không bị lệch; không điền trung bình hay trung vị vì gây rò rỉ trước khi chia train/test.
- Giá trị hữu hạn nhưng cực lớn được giữ nguyên: ở CIC-2018 có 59 dòng (52 dos, 7 benign) có `SRC_TO_DST_SECOND_BYTES` vượt giới hạn float32, lớn nhất 6,6e304 (tốc độ tính khi thời lượng gần bằng 0). Pipeline tiền xử lý lo phần này: `kind="distance"` lấy log1p; `kind="tree"` chặn trên ở `preprocessing.FLOAT32_MAX`, vì cây của sklearn và XGBoost ép dữ liệu về float32 và báo lỗi khi gặp giá trị vượt.
- `make data` in ra số giá trị ±inf, NaN theo từng cột và tỉ lệ trùng lặp: chép các số này vào báo cáo (Bảng 2.2).

## 3. File chia → `data/splits/{bộ}_{kịch bản}.parquet`

> Số của CIC-2018 trong mục này là của toàn bộ 18.893.708 flow (lần chạy lại C6 trên Colab). Trước C6 các số này tính trên mẫu 1 triệu flow.

Tạo bằng `make splits`. Hai cột: `row_id` và `split` ∈ {`train`, `cal`, `test`, `drop`}.

- `cal`: 20% flow Benign tách từ tập train, không dùng để train, chỉ dùng cho conformal (B11).
- `drop`: dòng bị loại, ví dụ bản trùng lặp.
- S4 chỉ cần file của bộ dùng để train; tập test là toàn bộ bộ còn lại, trừ các dòng `drop` trong file S4 của bộ đó. Dùng `splits.load_scenario()` để lấy đúng train / cal / test cho mọi kịch bản.

Cách chia (`src/splits.py`, seed 42):

| Kịch bản | Cách chia |
|---|---|
| S1 | 70/30 phân tầng theo `label_family`, giữ nguyên bản trùng lặp |
| S2 | khử trùng lặp, rồi 70/30 phân tầng theo `label_family` |
| S3-<họ> | khử trùng lặp; toàn bộ họ bị giấu vào test; Benign chia 70/30 giống hệt S2; các họ tấn công khác vào train hết. Tập test chỉ gồm họ bị giấu và Benign (kế hoạch mục 4.2) |
| S4 | khử trùng lặp, mọi dòng còn lại vào train |

- Bản trùng lặp: hai flow giống hệt nhau ở mọi đặc trưng mô hình nhìn thấy và ở `label_family` (`splits.dedup_columns`). Mỗi nhóm giữ dòng đầu tiên. Khoá này khác cột `Attack` dùng ở bảng mục 2 nên kết quả hơi khác: UNSW 69,42%; CIC-2018 vẫn 89,23% nhưng còn 2.035.337 flow phân biệt (2.035.760 ở mục 2).
- Sau mọi cách chia: 20% Benign ở train chuyển sang `cal` (`splits.add_calibration`).
- Mỗi lớp được chia bằng một luồng ngẫu nhiên riêng, nên Benign (train, cal, test) ở S2 và mọi S3-<họ> là đúng cùng các dòng: FPR của các kịch bản này so sánh trực tiếp được.

Số dòng (`make splits` in ra bảng này):

| Bộ | Kịch bản | train | cal | test | drop |
|---|---|---|---|---|---|
| UNSW | S1 | 1.351.862 | 321.331 | 717.082 | 0 |
| UNSW | S2 | 414.924 | 96.678 | 219.258 | 1.659.415 |
| UNSW | S4 | 592.748 | 138.112 | (2.035.337 dòng của CIC-2018) | 1.659.415 |
| CIC-2018 | S1 | 10.896.616 | 2.328.979 | 5.668.113 | 0 |
| CIC-2018 | S2 | 1.208.939 | 215.797 | 610.601 | 16.858.371 |
| CIC-2018 | S4 | 1.727.055 | 308.282 | (730.860 dòng của UNSW) | 16.858.371 |

Kiểm tra trên file thật: ở S2, S3, S4 không còn bản trùng, và ở S2, S3 không dòng test nào trùng một dòng train/cal; ở S1, 70,25% dòng test của UNSW (90,93% của CIC-2018) có bản sao y hệt trong train/cal. Giữa hai bộ (S4) chỉ có 10 vectơ đặc trưng xuất hiện ở cả hai bộ (4 cùng `label_bin`, 6 khác), không đáng kể so với 730.860 và 2.035.337 dòng.

**Họ bị giấu ở S3** (`S3_FAMILIES` trong `scripts/02_make_splits.py`). Tiêu chí: còn ít nhất 1.000 flow sau khi khử trùng lặp, để Detection Rate trên họ đó có sai số chuẩn không quá khoảng 1,6 điểm phần trăm. Cột cuối: tỉ lệ flow của họ (khi bị giấu) có đặc trưng giống hệt một flow ở train/cal. Hai trường hợp có ý nghĩa ngược nhau:

- Giống một flow của họ tấn công khác (mọi họ trừ `other` của CIC-2018): flow vẫn bị bắt như một họ đã biết, nên Detection Rate trên họ có tỉ lệ này cao là con số lạc quan.
- Giống một flow Benign (chỉ `other` của CIC-2018, tức Infilteration): không mô hình nào phân biệt được các flow này với Benign, nên Detection Rate trên họ bị chặn trên, ở đây khoảng 63,6%. Ở UNSW chỉ có 4 flow tấn công giống hệt một flow Benign.

| Bộ | Họ | Flow sau khử trùng lặp | Chọn | Giống hệt một flow train/cal |
|---|---|---|---|---|
| UNSW | exploit-web | 31.835 | ✓ | 3,6% |
| UNSW | dos | 3.813 | ✓ | 20,4% |
| UNSW | other | 2.372 | | 28,5% |
| UNSW | recon | 1.495 | ✓ | 60,9% |
| UNSW | bot-backdoor | 786 | quá ít | 69,5% |
| CIC-2018 | dos | 453.393 | ✓ | 0,4% |
| CIC-2018 | other (Infilteration) | 23.138 | ✓ | 36,4% (với Benign) |
| CIC-2018 | bruteforce | 14.720 | ✓ (SSH 14.701, FTP 19) | 0,0% |
| CIC-2018 | exploit-web | 2.206 | | 87,9% (với dos) |
| CIC-2018 | bot-backdoor | 472 | quá ít | 0,0% |

CIC-2018 thay `bot-backdoor` của bản nháp bằng `other`: đủ lớn, và không trùng đặc trưng với họ tấn công nào. Còn `exploit-web` phần lớn trông y hệt DDoS-HOIC nên giấu đi vẫn không phải zero-day thật. Khi đọc kết quả S3-other, so Detection Rate với mức trần khoảng 63,6% chứ không phải 100%.

### ToN-IoT, bộ thứ ba của S4 (C8)

ToN-IoT chỉ có file chia S4: `python scripts/02_make_splits.py --dataset toniot`. Mọi chiều train → test trên ba mạng lấy dữ liệu qua `src/cross.py`; `splits.load_scenario(..., "S4")` vẫn là S4 gốc hai chiều.

| Bộ | Kịch bản | train | cal | drop |
|---|---|---|---|---|
| ToN-IoT | S4 | 1.709.855 | 152.922 | 15.077.719 |

- Sau khử trùng lặp còn 1.862.777 flow, 58,95% là tấn công (UNSW 5,5%, CIC-2018 24,3%). PR-AUC của một mô hình đoán ngẫu nhiên bằng đúng tỉ lệ này, nên khi so giữa các mạng phải dùng ROC-AUC.
- Theo họ: benign 764.611 · exploit-web 336.025 · recon 292.624 · dos 284.503 · bruteforce 180.742 · other 3.591 · bot-backdoor 681.
- 2.766 vectơ đặc trưng vừa mang nhãn Benign vừa mang nhãn tấn công, trong 1.853.353 vectơ phân biệt.
- Flow trùng y hệt giữa hai mạng rất ít, nên S4 không bị rò rỉ: ToN-IoT và UNSW chung 5 vectơ đặc trưng, ToN-IoT và CIC-2018 chung 3.032 vectơ (dưới 0,2% mỗi mạng).
- ToN-IoT và UNSW-NB15 đều do UNSW Canberra dựng, và cả ba bộ đều được đổi sang NetFlow bằng nProbe: kết luận rút ra từ ba bộ này chưa chắc đúng cho mạng khác.

## 4. Chia sẻ qua Kaggle

1. Tạo một Kaggle Dataset riêng tư chứa hai thư mục `processed/` và `splits/`, thêm người kia làm cộng tác viên. Mỗi lần dữ liệu thay đổi thì tải lên phiên bản mới.
   - Tải lên dạng zip có sẵn thư mục ở gốc, Kaggle tự giải nén và giữ nguyên thư mục. Tải từng file lẻ thì file nằm thẳng ở gốc dataset, sai đường dẫn.
   - Tạo zip: `python -m zipfile -c data/kaggle_splits.zip data/splits` (tương tự với `data/processed`).
2. Trong notebook Kaggle, gắn dataset rồi đặt biến môi trường **trước khi** import `src`:

```python
import os
os.environ["IDS_DATA_DIR"] = "/kaggle/input/<tên-dataset>"
os.environ["IDS_RESULTS_DIR"] = "/kaggle/working/results"
```

## 5. Flow đối kháng cho B12 → `data/processed/adv_{bộ}.parquet`

Tạo bằng `make attack` (A12, `scripts/05_run_adversarial.py`); nằm trong `processed/` nên được tải lên Kaggle cùng thư mục này. Mẫu: 1.000 flow tấn công của tập test S2 mà SVM, RF và XGBoost đều phát hiện đúng (chọn ngẫu nhiên, seed 42). Mỗi flow bị tấn công greedy nhắm vào XGBoost với mọi cặp (threat, ε): 2 threat × 5 giá trị ε = 10.000 dòng mỗi bộ, gồm cả flow né được lẫn không né được.

| Cột | Ý nghĩa |
|---|---|
| `row_id` | dòng gốc trong `data/processed/{bộ}.parquet`; giá trị trước khi bị tấn công tra theo cột này |
| `Attack` | tên tấn công gốc |
| `y_true` | họ tấn công thật (`label_family`). Mọi dòng đều là tấn công (`label_bin` = 1) |
| `threat` | `volume`: chỉ tăng byte, số gói, thời lượng chiều gửi; `stack`: thêm TTL ban đầu và cửa sổ TCP của máy gửi (`src/attacks.py`, notebook A04 mục 1) |
| `eps` | ε ∈ {0; 0,05; 0,1; 0,2; 0,5}: mỗi cột độ lớn tăng tối đa (1 + ε) lần |
| `evaded` | True nếu XGBoost dự đoán Benign trên flow đã sửa: **lọc cột này để lấy các flow đã né** |
| `y_clf_pred` | nhãn XGBoost dự đoán trên flow đã sửa (`benign` khi `evaded`) |
| `score` | attack_score của XGBoost trên flow đã sửa (1 − P(Benign)) |
| `queries` | số lần tấn công hỏi mô hình cho flow này, kể cả lần hỏi flow gốc |
| 39 cột đặc trưng | giá trị thô sau tấn công (float), đúng tên và thứ tự của `preprocessing.feature_columns` |

- Một flow xuất hiện ở nhiều dòng, mỗi (threat, ε) một dòng. Với `volume` và ε = 0, flow giữ nguyên và không dòng nào `evaded`, vì mẫu chỉ gồm flow đã bị phát hiện.
- Không lưu trong `results/preds/`: các script của B đọc mọi file ở đó như dự đoán của một mô hình.
- B12 đọc file này bằng `python scripts/05_run_adversarial.py --parts b12` (phần cuối của `make attack`): cho từng flow đi qua các bộ phát hiện bất thường → `results/metrics/b12_recapture.csv`, notebook B05 mục 3.
