# Dữ liệu

Thư mục này **không đưa lên Git** (trừ file README này). Hai người chia sẻ dữ liệu qua một Kaggle Dataset riêng tư (mục 4).

## 1. Dữ liệu gốc → `data/raw/`

| Bộ | Tên file mong đợi | Người phụ trách |
|---|---|---|
| NF-UNSW-NB15-v2 | `NF-UNSW-NB15-v2.csv` | A (A2) |
| NF-CSE-CIC-IDS2018-v2 | `NF-CSE-CIC-IDS2018-v2.csv` | B (B1) |

- Nguồn: trang NIDS Datasets (NetFlow) của Đại học Queensland, hoặc bản mirror trên Kaggle.
- Phải đúng **bản NetFlow v2** (45 cột, có `Label` và `Attack`). Nếu thấy khoảng 80 cột (CICFlowMeter) hoặc nhiều file chia theo ngày, đó là bản gốc, sai bộ.
- Nếu file giải nén có tên khác, sửa `RAW_FILES` trong `src/config.py`, không đổi tên ở chỗ khác.
- File CIC-2018 rất lớn (vài GB): đọc bằng `data.scan_raw()` (Polars, đọc lười), không dùng `pd.read_csv` cho cả file.

## 2. Dữ liệu đã xử lý → `data/processed/{unsw|cic2018}.parquet`

Tạo bằng `make data`. Hai bộ dùng chung một schema:

| Cột | Ý nghĩa |
|---|---|
| `row_id` | số thứ tự dòng 0..n-1; file chia và file dự đoán tham chiếu theo cột này |
| các cột NetFlow | cột đặc trưng gốc, trừ các cột trong `configs/features.yaml → drop` |
| `Attack` | tên tấn công gốc |
| `label_bin` | 0 = Benign, 1 = tấn công |
| `label_family` | họ tấn công chung (`configs/label_mapping.yaml`) |

Dữ liệu đã xử lý **vẫn còn bản ghi trùng lặp**: kịch bản S1 cần chúng. Việc khử trùng lặp nằm trong file chia (S2, S3, S4 đánh dấu bản trùng là `drop`).

Cách làm sạch (`data.clean`, dùng chung cho cả hai bộ):

- Cột số đọc dạng Float64 (`data.scan_raw`), vì nhiều trường NetFlow vượt giới hạn Int32.
- Bỏ cột IP nguồn, IP đích, cổng nguồn; bỏ dòng thiếu `Label` hoặc `Attack`.
- Ở cột đặc trưng số: ±inf đổi thành NaN, mọi NaN điền 0. Không bỏ dòng để tỉ lệ các lớp không bị lệch; không điền trung bình hay trung vị vì gây rò rỉ trước khi chia train/test.
- `make data` in ra số giá trị ±inf, NaN theo từng cột và tỉ lệ trùng lặp: chép các số này vào báo cáo (Bảng 2.2).

## 3. File chia → `data/splits/{bộ}_{kịch bản}.parquet`

Tạo bằng `make splits`. Hai cột: `row_id` và `split` ∈ {`train`, `cal`, `test`, `drop`}.

- `cal`: 20% flow Benign tách từ tập train, không dùng để train, chỉ dùng cho conformal (B11).
- `drop`: dòng bị loại, ví dụ bản trùng lặp.
- S4 chỉ cần file của bộ dùng để train; tập test là toàn bộ bộ còn lại, trừ các dòng `drop` trong file S4 của bộ đó. Dùng `splits.load_scenario()` để lấy đúng train / cal / test cho mọi kịch bản.

## 4. Chia sẻ qua Kaggle

1. Tạo một Kaggle Dataset riêng tư chứa hai thư mục `processed/` và `splits/`, thêm người kia làm cộng tác viên. Mỗi lần dữ liệu thay đổi thì tải lên phiên bản mới.
2. Trong notebook Kaggle, gắn dataset rồi đặt biến môi trường **trước khi** import `src`:

```python
import os
os.environ["IDS_DATA_DIR"] = "/kaggle/input/<tên-dataset>"
os.environ["IDS_RESULTS_DIR"] = "/kaggle/working/results"
```
