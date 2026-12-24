# Đề tài: Phân tích hành vi mạng và phát hiện xâm nhập (IDS)

Bài tập lớn Machine Learning. Câu hỏi trung tâm: **Accuracy 99% có thật không?** Nhóm đánh giá khả năng tổng quát của IDS trên hai bộ dữ liệu NetFlow, trước tấn công chưa biết (zero-day) và trước tấn công đối kháng.

| Thành viên | Vai trò | Phụ trách chính |
|---|---|---|
| A: ……………… | Có giám sát và Độ bền | NF-UNSW-NB15-v2, tiền xử lý, bộ phân loại, SHAP, tấn công đối kháng |
| B: ……………… | Không giám sát và Tổng quát hoá | NF-CSE-CIC-IDS2018-v2, kịch bản S1–S4, bộ phát hiện bất thường, hệ lai, conformal |



## Cấu trúc thư mục

```
├── README.md, requirements.txt, Makefile, pytest.ini, .gitignore
├── configs/            label_mapping.yaml, features.yaml (cấu hình dùng chung, chốt ở C1)
├── data/               KHÔNG lên Git: raw/, processed/, splits/   (xem data/README.md)
├── src/                code dùng lại
│   ├── config.py       đường dẫn, seed, tên cột
│   ├── data.py         đọc, làm sạch, ánh xạ nhãn
│   ├── preprocessing.py
│   ├── splits.py       4 kịch bản S1–S4
│   ├── models/         classifiers.py (A), anomaly.py (B), hybrid.py (B)
│   ├── evaluate.py, conformal.py, explain.py, shift.py, attacks.py
│   ├── cross.py        S4 trên ba mạng (C8)
│   ├── tracking.py     lưu dự đoán, ghi nhật ký thí nghiệm
│   └── plots.py        style và lưu hình
├── scripts/            01 → 06: chạy toàn bộ quy trình không cần notebook; 07: S4 trên ba mạng (C8)
├── notebooks/          A01–A04 (A), B01–B05 (B), C01 tổng hợp (B)
├── tests/              kiểm tra tự động: rò rỉ dữ liệu, ràng buộc tấn công, quy ước tên
├── results/            preds/, models/, shap/ (KHÔNG lên Git); metrics/, figures/, logs/ (có lên Git)
├── docs/               kế hoạch, phân công, sơ đồ
├── report/
└── slides/
```


## Cài đặt

```bash
python -m venv .venv                    # cần Python >= 3.12
source .venv/bin/activate               # Windows: .venv\Scripts\activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu   # chỉ khi máy không có GPU
pip install -r requirements-lock.txt    # đúng các phiên bản cả nhóm đã chốt
make test                               # test của hàm chưa cài đặt sẽ được bỏ qua (skipped)
```

Nếu chỉ có Python cũ hơn 3.12 (ví dụ một số môi trường Kaggle), cài bằng `requirements.txt`. Thêm thư viện mới: ghi vào `requirements.txt`, cài, rồi tạo lại `requirements-lock.txt` bằng `pip freeze` (giữ phần chú thích đầu file và điều kiện Linux ở dòng `nvidia-nccl-cu13`), commit cả hai file.

## Dữ liệu

Xem [`data/README.md`](data/README.md): tên file cần tải, schema của dữ liệu đã xử lý, cách chia sẻ qua Kaggle Dataset.

## Chạy

```bash
make test       # kiểm tra tự động; test của hàm chưa cài đặt sẽ được bỏ qua
make data       # bước 1: CSV gốc → data/processed/        (A2, B1)
make splits     # bước 2: tạo S1–S4 → data/splits/          (B4)
make classify   # bước 3: bộ phân loại                     (A6–A8)
make imbalance  # so sánh cách xử lý mất cân bằng ở S2     (A7)
make tune       # tune XGBoost ở S2 bằng Optuna             (A8)
make shap       # giá trị SHAP của XGBoost ở S1, S4        (A9)
make ablation   # bỏ từng nhóm cột lối tắt, train lại      (A10)
make cases      # case study các ca bỏ sót của XGBoost ở S2 (A11)
make anomaly    # bước 4: bộ phát hiện bất thường, hệ lai   (B5, B7, B8, B11)
make attack     # bước 5: tấn công đối kháng               (A12, A13, B12)
make report     # bước 6: bảng và hình chính                (B15)
make all        # chạy lại toàn bộ, từ bước 1 đến bước 6     (C6)
make cross      # S4 trên ba mạng, không thuộc make all      (C8)
```

Bước 3 chạy được riêng một số kịch bản: `make classify SCENARIOS="S1 S2"` (A6), `make classify SCENARIOS="S3 S4"` (B8; `S3` là mọi `S3-<họ>`).

## Chạy lại toàn bộ trên Google Colab (C6)

Từ C6, CIC-2018 giữ toàn bộ 18,9 triệu flow thay vì mẫu 1 triệu. Riêng `make data` đã cần 12,9 GiB RAM, bước nặng nhất (train S1 của CIC-2018) cần 24,5 GiB, nên chạy trên Colab (bật High-RAM) thay vì laptop. Máy ít RAM vẫn tạo được mẫu như trước: `python scripts/01_prepare_data.py --dataset cic2018 --subsample 1000000`.

1. Mở notebook [`colab/run_all_colab.ipynb`](colab/run_all_colab.ipynb) trên Colab: `https://colab.research.google.com/github/LDH1401/IDS_Project_ML/blob/<nhánh>/colab/run_all_colab.ipynb`, thay `<nhánh>` bằng tên nhánh có code cần chạy (ghi ở biến `BRANCH` trong ô 1).
2. Runtime → Change runtime type: chọn CPU, bật High-RAM.
3. Runtime → Run all, cho phép truy cập Google Drive.

Notebook tự làm các việc sau:

- Lấy code từ GitHub.
- Cài đúng các phiên bản trong `requirements-lock.txt` vào một venv riêng.
- Tải CSV gốc từ trang của ĐH Queensland và kiểm tra SHA-1.
- Chạy `python scripts/run_all.py`: pytest, mọi bước của `make all` (tách theo bộ dữ liệu và kịch bản), rồi chạy lại 12 notebook.

Dữ liệu đã xử lý, kết quả, log và notebook đã chạy lưu trên Drive, ở `MyDrive/IDS_Project_ML_C6/`. Bị ngắt giữa chừng thì Run all lại: các bước đã xong được bỏ qua. Lượt chạy C6 trên Colab Pro (12 nhân ảo, 53 GiB RAM, không GPU) xong 42 bước trong 10 giờ 21 phút, chưa kể cài thư viện và tải CSV gốc; bước lâu nhất là `ablation` của CIC-2018 (2 giờ 42 phút). Khi xong, notebook đóng gói bảng, hình, log và notebook đã chạy vào `ket_qua_C6.zip`. Bảng, hình, log và notebook đã chạy trong repo (`results/metrics/`, `results/figures/`, `results/logs/`, `notebooks/`) là của lượt chạy này.

`scripts/run_all.py` cũng chạy được trên máy khác đủ RAM:

- `python scripts/run_all.py --list`: xem các bước và trạng thái.
- `--only`, `--from`, `--until`, `--force`, `--rerun`: chọn bước để chạy (xem đầu file).

## Chạy lại TabPFN và Autoencoder trên GPU của Colab (A14, B14)

`scripts/03_run_tabpfn.py` và `scripts/04_run_autoencoder.py` tự chọn cấu hình theo máy:

- Không có GPU (profile `cpu`): chạy như lượt C6.
- Có GPU (profile `gpu`):
  - TabPFN chấm trên cả tập test S2, với 4 lượt ensemble và 3 tập con mỗi cỡ. Có thêm cỡ 50.000 dòng; bước kiểm tra chạy 8 lượt ensemble ở cỡ này.
  - Autoencoder train trên tối đa 2 triệu flow Benign, rồi chọn một trong 8 ứng viên (4 cấu hình × 2 kiểu điểm) chỉ bằng dữ liệu train.

Đầu mỗi script ghi chi tiết; `--device cpu` ép chạy như lượt C6.

Notebook [`colab/gpu_tabpfn_autoencoder_colab.ipynb`](colab/gpu_tabpfn_autoencoder_colab.ipynb) chạy lại riêng các bước `autoencoder`, `tabpfn-unsw`, `tabpfn-cic2018`, `nb-A05`, `nb-B06` trên runtime GPU:

- Nó dùng lại dữ liệu và dự đoán của lượt C6 trên Drive (`MyDrive/IDS_Project_ML_C6/`).
- Nó cài torch bản CUDA thay cho bản CPU.
- Kết quả được đóng gói vào `ket_qua_GPU.zip`.

Cách mở giống notebook C6 (thay tên file trong đường dẫn). Chọn runtime GPU A100 hoặc L4 (T4 quá chậm cho lượt này) và bật High-RAM. Lượt chạy ngày 23/12 trên A100 mất 1 giờ 27 phút (Autoencoder 39 phút, TabPFN 14 phút cho UNSW và 33 phút cho CIC-2018); trên L4 ước lượng khoảng 2,5 giờ.

Bị ngắt thì Run all lại:

- Nhờ `run_all.py --rerun gpu-1`, các bước đã xong trong lượt này được bỏ qua.
- Bước TabPFN đang dở thì chạy tiếp từ lần train cuối đã ghi.

## S4 trên ba mạng: thêm NF-ToN-IoT-v2 (C8)

S4 gốc chỉ có hai chiều (UNSW ↔ CIC-2018), nên khi một nhóm cột gây hại ở S4 thì không biết đó là lối tắt riêng của một mạng hay chuyện chung của dữ liệu giả lập. Phần này thêm mạng thứ ba, chỉ dùng cho S4:

- **Sáu chiều**: train trên một mạng, test trên từng mạng còn lại.
- **Ba lượt train trên hai mạng**, test trên mạng thứ ba. Mỗi mạng góp cùng số flow Benign và cùng số flow tấn công; nếu gộp nguyên, tỉ lệ tấn công của các mạng khác nhau (5,5%, 24,3%, 59,0%) nên mô hình đoán được nhãn chỉ bằng cách nhận ra flow thuộc mạng nào.

Mỗi nhóm cột trong `features.yaml → shortcut_candidates` được xét bằng hai bằng chứng (`src/cross.py`):

1. **Quy tắc.** Một cây quyết định nhỏ chỉ thấy nhóm cột đó, train trên một mạng. Nhóm "tách tốt" khi ROC-AUC trong chính mạng đó từ 0,70 trở lên; quy tắc "chuyển được" khi ROC-AUC trên mạng khác từ 0,60 trở lên.
2. **Mô hình.** Bỏ nhóm cột khỏi XGBoost thì ROC-AUC trên mạng khác tăng hay giảm, so theo cặp trên 5 tập con của tập train như A10.

| Kết quả ở bằng chứng 1 | Phân loại |
|---|---|
| Chỉ một mạng tách tốt, quy tắc không chuyển được | lối tắt riêng của một mạng |
| Quy tắc chỉ chuyển được giữa các mạng cùng phòng thí nghiệm (UNSW-NB15 và ToN-IoT đều do UNSW Canberra dựng) | lối tắt riêng của từng phòng thí nghiệm |
| Từ hai mạng trở lên tách tốt, không quy tắc nào chuyển được | lối tắt mang tính hệ thống |
| Từ hai mạng trở lên tách tốt, quá nửa số quy tắc chuyển được sang mọi mạng kia | tín hiệu chung, nên giữ |

Không mạng nào tách tốt thì ghi "yếu ở mọi mạng"; các trường hợp còn lại ghi "chưa rõ". Các ngưỡng và quy tắc này được chốt trong code trước khi có kết quả. Bằng chứng 2 đứng cạnh để đối chiếu; hai bằng chứng trái nhau thì phải nêu ra khi viết nhận xét.

Chạy trên Colab bằng notebook [`colab/s4_ba_mang_colab.ipynb`](colab/s4_ba_mang_colab.ipynb): chọn CPU, bật High-RAM, Run all; cách mở giống notebook C6. Notebook tải cả ba CSV gốc và lưu mọi thứ ở `MyDrive/IDS_Project_ML_C8/` (cần khoảng 1,5–2 GiB trên Drive), ước tính 4–5 giờ, bị ngắt thì Run all lại. Khi xong, bảng, hình và log được đóng gói vào `ket_qua_C8.zip`.

Trên máy khác đủ RAM: tải CSV NF-ToN-IoT-v2 vào `data/raw/` rồi chạy `make cross`, tức `python scripts/run_all.py --set c8`. Lệnh này tạo lại dữ liệu đã xử lý và file chia S4 của cả ba bộ từ CSV gốc, nhưng không đổi file dự đoán, bảng hay hình của các nhiệm vụ khác; kết quả nằm ở `results/metrics/c8_*.csv`, `results/figures/c8_*.png` và các dòng task C8 trong `results/logs/experiments_A.csv`.

## Quy ước đặt tên

Trong mỗi phần của tên file chỉ dùng chữ, số và dấu gạch ngang. Dấu gạch dưới chỉ dùng để ngăn cách các phần.

| Thành phần | Quy ước | Ví dụ |
|---|---|---|
| Bộ dữ liệu | `unsw`, `cic2018`; `toniot` chỉ dùng ở C8 | |
| Kịch bản | `S1`, `S2`, `S3-<họ>`, `S4`. Với S4, tên bộ là **bộ dùng để train** | `S3-dos`; `unsw_S4` = train UNSW, test CIC |
| Mô hình | `lr`, `nb`, `knn`, `dt`, `svm`, `rf`, `xgb`, `iforest`, `ocsvm`, `lof`, `kmeans`, `hybrid` | |
| File chia | `data/splits/{bộ}_{kịch bản}.parquet` | `unsw_S3-dos.parquet` |
| File dự đoán | `results/preds/{bộ}_{kịch bản}_{mô hình}.parquet` | `unsw_S3-dos_hybrid.parquet` |
| Hình | `results/figures/{mã nhiệm vụ}_{nội dung}.png` | `a12_recall-vs-eps.png` |
| Nhánh Git | `{mã nhiệm vụ}-{nội dung}` | `a6-classifiers`, `b8-s3-s4` |
| Commit | `[mã nhiệm vụ] mô tả` | `[B4] thêm S3 cho từng họ tấn công` |

## Ai phụ trách file nào

| | File chính |
|---|---|
| **A** | `src/config.py`, `src/data.py`, `src/preprocessing.py`, `src/models/classifiers.py`, `src/explain.py`, `src/attacks.py`, `src/cross.py`, `tests/test_preprocessing.py`, `tests/test_attacks.py`, `tests/test_cross.py`, script 01, 03, 05, 07, notebook A01–A04 |
| **B** | `src/splits.py`, `src/models/anomaly.py`, `src/models/hybrid.py`, `src/evaluate.py`, `src/conformal.py`, `src/shift.py`, `src/tracking.py`, `src/plots.py`, `tests/test_splits.py`, `tests/test_tracking.py`, `tests/test_evaluate.py`, script 02, 04, 06, notebook B01–B05 và C01 |
| **Chung** | `README.md`, `configs/`, `Makefile`, `requirements.txt`, `pytest.ini`, `.gitignore` |

Người không phụ trách muốn sửa một file thì tạo nhánh riêng và nhờ người phụ trách review.

## Quy tắc làm việc

- Code dùng lại đặt trong `src/`. Notebook chỉ để khám phá, phân tích và vẽ hình, luôn import từ `src`, không định nghĩa lại hàm.
- Mỗi người chỉ sửa notebook có tiền tố của mình (`A..`, `B..`), nên không bao giờ xung đột file `.ipynb`. Được giữ output trong notebook để thầy xem kết quả ngay trên GitHub.
- Mỗi nhiệm vụ một nhánh Git; người còn lại review trước khi merge vào `main`. Chạy `make test` trước khi merge.
- Mọi thí nghiệm ghi bằng `tracking.log_experiment(...)`, kể cả thí nghiệm thất bại. Nhật ký tách theo người (`results/logs/experiments_A.csv`, `experiments_B.csv`) để không xung đột.
- Hình lưu bằng `plots.save_fig(fig, "a12_recall-vs-eps")` để tên file đúng quy ước.
- Không ghi token, mật khẩu vào code hay notebook. Trên Kaggle dùng Kaggle Secrets.

## Bắt đầu với Git

```bash
git init
git add .
git commit -m "[A1] khởi tạo cấu trúc repo"
git branch -M main
git remote add origin <url-repo-của-nhóm>
git push -u origin main
```
