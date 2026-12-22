# B14 — Autoencoder (PyTorch) so với Isolation Forest xuyên suốt S1 → S4

> Tài liệu giải thích phần **B14 (tuỳ chọn · R4)**: cài đặt **mạng nơ-ron học sâu không giám sát Autoencoder** bằng PyTorch, đặt song song với `Isolation Forest` trên cả 12 kịch bản (`S1`, `S2`, `6×S3`, `S4`), ghép Hệ lai 2 tầng với dự đoán `xgb` (bản `none`, A7) đã lưu của `make classify` (giống B7), kiểm chứng Conformal và đo thời gian chạy.
> File liên quan: [src/models/anomaly.py](../src/models/anomaly.py), [scripts/04_run_autoencoder.py](../scripts/04_run_autoencoder.py), [B06_autoencoder.ipynb](../notebooks/B06_autoencoder.ipynb), [b14_ae-vs-iforest.csv](../results/metrics/b14_ae-vs-iforest.csv), [b14_ae-selection.csv](../results/metrics/b14_ae-selection.csv), [b14_alert-rate-by-family.csv](../results/metrics/b14_alert-rate-by-family.csv), [b14_hybrid-ae-vs-iforest.csv](../results/metrics/b14_hybrid-ae-vs-iforest.csv), [b14_conformal-sweep.csv](../results/metrics/b14_conformal-sweep.csv), [b14_loss-curves.csv](../results/metrics/b14_loss-curves.csv).
> Số liệu dưới đây là của lượt chạy lại trên **GPU NVIDIA A100 40 GB** của Google Colab ngày 23/12 (notebook [colab/gpu_tabpfn_autoencoder_colab.ipynb](../colab/gpu_tabpfn_autoencoder_colab.ipynb), profile `gpu` của `scripts/04_run_autoencoder.py`), với toàn bộ hai bộ dữ liệu (CIC-2018 đủ 18,9 triệu flow). `Isolation Forest` và tầng 2 của hệ lai giữ nguyên như lượt C6 trên CPU. Mục 4.B so với lượt C6 (một cấu hình, CPU).

---

## 1. Lý thuyết Autoencoder phát hiện bất thường

Khác với `Isolation Forest` (dùng cây chia ngẫu nhiên để cô lập điểm thưa) hay `K-Means` (đo khoảng cách tới tâm cụm), **Autoencoder** học cách **nén rồi giải nén lại chính lưu lượng bình thường (`Benign`)**:

$$\hat{x} = D\bigl(E(x)\bigr), \qquad s_{\text{mse}}(x) = \frac{1}{d} \sum_{j=1}^{d} (x_j - \hat{x}_j)^2, \qquad s_{\text{scaled}}(x) = \frac{1}{d} \sum_{j=1}^{d} \frac{(x_j - \hat{x}_j)^2}{m_j}$$

với $m_j$ là MSE tái tạo của cột $j$ trên phần Benign dùng làm val (không dùng để train), không nhỏ hơn `0,01 ×` trung bình các $m_j$ (`SCALE_FLOOR`). Kiểu `scaled` để vài cột khó tái tạo không lấn át các cột còn lại.

- **Kiến trúc `Encoder – Bottleneck – Decoder`** (tầng ẩn $h_1, h_2$, latent $k$):
  - **Encoder:** `Linear(d, h1) → LayerNorm(h1) → ReLU → Dropout(0.1) → Linear(h1, h2) → ReLU → Linear(h2, k)`.
  - **Decoder:** `Linear(k, h2) → ReLU → Linear(h2, h1) → ReLU → Linear(h1, d)`.
  - Đầu vào: 39 đặc trưng sau tiền xử lý nhánh `distance` (`log1p` + `StandardScaler` + one-hot `PROTOCOL`, `L7_PROTO`), chặn biên `[-20, 20]` tránh giá trị cực đoan làm nổ gradient.
  - Lượt GPU thử 4 cấu hình `h1-h2/k`: `64-32/16` (cấu hình duy nhất của lượt C6), `64-32/8`, `128-64/16`, `128-64/32`; mỗi cấu hình chấm bằng 2 kiểu điểm, tức 8 ứng viên.
- **Huấn luyện (chỉ trên `Benign` của `train`, tuyệt đối không chạm `cal` hay `test`):**
  1. Giữ riêng 10% `Benign` của train (tối đa 200.000 dòng) cho bước chọn ứng viên (mục 2); phần còn lại là "Benign đưa vào" ở bảng mục 3. Autoencoder lấy ngẫu nhiên tối đa **2 triệu** dòng trong đó (`GPU_MAX_SAMPLES`; UNSW ít hơn nên dùng hết), rồi tách 10% làm val.
  2. `AdamW(lr=1e-3, weight_decay=1e-4)`, batch `2048`, `clip_grad_norm_(1.0)`. Learning rate giảm một nửa khi `val_mse` không giảm sau 3 epoch (`ReduceLROnPlateau`, thấp nhất `lr / 64`).
  3. **Early stopping** khi `val_mse` không giảm sau 8 epoch, khôi phục trọng số tốt nhất; trần `--epochs 200` chỉ để chặn trên.
- `score_samples` trả về **`−điểm`** (theo quy ước `sklearn`: càng cao càng bình thường), rồi `anomaly.anomaly_score` đổi dấu lại (càng cao càng bất thường) để ghép với `conformal_pvalues`.

---

## 2. Chọn ứng viên chỉ bằng dữ liệu train

Ở mỗi kịch bản, script chọn 1 trong 8 ứng viên mà không dùng `cal` hay `test`:

1. Ngưỡng của mỗi ứng viên: phân vị `1 − α` điểm của nó trên phần `Benign` giữ lại (tức FPR `α = 1%`, như conformal).
2. Đo DR trên các họ tấn công có trong train của chính kịch bản đó (mỗi họ tối đa 20.000 dòng; họ có dưới 50 dòng không tính). Ở `S3-<họ>`, họ bị giấu không có trong train nên không ảnh hưởng tới việc chọn.
3. Chọn ứng viên có **DR trung bình các họ** cao nhất: mỗi họ nặng như nhau, để tầng 1 bắt được nhiều kiểu tấn công chứ không chỉ họ đông nhất.

`Benign` của train ở mọi `S3-<họ>` trùng hệt S2, nên các mạng chỉ train một lần ở S2; bước chọn thì làm lại ở mỗi S3. Tổng cộng 24 mạng (4 cấu hình × 3 tập train S1, S2, S4 × 2 bộ), train hết **32 phút** trên A100.

| Bộ · Kịch bản | Ứng viên được chọn | DR trung bình các họ (train) | Cấu hình lượt C6 (`64-32/16 mse`) | Kém nhất trong 8 | Các họ được tính |
|---|---|---:|---:|---:|---|
| `unsw · S1` | `64-32/8 scaled` | 0,974 | 0,965 | `128-64/32 mse` (0,925) | bot-backdoor, dos, exploit-web, other, recon |
| `unsw · S2` | `128-64/32 scaled` | 0,699 | 0,570 | `64-32/16 mse` (0,570) | bot-backdoor, dos, exploit-web, other, recon |
| `unsw · S3-dos` | `128-64/16 scaled` | 0,718 | 0,573 | `64-32/16 mse` (0,573) | bot-backdoor, exploit-web, other, recon |
| `unsw · S3-exploit-web` | `128-64/32 scaled` | 0,732 | 0,564 | `64-32/16 mse` (0,564) | bot-backdoor, dos, other, recon |
| `unsw · S3-recon` | `64-32/8 scaled` | 0,704 | 0,594 | `64-32/16 mse` (0,594) | bot-backdoor, dos, exploit-web, other |
| `unsw · S4` | `64-32/8 scaled` | 0,697 | 0,568 | `64-32/16 mse` (0,568) | bot-backdoor, dos, exploit-web, other, recon |
| `cic2018 · S1` | `128-64/32 scaled` | 0,715 | 0,657 | `64-32/8 scaled` (0,534) | bot-backdoor, bruteforce, dos, exploit-web, other |
| `cic2018 · S2` | `128-64/32 mse` | 0,589 | 0,583 | `64-32/8 mse` (0,455) | bot-backdoor, bruteforce, dos, exploit-web, other |
| `cic2018 · S3-bruteforce` | `128-64/32 mse` | 0,486 | 0,479 | `64-32/8 mse` (0,327) | bot-backdoor, dos, exploit-web, other |
| `cic2018 · S3-dos` | `128-64/32 mse` | 0,536 | 0,529 | `64-32/8 mse` (0,369) | bot-backdoor, bruteforce, exploit-web, other |
| `cic2018 · S3-other` | `128-64/32 mse` | 0,719 | 0,716 | `64-32/8 mse` (0,559) | bot-backdoor, bruteforce, dos, exploit-web |
| `cic2018 · S4` | `128-64/16 mse` | 0,583 | 0,549 | `64-32/16 scaled` (0,429) | bot-backdoor, bruteforce, dos, exploit-web, other |

- **UNSW:** kiểu điểm `scaled` luôn được chọn. Cấu hình của lượt C6 (`64-32/16 mse`) kém nhất trong 8 ứng viên ở mọi kịch bản trừ S1.
- **CIC-2018:** `mse` được chọn ở mọi kịch bản trừ S1, kiến trúc `128-64/32` ở 5/6 kịch bản; cấu hình của lượt C6 gần tốt nhất (S2: `0,583` so với `0,589`).
- FPR trên phần `Benign` giữ lại của mọi ứng viên được chọn là `1,00%`.

---

## 3. Huấn luyện: epoch, thời gian (`b14_loss-curves.csv`, `b14_ae-selection.csv`)

| Bộ · tập train | Cấu hình | Benign đưa vào | Epoch tốt nhất / đã chạy | Thời gian train (giây) |
|---|---|---:|---:|---:|
| `unsw · S1` | `64-32/16` | 1.156.792 | 85 / 93 | 137,6 |
| `unsw · S1` | `64-32/8` | 1.156.792 | 72 / 80 | 114,2 |
| `unsw · S1` | `128-64/16` | 1.156.792 | 31 / 39 | 58,1 |
| `unsw · S1` | `128-64/32` | 1.156.792 | 103 / 111 | 159,8 |
| `unsw · S2` | `64-32/16` | 348.042 | 113 / 121 | 51,9 |
| `unsw · S2` | `64-32/8` | 348.042 | 116 / 124 | 52,4 |
| `unsw · S2` | `128-64/16` | 348.042 | 140 / 148 | 64,6 |
| `unsw · S2` | `128-64/32` | 348.042 | 93 / 101 | 45,0 |
| `unsw · S4` | `64-32/16` | 497.202 | 124 / 132 | 80,9 |
| `unsw · S4` | `64-32/8` | 497.202 | 104 / 112 | 69,6 |
| `unsw · S4` | `128-64/16` | 497.202 | 116 / 124 | 76,7 |
| `unsw · S4` | `128-64/32` | 497.202 | 99 / 107 | 66,6 |
| `cic2018 · S1` | `64-32/16` | 9.115.918 | 23 / 31 | 94,3 |
| `cic2018 · S1` | `64-32/8` | 9.115.918 | 52 / 60 | 164,6 |
| `cic2018 · S1` | `128-64/16` | 9.115.918 | 23 / 31 | 96,2 |
| `cic2018 · S1` | `128-64/32` | 9.115.918 | 64 / 72 | 197,9 |
| `cic2018 · S2` | `64-32/16` | 776.870 | 29 / 37 | 37,0 |
| `cic2018 · S2` | `64-32/8` | 776.870 | 50 / 58 | 57,2 |
| `cic2018 · S2` | `128-64/16` | 776.870 | 17 / 25 | 26,3 |
| `cic2018 · S2` | `128-64/32` | 776.870 | 19 / 27 | 28,0 |
| `cic2018 · S4` | `64-32/16` | 1.109.813 | 27 / 35 | 50,4 |
| `cic2018 · S4` | `64-32/8` | 1.109.813 | 62 / 70 | 97,4 |
| `cic2018 · S4` | `128-64/16` | 1.109.813 | 19 / 27 | 39,9 |
| `cic2018 · S4` | `128-64/32` | 1.109.813 | 18 / 26 | 38,4 |

- Mọi mạng dừng nhờ early stopping trước trần 200 epoch (lâu nhất 148 epoch, epoch tốt nhất 17–140).
- **S2, cấu hình được chọn (`128-64/32`):** ở UNSW, `val_mse` tốt nhất `0,00108` ở epoch 93, thấp hơn `64,6%` so với ở epoch 20; learning rate đã giảm một nửa 5 lần. Ở CIC-2018, `val_mse` thấp nhất `0,00195` ở epoch 19 rồi tăng lại (`0,00262` ở epoch 27) nên dừng ở epoch 27.
- `val_mse < train_mse` vì **`Dropout(0.1)` chỉ bật lúc `model.train()`** và tắt khi đánh giá.
- "Benign đưa vào" là số dòng truyền vào `fit`; ở `cic2018 · S1` (9,1 triệu dòng, phần lớn là bản trùng lặp) Autoencoder chỉ train trên mẫu 2 triệu dòng.

---

## 4. Kết quả đối chiếu Autoencoder vs Isolation Forest (`α = 0,01`)

### A. Toàn cảnh S1 → S4 (`b14_ae-vs-iforest.csv`, hình `b14_ae-vs-iforest-s1-s4.png`)

| Bộ · Kịch bản | `iforest` DR | `autoencoder` DR | `iforest` PR-AUC | `autoencoder` PR-AUC | `iforest` FPR | `autoencoder` FPR | `fit` (IF / AE) | `predict` (IF / AE) | Cấu hình AE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `unsw · S1` | 32,29% | **97,84%** (+65,5) | 0,4253 | **0,9204** | 1,00% | 0,98% | 3,0s / 114,2s | 10,4s / **1,6s** | `64-32/8 scaled` |
| `unsw · S2` | 22,29% | **59,15%** (+36,9) | 0,4831 | **0,7430** | 0,99% | 1,04% | 1,2s / 45,0s | 2,8s / **0,4s** | `128-64/32 scaled` |
| `unsw · S3-dos` | 30,66% | **65,75%** (+35,1) | 0,2992 | **0,5618** | 0,99% | 1,04% | 1,2s / 64,6s | 2,7s / **0,4s** | `128-64/16 scaled` |
| `unsw · S3-exploit-web` | 16,84% | **56,45%** (+39,6) | 0,6711 | **0,8679** | 0,99% | 1,04% | 1,2s / 45,0s | 3,0s / **0,5s** | `128-64/32 scaled` |
| `unsw · S3-recon` | 59,26% | **66,96%** (+7,7) | 0,2756 | **0,4170** | 0,99% | 1,07% | 1,2s / 52,4s | 2,7s / **0,4s** | `64-32/8 scaled` |
| `unsw · S4` | 25,71% | 100,00% | **0,4850** | 0,1733 | **10,61%** | **100,00%** | 1,6s / 69,6s | 18,1s / **3,3s** | `64-32/8 scaled` |
| `cic2018 · S1` | 19,92% | **74,55%** (+54,6) | 0,6200 | **0,9041** | 1,00% | 1,00% | 18,5s / 197,9s | 94,9s / **14,0s** | `128-64/32 scaled` |
| `cic2018 · S2` | 7,11% | **76,78%** (+69,7) | 0,7877 | **0,9303** | 0,99% | 0,99% | 2,3s / 28,0s | 10,1s / **1,6s** | `128-64/32 mse` |
| `cic2018 · S3-bruteforce` | 95,88% | **100,00%** (+4,1) | 0,9309 | **0,9626** | 0,99% | 0,99% | 2,3s / 28,0s | 8,6s / **1,2s** | `128-64/32 mse` |
| `cic2018 · S3-dos` | 4,48% | **79,99%** (+75,5) | 0,9147 | **0,9830** | 0,99% | 0,99% | 2,3s / 28,0s | 13,2s / **2,1s** | `128-64/32 mse` |
| `cic2018 · S3-other` | 2,93% | **6,63%** (+3,7) | **0,1127** | 0,0805 | 0,99% | 0,99% | 2,3s / 28,0s | 8,7s / **1,3s** | `128-64/32 mse` |
| `cic2018 · S4` | 5,73% | 87,79% | 0,0398 | **0,1306** | **4,64%** | **98,01%** | 3,1s / 39,9s | 9,3s / **1,9s** | `128-64/16 mse` |

*Autoencoder chạy trên GPU, `Isolation Forest` trên CPU. Ở `S3-*`, cột `fit` của Autoencoder là thời gian train mạng đó trên `Benign` của S2.*

- **Trong cùng mạng (S1–S3):** DR của Autoencoder cao hơn `iforest` ở cả 10 kịch bản, ở cùng FPR `0,98%–1,07%`; PR-AUC cao hơn ở 9/10, trừ `cic2018 · S3-other` (*Infilteration*), nơi cả hai gần như không bắt được gì.
- **Thời gian:** train một mạng mất `26s–198s` trên GPU, `iforest` train `1,2s–18,5s` trên CPU; `predict` của Autoencoder vẫn nhanh hơn khoảng `5×–7×` nhờ chỉ là vài phép nhân ma trận theo lô.

### B. So với lượt C6 (CPU, cấu hình `64-32/16 mse`, 200 nghìn flow Benign)

| Bộ · Kịch bản | DR lượt C6 (CPU) | DR lượt GPU | PR-AUC lượt C6 | PR-AUC lượt GPU | FPR lượt C6 | FPR lượt GPU |
|---|---:|---:|---:|---:|---:|---:|
| `unsw · S1` | 86,89% | **97,84%** | 0,8510 | 0,9204 | 0,98% | 0,98% |
| `unsw · S2` | 64,73% | 59,15% | 0,7505 | 0,7430 | 1,01% | 1,04% |
| `unsw · S3-dos` | 61,05% | **65,75%** | 0,5117 | 0,5618 | 1,01% | 1,04% |
| `unsw · S3-exploit-web` | 64,93% | 56,45% | 0,8846 | 0,8679 | 1,01% | 1,04% |
| `unsw · S3-recon` | 60,40% | **66,96%** | 0,2576 | 0,4170 | 1,01% | 1,07% |
| `unsw · S4` | 100,00% | 100,00% | 0,1893 | 0,1733 | 99,90% | 100,00% |
| `cic2018 · S1` | 53,43% | **74,55%** | 0,8365 | 0,9041 | 1,00% | 1,00% |
| `cic2018 · S2` | 67,63% | **76,78%** | 0,8896 | 0,9303 | 1,00% | 0,99% |
| `cic2018 · S3-bruteforce` | 99,84% | **100,00%** | 0,9353 | 0,9626 | 1,00% | 0,99% |
| `cic2018 · S3-dos` | 70,15% | **79,99%** | 0,9663 | 0,9830 | 1,00% | 0,99% |
| `cic2018 · S3-other` | 4,73% | **6,63%** | 0,0676 | 0,0805 | 1,00% | 0,99% |
| `cic2018 · S4` | 87,99% | 87,79% | 0,0628 | 0,1306 | 97,62% | 98,01% |

- DR tăng ở 8/10 kịch bản trong cùng mạng, nhiều nhất ở S1 (UNSW `+10,94`, CIC-2018 `+21,12` điểm %), CIC-2018 S2 (`+9,15`) và S3-dos (`+9,83`).
- Giảm ở UNSW S2 (`−5,58`) và S3-exploit-web (`−8,48`) vì tiêu chí chọn coi mỗi họ như nhau, còn `exploit-web` chiếm `79%` flow tấn công của test S2 UNSW (`9.550/12.090`): ứng viên được chọn bắt nhiều hơn ở 4 họ còn lại nhưng ít hơn ở `exploit-web` (mục C), nên DR trung bình các họ trên test tăng (`66,01% → 69,83%`) còn DR trên mọi flow giảm.
- S4 không khá hơn: FPR vẫn gần 100%.

### C. Phân tích theo từng họ ở S2 (`b14_alert-rate-by-family.csv`, hình `b14_alert-rate-by-family.png`)
- **UNSW S2:** Autoencoder báo động nhiều hơn `iforest` ở mọi họ: `exploit-web` (`16,9% → 56,6%`), `dos` (`30,6% → 62,8%`), `other` (`42,3% → 71,2%`), `bot-backdoor` (`72,9% → 91,9%`), `recon` (`56,9% → 66,5%`). So với lượt C6: `bot-backdoor` `77,1% → 91,9%`, `recon` `57,8% → 66,5%`, `other` `68,3% → 71,2%`, `dos` `62,1% → 62,8%`, nhưng `exploit-web` `64,8% → 56,6%`.
- **CIC-2018 S2:** `bot-backdoor` (`0,0% → 100,0%`, chỉ 142 flow), `dos` (`4,5% → 79,9%`), `exploit-web` (`2,0% → 8,5%`), `other` (`2,9% → 6,2%`), `bruteforce` (`95,9% → 100,0%`). `dos` chiếm 92% flow tấn công của test nên quyết định DR tổng.

### D. Khi ghép Hệ lai 2 tầng trên S2 & S3 Zero-day (`b14_hybrid-ae-vs-iforest.csv`, hình `b14_hybrid-s3-zeroday.png`)

| Bộ · Kịch bản | `xgb_only` DR / FPR | `hybrid_iforest` DR / FPR | `hybrid_autoencoder` DR / FPR | Chênh lệch (`hyb_ae − hyb_if`) |
|---|---:|---:|---:|---:|
| `unsw · S2` | 94,40% / 0,49% | 95,60% / 1,35% | 95,81% / 1,28% | +0,22 điểm % |
| `unsw · S3-dos` (`DR_zd`) | 92,68% / 0,59% | 94,36% / 1,42% | 95,49% / 1,33% | **+1,13 điểm %** |
| `unsw · S3-exploit-web` (`DR_zd`) | 44,33% / 0,16% | 53,46% / 1,09% | 77,80% / 1,10% | **+24,34 điểm %** |
| `unsw · S3-recon` (`DR_zd`) | 78,13% / 0,58% | 79,06% / 1,41% | 78,66% / 1,35% | −0,40 điểm % |
| `cic2018 · S2` | 96,18% / 0,05% | 96,21% / 1,04% | 96,20% / 1,03% | −0,01 điểm % |
| `cic2018 · S3-bruteforce` (`DR_zd`) | 0,13% / 0,10% | 96,01% / 1,09% | 100,00% / 1,09% | **+3,99 điểm %** |
| `cic2018 · S3-dos` (`DR_zd`) | 21,21% / 0,10% | 25,68% / 1,09% | 98,26% / 1,09% | **+72,58 điểm %** |
| `cic2018 · S3-other` (`DR_zd`) | 0,13% / 0,00% | 2,96% / 1,00% | 6,66% / 0,99% | **+3,70 điểm %** |

- Autoencoder giúp nhiều nhất ở hai họ zero-day mà `iforest` bắt kém: `cic2018 · S3-dos` (`+72,58` điểm %, macro-F1 `0,364 → 0,493`) và `unsw · S3-exploit-web` (`+24,34` điểm %), với FPR gần như không đổi.
- Riêng `unsw · S3-recon`, hệ lai dùng Autoencoder thấp hơn một chút dù riêng Autoencoder bắt recon nhiều hơn (`66,96%` so với `59,26%`): phần Autoencoder bắt thêm phần lớn là flow XGBoost đã bắt.

> *(Ghi chú tái lập: tầng 2 dùng dự đoán `xgb` đã lưu của `make classify` (như B7) thay vì train lại XGBoost, nên `xgb_only` và `hybrid_iforest` trùng đúng số B7/B8 và của lượt C6; `iforest` khớp B5. Số của Autoencoder phụ thuộc phần cứng: trên GPU, vài phép tính của PyTorch không tất định, nên chạy lại có thể lệch nhẹ.)*

### E. Conformal ở S2 và sụp đổ ở S4 (`b14_conformal-sweep.csv`, hình `b14_loss-and-conformal.png`)
- **Conformal trên S2:** cả hai giữ sát đường lý thuyết `y = α` (`α = 0,01` cho FPR `1,04%` ở UNSW, `0,99%` ở CIC-2018). Tại `α = 0,05` trên UNSW S2, `autoencoder` đạt DR **`94,19%`** với FPR `5,06%`, tại `α = 0,10` DR `98,61%` (FPR `9,78%`); `iforest` ở hai mức này chỉ đạt `68,83%` và `93,25%`.
- **Conformal trên S4 (mặt trái chí tử):** Autoencoder học bám sát `Benign` của mạng nguồn, nên khi gặp mạng đích có dịch chuyển mạnh (27/39 cột `KS ≥ 0,50`, B10), gần như mọi flow `Benign` của mạng mới bị tái tạo kém → **FPR `100,00%`** (`unsw → cic2018`, chính xác là `99,9975%`) và **`98,01%`** (`cic2018 → unsw`), so với `iforest` `10,61%` / `4,64%`; ngay ở `α = 0,005` vẫn là `99,08%` và `97,25%`. Cấu hình mạnh hơn trong mạng nguồn không giúp gì khi chuyển mạng (lượt C6: `99,90%` / `97,62%`).

---

## 5. Đoạn code cốt lõi trong `src/models/anomaly.py`

```python
class AutoencoderDetector(BaseEstimator):
    def score_samples(self, X) -> np.ndarray:
        """Theo quy ước sklearn: càng cao càng bình thường, tức là trả về −(sai số tái tạo theo score)."""
        ...
        weights = None
        if self.score == "scaled":
            scale = np.maximum(self.feature_mse_, max(self.SCALE_FLOOR * float(self.feature_mse_.mean()), 1e-12))
            weights = torch.from_numpy((1.0 / scale).astype(np.float32)).to(device)
        with torch.no_grad():
            for start in range(0, len(X_arr), self.score_batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(X_arr[start : start + self.score_batch_size])).to(device)
                err = (self.model_(xb) - xb) ** 2
                if weights is not None:
                    err = err * weights
                ...
```

---

## 6. Kết luận khi nào nên dùng Autoencoder vs Isolation Forest

- **Trong một mạng ổn định (hoặc có thể thu thập `Benign` tại chỗ để train lại và hiệu chuẩn lại Conformal):** **Autoencoder vượt trội rõ rệt** (`+37` đến `+70` điểm % DR ở S1/S2, hệ lai thêm `+24` điểm % ở `unsw S3-exploit-web` và `+73` điểm % ở `cic2018 S3-dos`, `predict` nhanh hơn khoảng `5×–7×`). Bước chọn cấu hình chỉ bằng dữ liệu train đáng làm: cấu hình cố định của lượt C6 là ứng viên kém nhất ở 5/6 kịch bản của UNSW.
- **Khi chuyển sang mạng chưa kịp hiệu chuẩn lại (S4) hoặc không có GPU:** `Isolation Forest` nhẹ hơn, train nhanh hơn và **bớt nhạy quá mức** khi phân phối nền dịch chuyển (`FPR 10,61%` so với `100,00%` của Autoencoder). Vì vậy hệ lai mặc định vẫn dùng `Isolation Forest` ở tầng 1.
