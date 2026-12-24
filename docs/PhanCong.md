# Phân công nhiệm vụ · Checklist · Đề tài 3 (IDS)

**Cách dùng:** xong việc nào thì sửa `- [ ]` thành `- [x]`, cập nhật ở buổi họp cuối mỗi tuần. Các ô đã đánh dấu sẵn là phần đã có trong repo (kiểm tra ngày 27/11/2026).

| | |
|---|---|
| **Thành viên A** | ……………… · Có giám sát và Độ bền · bộ NF-UNSW-NB15-v2, tiền xử lý, bộ phân loại, SHAP, tấn công đối kháng |
| **Thành viên B** | ……………… · Không giám sát và Tổng quát hoá · bộ NF-CSE-CIC-IDS2018-v2, hàm đánh giá, 4 kịch bản, bộ phát hiện bất thường, hệ lai, dịch chuyển, conformal |
| **Báo cáo** | [Google Docs](https://docs.google.com/document/d/1PWkizUIBAZn_pZc29BnB8rvbn9BH37Zu/edit) |


**Ký hiệu**

- Mức ưu tiên: 🔴 Bắt buộc · 🟡 Nên có · 🟢 Có thì tốt. Chỉ bắt đầu mức sau khi các nhiệm vụ của mức trước đã xong.
- Yêu cầu của giảng viên: **R1** dữ liệu tự tìm, tối thiểu 2 bộ · **R2** tổng hợp kiến thức đã học · **R3** phân tích kết quả, lỗi của mô hình · **R4** điểm cộng, kiến thức ngoài phần được dạy.
- Tên gọi: **bộ phân loại** (tầng 2, có giám sát, chạy trước) và **bộ phát hiện bất thường** (tầng 1, không giám sát, chạy sau).

---

## 1. Thành viên A

**File phụ trách:** `src/config.py`, `src/data.py`, `src/preprocessing.py`, `src/models/classifiers.py`, `src/explain.py`, `src/attacks.py`, `tests/test_preprocessing.py`, `tests/test_attacks.py`, `scripts/01`, `03`, `05`, notebook `A01`–`A04`.

- [x] **A1 · Tạo repo, môi trường, cấu trúc thư mục, `src/config.py`** · tuần 1 · 🔴
  - [x] Cấu trúc thư mục theo README
  - [x] `src/config.py`: đường dẫn, tên cột, `RANDOM_STATE = 42`
  - [x] `requirements.txt`
  - [x] Khởi tạo Git và đẩy lên GitHub
  - [x] Cài môi trường, chốt phiên bản bằng `pip freeze > requirements-lock.txt` rồi commit
  - [x] `make test` chạy được (test của hàm chưa cài đặt được bỏ qua)
- [x] **A2 · Tải và làm sạch NF-UNSW-NB15-v2** · tuần 1 · 🔴 · R1
  - [x] Tải `NF-UNSW-NB15-v2.csv` vào `data/raw/` (đúng bản NetFlow v2: 45 cột, có `Label` và `Attack`)
  - [x] `data.scan_raw`: đọc lười bằng Polars
  - [x] `data.clean`: bỏ IP, cổng nguồn và `DNS_QUERY_ID`, xử lý ±inf/NaN, ghi rõ cách xử lý
  - [x] `data.duplicate_ratio`: đo và ghi lại tỉ lệ trùng lặp (UNSW: 69,38%)
  - [x] `make data` tạo `data/processed/unsw.parquet` đúng schema chung (giữ toàn bộ 2.390.275 flow, không lấy mẫu)
- [x] **A3 · EDA bộ UNSW** · tuần 1 · 🔴 · R1
  - [x] Notebook `A01_eda_unsw`: phân phối lớp
  - [x] Phân phối đặc trưng theo lớp (thang log)
  - [x] Tương quan giữa các đặc trưng
  - [x] PCA 2 chiều
  - [x] Hình lưu ở `results/figures/a3_*.png`
- [x] **A4 · Nháp bảng ánh xạ nhãn chung** · tuần 1 · 🔴 · R1
  - [x] Bản nháp `configs/label_mapping.yaml`
  - [x] Đối chiếu với `df["Attack"].value_counts()` sau khi tải dữ liệu (UNSW: khớp 10/10 tên; CIC-2018: khớp 15/15 tên)
  - [x] `data.map_labels`: thêm `label_bin`, `label_family`; báo lỗi khi gặp nhãn lạ
  - [x] Chốt cùng B ở buổi họp cuối tuần 1 (C1) · 15/12: giữ nguyên bản nháp (đã khớp dữ liệu và các họ S3), ghi lý do các ánh xạ khó vào file
- [x] **A5 · Pipeline tiền xử lý dùng chung** · tuần 1–2 · 🔴 · R2
  - [x] `preprocessing.feature_columns`: bỏ cột nhãn, IP, cổng nguồn; bỏ được từng nhóm shortcut (thêm nhóm `duration` cho lỗi tràn số ở `FLOW_DURATION_MILLISECONDS`)
  - [x] `preprocessing.build_preprocessor`: log1p, chuẩn hoá, one-hot `PROTOCOL`, gom giá trị hiếm của `L7_PROTO` (giá trị dưới 0,01% số dòng train; cột mã như cổng, TTL, cờ TCP khai báo ở `features.yaml → codes`, không lấy log1p) · sửa khi chạy A6: `kind="tree"` chặn trên cột độ lớn ở giới hạn float32 (59 dòng `SRC_TO_DST_SECOND_BYTES` của CIC-2018 lớn tới 6,6e304 làm cây báo lỗi)
  - [x] Tuỳ chọn chọn đặc trưng (MI, RF) và PCA
  - [x] Mọi bước nằm trong Pipeline, chỉ fit trên train
  - [x] Test trong `tests/test_preprocessing.py` chạy qua (không còn bị bỏ qua)
  - [x] Giao cho B ở mốc tuần 1 để làm B5: dùng `build_preprocessor(kind="distance")`, không dùng `select_k` (bộ phát hiện bất thường fit không có nhãn)
- [x] **A6 · Bộ phân loại: 7 mô hình trên S1, S2, cả hai bộ** · tuần 2 · 🔴 · R2
  - [x] `classifiers.make_classifier`: LR, Naive Bayes, KNN, Decision Tree, SVM, Random Forest, XGBoost/LightGBM (chọn XGBoost; SVM là Nyström + LinearSVC; mặc định lúc đầu `class_weight="balanced"`, A7 đổi thành không xử lý `classifiers.DEFAULT_IMBALANCE = "none"`; NB và XGBoost nhận trọng số tương đương qua `LabelEncodedClassifier`; Pipeline của imblearn để A7 chèn bước lấy mẫu)
  - [x] `classifiers.attack_score`: điểm “là tấn công” cho PR-AUC và FPR tại DR 95% (1 − P(Benign); SVM dùng `decision_function`). `predict_with_score` dự đoán theo khúc 100.000 dòng
  - [x] SVM, KNN: đổi lấy mẫu train ngẫu nhiên sang phân tầng (TODO trong `scripts/03_run_classifiers.py`) · `data.sample_stratified`: họ có không quá 1.000 dòng giữ hết, họ lớn hơn được ít nhất 1.000 dòng
  - [x] `make classify`: dự đoán lưu vào `results/preds/`, nhật ký vào `results/logs/experiments_A.csv` · chạy riêng kịch bản: `make classify SCENARIOS="S1 S2"` (28 lượt, 48 phút trên máy 4 nhân)
  - [x] Notebook `A02_classifiers_s1_s2`: so sánh 7 mô hình (macro-F1, recall theo lớp) · tốt nhất ở S2: UNSW là XGBoost (macro-F1 0,594); CIC-2018 là KNN (0,758). Trọng số `balanced` làm FPR ở CIC-2018 tăng vọt (XGBoost 11,5%, báo nhầm Benign DNS thành Infilteration): chuyển cho A7 · đây là số của lần chạy đầu; A7 đổi sang `none` và chạy lại S1, S2 (ý 3 của A7)
  - [x] Giao code cho B ở mốc tuần 2 để chạy S3, S4 và hệ lai: `make classify SCENARIOS="S3 S4"` (`S3` là mọi `S3-<họ>`); hệ lai đọc `results/preds/{bộ}_{kịch bản}_xgb.parquet`
- [x] **A7 · Xử lý mất cân bằng** · tuần 2 · 🔴 · R2
  - [x] So sánh `class_weight`, undersample Benign, SMOTE (đặt trong Pipeline của imblearn) · undersample: Benign còn bằng tổng số dòng tấn công; SMOTE: mỗi họ tấn công lên ít nhất số dòng Benign / số họ tấn công · `make imbalance`: 7 mô hình × 4 cách (thêm `none`) ở S2 cả hai bộ, 54 lượt, 50 phút
  - [x] Bảng kết quả trong `A02_classifiers_s1_s2` (mục 3, nhận xét ở ý 5) · không xử lý (`none`) tốt nhất: XGBoost macro-F1 0,581 và 0,769, FPR 0,49% và 0,15%; `class_weight` làm FPR của XGBoost ở CIC-2018 lên 11,46%. Chọn `none` làm mặc định
  - [x] Đổi mặc định sang `"none"` (`classifiers.DEFAULT_IMBALANCE`, `make_classifier` và `scripts/03_run_classifiers.py` dùng chung), chạy lại `make classify SCENARIOS="S1 S2"` (28 lượt, 36 phút); cập nhật mục 1, 2 và nhận xét A6 trong A02 · S2 trùng hàng `none` của A7; ở S2 XGBoost đứng đầu cả hai bộ (macro-F1 0,581 và 0,769); ở CIC-2018 S1 giờ cao hơn S2 ở 6/7 mô hình (lần chạy `class_weight` thì thấp hơn, do báo nhầm flow Benign DNS trùng với flow "other")
- [x] **A8 · Tuning mô hình tốt nhất** · tuần 3 · 🟡 · R2
  - [x] `classifiers.tune`: Optuna, Stratified 5-fold, tối ưu macro-F1 · tune XGBoost (`make_classifier(..., params=...)`), bộ lấy mẫu TPE, MedianPruner, lượt đầu là tham số mặc định · `make tune` (`scripts/03_tune_classifier.py`): S2 cả hai bộ, 40 lượt trên mẫu phân tầng 60.000 dòng train, rồi train lại trên toàn bộ train và đánh giá trên test; 3 giờ 9 phút
  - [x] Ghi tham số vào nhật ký bằng `tracking.log_experiment` (task `A8`, tham số tốt nhất ở `params.tuned`); bảng các lượt thử ở `results/logs/a8_trials-<bộ>.csv`; kết quả ở mục 4 và ý 6 của `A02_classifiers_s1_s2` · macro-F1 test: UNSW 0,581 → 0,593 (DR 94,40% → 93,61%), CIC-2018 0,769 → 0,767 (không lợi) · chưa đổi tham số mặc định; dự đoán lưu riêng `xgb-tuned`
- [x] **A9 · SHAP** · tuần 3–4 · 🔴 · R3
  - [x] `explain.shap_values` · TreeExplainer trên đặc trưng sau tiền xử lý, cột one-hot cộng về cột gốc; thêm `attack_shap` (hướng "là tấn công"), `importance`, `plot_beeswarm`, `save_shap`/`load_shap` · `make shap` (`scripts/03_explain_shap.py`): XGBoost ở S1, S4 cả hai bộ, SHAP trên 10.000 flow lấy mẫu phân tầng, lưu `results/shap/` (không lên Git), nhật ký task `A9`; khoảng 10 phút
  - [x] Beeswarm cho mô hình tốt nhất ở S1 (tuần 3) · `a9_beeswarm-s1.png`; UNSW: MIN_TTL chiếm 64% độ quan trọng; CIC-2018: DURATION_IN, cửa sổ TCP, cổng đích
  - [x] Beeswarm ở S4 (tuần 4) · `a9_beeswarm-s4.png`, cùng mô hình S4 trên mạng nó học và trên mạng kia; mô hình S4 train trong `make shap` (cùng hàm, cùng seed với B8) nên không chờ B8 · DR ở S4: 6,6% (UNSW → CIC-2018) và 1,2% (CIC-2018 → UNSW)
  - [x] Nhận xét các đặc trưng chi phối trong `A03_shap_shortcut` (mục 5, ý 1–4) · gợi ý cho A10: thêm nhóm cửa sổ TCP (`TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`)
- [x] **A10 · Thí nghiệm loại bỏ shortcut** · tuần 4 · 🟡 · R3
  - [x] `explain.shortcut_ablation`: train lại khi bỏ TTL, cổng đích, `L7_PROTO` · thêm FLOW_DURATION_MILLISECONDS và nhóm cửa sổ TCP mới (`window` trong `features.yaml`), bỏ từng nhóm và cả 5 nhóm, kèm tỉ lệ độ quan trọng SHAP của mô hình train lại; `repeats`: train thêm trên tập con 90% để đo dao động · `make ablation` (`scripts/03_shortcut_ablation.py`): XGBoost ở S1, S2, S4 cả hai bộ, S4 thêm 5 tập con; nhật ký task `A10`; khoảng 2 giờ
  - [x] So sánh kết quả ở S1 và S4 (thêm S2) · mục 3 và ý 5–9 của `A03_shap_shortcut`, hình `a10_ablation.png` · S1, S2: bỏ một nhóm thì macro-F1 giảm nhiều nhất 0,011 (mô hình UNSW thay TTL bằng MIN_IP_PKT_LEN, cũng là dấu vết của máy gửi) · S4 dao động mạnh giữa các tập con (PR-AUC của mốc 0,20–0,32 và 0,26–0,36); chỉ bỏ cửa sổ TCP là tốt lên (CIC-2018 → UNSW tăng ở cả 5 tập con, UNSW → CIC-2018 ở 4/5); bỏ TTL, cổng đích hay cả 5 nhóm thì kém hơn, bỏ cả 5 nhóm còn dưới mức ngẫu nhiên
- [x] **A11 · Case study các ca bỏ sót** · tuần 4 · 🟡 · R3
  - [x] `explain.worst_misses`: 10–20 flow tấn công bị bỏ sót với độ tự tin cao · ca có attack_score thấp nhất, `balanced=True` lấy lần lượt theo họ; thêm `identical_counts` (flow giống hệt cả 39 cột trong train, theo nhãn) · `make cases` (`scripts/03_case_study.py`): XGBoost ở S2 cả hai bộ, 10 ca mỗi bộ, tổng hợp ca bỏ sót theo họ, SHAP lưu `results/shap/<bộ>_S2-misses_xgb.npz`, nhật ký task `A11`; khoảng 3 phút
  - [x] SHAP waterfall và nhận xét cho từng ca · `explain.contrast_shap` (SHAP của log(P(họ thật) / P(Benign)), cộng ra đúng tỉ số với XGBoost nhiều lớp) và `plot_waterfall`; mục 4 và ý 10–15 của `A03_shap_shortcut`, hình `a11_waterfall-unsw.png`, `a11_waterfall-cic2018.png` · UNSW: mọi ca bỏ sót và 99,5% ca báo nhầm có TTL 62/254, nhóm 2,4% Benign mà TTL không tách được (báo nhầm khoảng 20%); 166 ca bỏ sót có attack_score ≥ 0,5 vì xác suất chia cho nhiều họ, báo động theo score > 0,5 thì DR 94,40% → 95,77% · CIC-2018: 990/994 ca bỏ sót là Infilteration (75% DNS), 36,9% có bản sao giống hệt mang nhãn Benign trong train: nhãn nhiều khả năng gán theo máy nạn nhân và khung giờ
- [x] **A12 · Threat model và tấn công đối kháng (mức 1)** · tuần 4 · 🟡 · R4
  - [x] Khai báo ràng buộc đặc trưng trong `configs/features.yaml` · 19/12: 3 cột `attacker_controllable` (DURATION_IN, IN_BYTES, IN_PKTS), đều `increase_int`; thêm `attacker_settable` (TTL ban đầu, cửa sổ TCP) cho threat `stack`; FLOW_DURATION_MILLISECONDS chuyển sang `derived`
  - [x] Kiểm tra định nghĩa chính xác của các cột dẫn xuất trong tài liệu NetFlow v2 · tài liệu nProbe, đối chiếu với mọi dòng S2 (`attacks.check_derived` → `a12_derived-check.csv`): SRC_TO_DST_AVG_THROUGHPUT = 8000 · ⌊IN_BYTES / (DURATION_IN + 1)⌋ đúng ở 97,9% (UNSW) và 86,0% (CIC-2018) dòng; SRC_TO_DST_SECOND_BYTES = IN_BYTES khi DURATION_IN < 1 s (98,1%, 87,4%); FLOW_DURATION_MILLISECONDS là thời lượng mang dấu âm bị tràn số (0 hoặc 4 294 967 − max(DURATION_IN, DURATION_OUT)), kẻ tấn công không tăng được
  - [x] `attacks.project`: chỉ tăng, không vượt ε, giữ cột protected, tính lại cột derived; test trong `tests/test_attacks.py` chạy qua · thêm ràng buộc gói thêm mang `MIN_IP_PKT_LEN` byte và được đếm vào `NUM_PKTS_*`; dòng lệch công thức giữ độ lệch riêng; 15 test, cả bộ 194 test chạy qua
  - [x] `attacks.random_attack` và `attacks.greedy_attack` · hai threat `volume` (chỉ tăng 3 cột) và `stack` (thêm TTL ban đầu, cửa sổ TCP, không giới hạn bởi ε); random thử 50 điểm mỗi flow; greedy thử các mức 25–100% giới hạn ε của từng cột, mọi cột ở mức tối đa và các giá trị đặt được (bản đầu chỉ cộng từng bước nhỏ, yếu hơn cả random)
  - [x] Đường cong Recall theo ε cho SVM, RF, XGBoost (`plots.plot_recall_vs_eps`) → `results/metrics/a12_recall-vs-eps.csv` · hình `a12_recall-vs-eps.png`, mẫu 1.000 flow tấn công của test S2 mà cả ba mô hình đều phát hiện · `volume` gần như không ảnh hưởng (ε = 0,5: Recall XGBoost 0,958 ở UNSW, 0,999 ở CIC-2018); `stack` đủ để né: RF, XGBoost ở UNSW còn Recall 0 kể cả ε = 0 (đổi TTL ban đầu sang 32), cả ba mô hình ở CIC-2018 còn 0,08–0,09; greedy gần như không mạnh hơn random
  - [x] `scripts/05_run_adversarial.py` và notebook `A04_adversarial` · `make attack` (A12 và A13, cả hai bộ) khoảng 21 phút; nhật ký task `A12`, `A13`; nhận xét ở mục 6, ý 1–5
  - [x] Lưu các flow đã né được, giao cho B ở mốc tuần 4 để làm B12 · `data/processed/adv_{bộ}.parquet` (cấu trúc cột: `data/README.md` mục 5): 1.000 flow × 10 cặp (threat, ε) mỗi bộ, bị tấn công greedy nhắm XGBoost; cột `evaded` đánh dấu flow né được
- [x] **A13 · Phòng vệ đối kháng** · tuần 5 · 🟢 · R4
  - [x] `attacks.adversarial_training` lặp 2–3 vòng · 3 vòng, mỗi vòng tấn công greedy (`stack`, ε = 0,2) 2.000 flow tấn công của train · Recall dưới `stack` ε = 0,2: UNSW 0 → 0,094 → 0,922 → 0,988, CIC-2018 0,083 → 0,907 → 0,998 → 0,999; macro-F1, FPR gần như không đổi. Mỗi vòng kẻ tấn công đổi sang đường khác (UNSW: TTL → cửa sổ TCP → TTL kèm thêm byte; `a13_changes.csv`)
  - [x] So sánh với tăng cường bằng nhiễu ngẫu nhiên cùng số mẫu · `attacks.noise_augmentation` · vòng 1 nhiễu tốt hơn hẳn (0,959 và 0,996 so với 0,094 và 0,907), vòng 3 kém hơn một chút (0,973 và 0,996 so với 0,988 và 0,999); FPR ở CIC-2018 lên 0,18%
  - [x] Feature squeezing · `attacks.squeeze`, `make_squeezed` (làm tròn xuống lũy thừa của 2 các cột độ lớn) · không giúp gì với `stack` (Recall vẫn 0 và 0,085); thêm cách bỏ ba cột đặt được (MIN_TTL, MAX_TTL, TCP_WIN_MAX_IN): Recall dưới `stack` 0,962 và 0,982, macro-F1 giảm khoảng 0,004
  - [x] Bảng đánh đổi giữa độ bền và FPR · `a13_defenses.csv`, hình `a13_defenses.png`, mục 4 và ý 6–8 của `A04_adversarial`
- [x] **A14 · (Tuỳ chọn) TabPFN** · tuần 5 · 🟢 · R4
  - [x] Bỏ dấu `#` trước `tabpfn` trong `requirements.txt` · `tabpfn>=10.5` (khoá 10.5.0, kèm torch 2.16.0; máy không có GPU cài torch bản CPU trước, xem README) · dùng trọng số TabPFN v2 công khai, tự tải lần đầu (29 MB, không cần đăng nhập); bản 2.5 trở lên phải đăng nhập Prior Labs nên không dùng · `make_classifier("tabpfn")`: 2 lượt ensemble thay cho 8, mã giao thức không one-hot (`build_preprocessor(one_hot=False)`, 39 cột thay vì khoảng 100)
  - [x] So sánh với XGBoost trên tập con ≤ 10 nghìn flow · 19/12: `make tabpfn` (`scripts/03_run_tabpfn.py`, khoảng 2 giờ cả hai bộ), notebook `A05_tabpfn`, hình `a14_learning-curve.png`, nhật ký task `A14` · S2, tập con 1.000 / 3.000 / 10.000 dòng train (mỗi họ ít nhất 10%), chấm trên 5.000 flow test; XGBoost 5 tập con mỗi cỡ · TabPFN hơn XGBoost 0,012–0,024 macro-F1 ở 5/6 cặp (bộ, cỡ), phần hơn nằm ở các họ nhỏ (UNSW: recon, bot-backdoor); CIC-2018 10.000 dòng thua 0,014 · dự đoán 5.000 flow mất 2.074–2.414 giây khi train 10.000 dòng (XGBoost dưới 0,4 giây); chấm cả tập test S2 ước tính 20 giờ (UNSW) và 5 giờ (CIC-2018) · trên toàn bộ tập test S2, XGBoost train trên toàn bộ train (0,581 và 0,769) hơn XGBoost train trên tập con (0,422–0,526 và 0,639–0,734)
  - [x] Chạy lại trên GPU của Colab cho TabPFN đạt kết quả cao nhất · 23/12: chạy trên A100 40 GB (`colab/gpu_tabpfn_autoencoder_colab.ipynb`, cùng B14), bước TabPFN 14 phút (UNSW) + 33 phút (CIC-2018), cả lượt 1 giờ 27 phút · `scripts/03_run_tabpfn.py` tự dùng profile `gpu` khi có GPU: chấm cả tập test S2 (219.258 / 610.601 flow), 4 lượt ensemble, TabPFN chạy 3 tập con mỗi cỡ, thêm cỡ 50.000 dòng (mỗi lượt ensemble nhìn một tập con 10.000 dòng khác nhau), kiểm tra 8 lượt ở cỡ 50.000; bị ngắt thì chạy tiếp từ lần train cuối đã ghi · macro-F1 (trung bình 3 tập con, TabPFN / XGBoost cùng tập con) ở 1.000 / 3.000 / 10.000 / 50.000 dòng: UNSW `0,430/0,430`, `0,484/0,485`, `0,531/0,527`, `0,544/0,583`; CIC-2018 `0,686/0,603`, `0,697/0,637`, `0,708/0,699`, `0,709/0,736`; XGBoost train trên toàn bộ train `0,581` / `0,749` · phần hơn của TabPFN ở CIC-2018 gần như chỉ đến từ bot-backdoor (142 flow test, XGBoost gán nhầm vài trăm flow vào họ này); ở 50.000 dòng XGBoost hơn ở cả 3 tập con · 8 lượt ensemble so với 4: `+0,012` / `−0,001` macro-F1, dự đoán lâu gấp đôi · TabPFN dự đoán cả tập test trong 23–56 giây (UNSW), 64–153 giây (CIC-2018) · đã cập nhật `A05_tabpfn` (chạy lại trên máy từ bảng và nhật ký của Colab; output trùng bản chạy trên Colab, trừ dòng in số tập con và nhãn trục hình, nay ghi đúng tỉ lệ Benign 44–78% của tập con), nhật ký `experiments_A.csv` (thêm 68 dòng task `A14`), báo cáo mục 6.6.2
- [ ] **A15 · Viết báo cáo phần của A** · tuần 5 · 🔴
  - [ ] Phương pháp: tiền xử lý, bộ phân loại
  - [ ] Phân tích lỗi: SHAP, shortcut, case study
  - [ ] Tấn công đối kháng
  - [ ] 5 slide (mục 6)

---

## 2. Thành viên B

**File phụ trách:** `src/splits.py`, `src/models/anomaly.py`, `src/models/hybrid.py`, `src/evaluate.py`, `src/conformal.py`, `src/shift.py`, `src/tracking.py`, `src/plots.py`, `tests/test_splits.py`, `tests/test_tracking.py`, `tests/test_evaluate.py`, `scripts/02`, `04`, `06`, notebook `B01`–`B05` và `C01`.

- [x] **B1 · Tải, subsample và làm sạch NF-CSE-CIC-IDS2018-v2** · tuần 1 · 🔴 · R1 · A làm
  - [x] Bắt đầu tải ngay ngày đầu (file vài GB) vào `data/raw/` (CSV 3,2 GB, 18.893.708 flow)
  - [x] Đọc bằng `data.scan_raw` (dùng chung với A2), không dùng `pd.read_csv` cho cả file
  - [x] `data.subsample_stratified`: khoảng 1 triệu flow, giữ toàn bộ lớp hiếm (loại tấn công nào có không quá 10.000 flow được giữ hết)
  - [x] Ghi tỉ lệ trùng lặp (CIC-2018: 89,23% trên file gốc, 77,44% trên mẫu 1 triệu flow)
  - [x] `data/processed/cic2018.parquet` đúng schema chung; giao cho A ở mốc tuần 2
- [x] **B2 · EDA bộ CIC-2018** · tuần 1 · 🔴 · R1 · A làm
  - [x] Notebook `B01_eda_cic2018`, cùng các mục như A3
  - [x] So sánh nhanh với UNSW
  - [x] Hình lưu ở `results/figures/b2_*.png`
- [x] **B3 · Hàm đánh giá chung** · tuần 1 · 🔴 · R3 · A làm
  - [x] `src/evaluate.py`: macro-F1, precision/recall theo lớp, Detection Rate, FPR, PR-AUC, FPR tại Detection Rate 95% (test trong `tests/test_evaluate.py`)
  - [x] Nhãn `unknown` của hệ lai được tính là cảnh báo (vào DR/FPR, không tính là một lớp trong macro-F1)
  - [x] Giao cho A ở mốc tuần 1
- [x] **B4 · Tạo cách chia S1–S4** · tuần 1–2 · 🔴 · R3 · A làm
  - [x] `splits.make_s1`, `make_s2`, `make_s3`, `make_s4`, `add_calibration` (khử trùng lặp theo đặc trưng + `label_family`: `splits.dedup_columns`)
  - [x] Chốt các họ đủ lớn cho S3 sau EDA (`S3_FAMILIES` trong `scripts/02_make_splits.py`): UNSW dos, exploit-web, recon; CIC-2018 dos, bruteforce, other (thay bot-backdoor chỉ còn 119 flow sau khử trùng lặp; lý do và số liệu ở `data/README.md` mục 3)
  - [x] `make splits` tạo `data/splits/{bộ}_{kịch bản}.parquet`; S4 cả hai hướng (12 file)
  - [x] Test trong `tests/test_splits.py` chạy qua (không còn bị bỏ qua)
  - [x] Giao file chia S1, S2 cho A ở mốc tuần 1 (nén sẵn `data/kaggle_splits.zip` để tải lên Kaggle)
- [x] **B5 · Bộ phát hiện bất thường** · tuần 2 · 🔴 · R2
  - [x] `anomaly.make_detector`: Isolation Forest, One-Class SVM, LOF, K-Means (`KMeansDetector`) · B làm; One-Class SVM là Nystroem 300 chiều + SGDOneClassSVM, LOF fit trên mẫu 10.000 flow Benign
  - [x] `anomaly.anomaly_score`: điểm càng cao càng bất thường
  - [x] Chỉ train trên 80% flow Benign; tính điểm bất thường cho tập test · `make anomaly` mọi kịch bản; 19/12 chạy lại khoảng 10 phút (đỉnh 8,4 GB RAM ở One-Class SVM, S1 của UNSW: máy có ít RAM trống nên chạy từng bộ, `scripts/04_run_anomaly_hybrid.py` bỏ tập train ngay sau khi lấy Benign), khớp lần chạy của B tới 0,03 điểm % DR
  - [x] Notebook `B02_anomaly_hybrid` · S2, FPR ≈ 1%: DR 17,85–23,51% (UNSW), 0,34–16,94% (CIC-2018); PR-AUC cao nhất 0,5597 (K-Means, UNSW), 0,8108 (Isolation Forest, CIC-2018)
- [x] **B6 · Ảnh hưởng của trùng lặp (S1 so với S2)** · tuần 2 · 🔴 · R3
  - [x] Bảng chênh lệch kết quả và giải thích (`B03_scenarios_s3_s4`, mục 1) · `b6_s1-vs-s2.csv` · 19/12 chạy lại với bộ phân loại `none` (A7): UNSW cả 7 bộ phân loại giảm macro-F1 0,10–0,16 (XGBoost 0,702 → 0,581), One-Class SVM giảm 59,2 điểm % DR; CIC-2018 giảm ít hơn (6/7 mô hình giảm 0,002–0,053), không còn ngược chiều như bản `class_weight`
- [x] **B7 · Ghép hệ lai** · tuần 2–3 · 🟡 · R2
  - [x] `hybrid.combine`: phân loại trước, bất thường sau; cảnh báo có tên / “chưa xác định” / bình thường · `tests/test_hybrid.py`
  - [x] Chốt `BEST_CLASSIFIER` trong `scripts/04_run_anomaly_hybrid.py` sau mốc M2 · `xgb`: tốt nhất ở S2 cả hai bộ (A02 mục 1), không xử lý mất cân bằng (A7); tầng 1 là Isolation Forest, α = 0,01
  - [x] So sánh hệ lai với bộ phân loại đứng một mình (`B02_anomaly_hybrid`) · `b7_hybrid-s1-s2.csv`, 19/12: S2 DR 94,40% → 95,60% (UNSW), 94,22% → 94,26% (CIC-2018); FPR tăng 0,86–0,96 điểm %, phần lớn báo động giả của hệ lai đến từ tầng 1
- [x] **B8 · Chạy S3 và S4** · tuần 3 · 🔴 · R3
  - [x] Bộ phân loại (code của A) và hệ lai trên S3, từng họ bị giấu · 19/12: `make classify SCENARIOS="S3 S4"` (46 phút, nhật ký task A6) rồi `make anomaly` · DR trên họ bị giấu, XGBoost → hệ lai: CIC-2018 S3-bruteforce 0,89% → 85,73%, S3-dos 31,66% → 48,55%; UNSW S3-exploit-web 44,33% → 53,46%; S3-other (Infilteration) chỉ 1,21%
  - [x] S4 cả hai hướng · XGBoost DR 6,64% (UNSW → CIC-2018) và 1,15% (CIC-2018 → UNSW); Isolation Forest FPR 11,57% và 42,90%
  - [x] Notebook `B03_scenarios_s3_s4`, mục 2–3 · `b8_s3-zeroday.csv`, `b8_s4-cross-dataset.csv`
  - [x] Giao dự đoán và mô hình tốt nhất ở S4 cho A ở mốc tuần 3 · dự đoán ở `results/preds/{bộ}_S4_*.parquet` (không commit, tạo lại bằng `make classify`, `make anomaly`); A9, A10 tự train XGBoost ở S4
- [x] **B9 · Confusion matrix theo kịch bản** · tuần 3–4 · 🔴 · R3
  - [x] Các cặp lớp hay nhầm và nhận xét (`B03_scenarios_s3_s4`, mục 4) · `b9_top-confusions.csv` · CIC-2018 S2: other → benign 71,07%, exploit-web → dos 87,31%; benign → other còn 73 flow (bản `class_weight`: 5.540) · S4: XGBoost gán Benign 93,36% và 98,85% flow tấn công
- [x] **B10 · Phân tích dịch chuyển giữa hai mạng** · tuần 4 · 🟡 · R3
  - [x] `shift.adversarial_validation`: phân biệt Benign của UNSW và CIC · CV ROC-AUC 0,999999
  - [x] `shift.ks_table`: KS test theo từng đặc trưng · 24/39 cột có KS ≥ 0,5
  - [x] Liên hệ với kết quả S4 và SHAP (`B04_shift_analysis`) · 19/12 thêm đối chiếu với `a9_importance.csv`: 83,8% (UNSW) và 65,4% (CIC-2018) tổng |SHAP| của XGBoost ở S1 nằm trên các cột KS ≥ 0,5
- [x] **B11 · Conformal anomaly detection** · tuần 4 · 🟢 · R4
  - [x] Tập hiệu chuẩn 20% Benign (`splits.add_calibration`)
  - [x] `conformal.conformal_pvalues` và `conformal.alert`
  - [x] Kiểm chứng FPR ≤ α ở S1/S2 · α từ 0,005 đến 0,10: FPR vượt α nhiều nhất 0,22 điểm %
  - [x] Chỉ ra bảo đảm bị phá ở S4 (`B05_conformal`) · α = 0,01: Isolation Forest 11,57% / 42,90%, One-Class SVM 72,32% / 69,38%
  - [x] Giao bộ bất thường đã train và ngưỡng conformal cho A ở mốc tuần 4 · không lưu mô hình: B12 train lại bộ phát hiện như `make anomaly` (cùng seed) trong `scripts/05_run_adversarial.py`
- [x] **B12 · Đánh giá đối kháng mức 2** · tuần 5 · 🟡 · R4
  - [x] Nhận các flow đã né bộ phân loại từ A12 · `data/processed/adv_{bộ}.parquet`: 1.000 flow S2 × 2 threat × 5 ε, tấn công greedy nhắm XGBoost
  - [x] Cho đi qua bộ bất thường, tính tỉ lệ bị bắt lại (`B05_conformal`, mục 3; TODO trong `scripts/05_run_adversarial.py`) · 19/12: phần `b12` của `make attack` (dưới 1 phút), `b12_recapture.csv`, `b12_recapture.png` · threat `stack`: Isolation Forest chỉ bắt lại 3,9% (UNSW, trước khi sửa 21,4%) và 11,6% (CIC-2018) flow đã né, Recall của hệ lai 3,9% và 18,9%; LOF 43,0% ở UNSW nhưng 0% ở CIC-2018 · threat `volume`: bắt lại khoảng một nửa ở UNSW (ε ≥ 0,2)
- [x] **B13 · (Tuỳ chọn) So sánh hai cách xếp** · tuần 5 · 🟢 · R3
  - [x] `hybrid.combine_filter_first`: “lọc bất thường trước”
  - [x] So với “phân loại trước”: Detection Rate, FPR, họ tấn công bị đánh rơi · `b13_order-comparison.csv`, `B05_conformal` mục 4 · 19/12: S2 DR 95,60% → 22,29% (UNSW), 94,26% → 16,94% (CIC-2018) khi lọc bất thường trước
- [x] **B14 · (Tuỳ chọn) Autoencoder hoặc bộ thứ ba NF-ToN-IoT-v2** · tuần 5 · 🟢 · R4 (chọn một)
  - [x] Autoencoder so với Isolation Forest (bỏ dấu `#` trước `torch` trong `requirements.txt`) · `AutoencoderDetector` (`src/models/anomaly.py`, tuỳ chọn `OPTIONAL_MODELS`), `make autoencoder` (`scripts/04_run_autoencoder.py`), notebook `B06_autoencoder`, `docs/B14_autoencoder.md` · S1/S2 DR (FPR ≈ 1%): UNSW `85,09%` / `63,42%` (IF `32,29%` / `22,29%`), CIC-2018 `61,73%` / `50,74%` (IF `22,40%` / `16,94%`); hệ lai S3 zero-day `unsw exploit-web` `80,80%` (IF `53,46%`), `cic2018 dos` `85,58%` (IF `48,55%`); S4 vỡ nặng (`FPR 99,23%` / `99,17%` so với IF `11,57%` / `42,90%`) · 21/12: chạy lại trên máy A, tầng 2 của hệ lai dùng dự đoán `xgb` đã lưu nên trùng đúng B7/B8; Autoencoder train tới khi early stopping dừng (epoch 38–141, giới hạn 200); khoảng 16 phút, RAM đỉnh khoảng 4 GB
  - [x] Chạy lại trên GPU của Colab cho Autoencoder đạt kết quả cao nhất · 23/12: chạy trên A100 40 GB (`colab/gpu_tabpfn_autoencoder_colab.ipynb`), train 24 mạng hết 32 phút · `AutoencoderDetector` chạy trên GPU, giảm learning rate khi val MSE chững lại, thêm kiểu điểm `scaled`; `scripts/04_run_autoencoder.py` profile `gpu`: train trên tối đa 2 triệu flow Benign, 4 cấu hình × 2 kiểu điểm, chọn chỉ bằng dữ liệu train (bảng `b14_ae-selection.csv`), Benign của S3-* trùng S2 nên train một lần · S1/S2 DR (FPR ≈ 1%): UNSW `97,84%` / `59,15%` (C6 `86,89%` / `64,73%`), CIC-2018 `74,55%` / `76,78%` (C6 `53,43%` / `67,63%`); tăng ở 8/10 kịch bản S1–S3, giảm ở UNSW S2 và S3-exploit-web vì chọn theo DR trung bình các họ (`exploit-web` chiếm 79% tấn công của test) · hệ lai S3 zero-day `cic2018 dos` `98,26%` (C6 `89,44%`, IF `25,68%`), `unsw exploit-web` `77,80%` (C6 `81,20%`, IF `53,46%`) · S4 vẫn vỡ (FPR `100,00%` / `98,01%`) · đã cập nhật `B06_autoencoder` (chạy lại trên máy từ bảng của Colab: 3/4 hình trùng từng điểm ảnh, hình còn lại chỉ dời chú thích), `docs/B14_autoencoder.md`, báo cáo mục 6.6.1 · nhật ký `experiments_B.csv` lấy bổ sung từ Drive (thêm 20 dòng task `B14`, khớp các bảng); bước Autoencoder mất 39 phút
  - [ ] Hoặc: train trên hai bộ, test trên bộ thứ ba *(không chọn — đã làm Autoencoder)*
- [x] **B15 · Tổng hợp kết quả chính** · tuần 5 · 🔴 · R3
  - [x] `plots.plot_scenario_drop` · Detection Rate và FPR (trục log) theo S1 → S4, mỗi bộ một cột ô; tô màu XGBoost, Isolation Forest, hệ lai, các mô hình khác màu xám; `tests/test_report.py`
  - [x] `make report`: bảng mô hình × kịch bản (`b15_main-table.csv`), biểu đồ sụt giảm S1 → S4 (`b15_s1-s4-drop.png`) · 19/12, khoảng 3 phút cho 200 file dự đoán; bảng chính gồm 7 bộ phân loại (cấu hình mặc định), 4 bộ phát hiện, hệ lai; thêm `b15_dr-fpr.csv` vì macro-F1 ở S3 của bộ phân loại bị chặn khoảng 0,5 · Detection Rate của XGBoost S1 → S4: 97,79% → 94,40% → 71,71% → 6,64% (UNSW), 96,05% → 94,22% → 10,90% → 1,15% (CIC-2018)
  - [x] Notebook `C01_results_summary` · mục 1–3 và nhận xét; đối chiếu 144 file dự đoán của bảng chính với nhật ký: lệch 0; mục 4 (RQ1–RQ4) thuộc C4
- [ ] **B16 · Viết báo cáo phần của B** · tuần 5 · 🔴
  - [ ] Dữ liệu
  - [ ] Phương pháp: bộ phát hiện bất thường, hệ lai
  - [ ] Kết quả S1–S4
  - [ ] Conformal
  - [ ] 6 slide (mục 6)

---

## 3. Làm chung

**File chung:** `README.md`, `configs/`, `Makefile`, `requirements.txt`, `pytest.ini`, `.gitignore`.

- [ ] **C1 · Chốt giao diện chung và bảng ánh xạ nhãn** · tuần 1 · 🔴 · R1
  - [x] Quy ước tên file và schema dữ liệu đã ghi trong `README.md` và `data/README.md`
  - [ ] Họp cuối tuần 1, chốt `configs/label_mapping.yaml` và `configs/features.yaml` · 15/12: đã chốt `label_mapping.yaml` (A4); `features.yaml` còn phần của A12 (`attacker_controllable`, `derived`) chờ kiểm tra định nghĩa cột dẫn xuất · đã chốt chuyển `DNS_QUERY_ID` sang `drop` (mã ngẫu nhiên làm khử trùng lặp bỏ sót bản trùng), chạy lại `make data`, `make splits`, notebook A01, B01 · 19/12 (A12): đã đối chiếu các cột dẫn xuất với mọi dòng S2; `features.yaml` thêm `attacker_settable`, FLOW_DURATION_MILLISECONDS chuyển từ `attacker_controllable` sang `derived`; chờ B xem lại để chốt
- [ ] **C2 · Viết lý do chọn hai bộ dữ liệu** · tuần 2 · 🔴 · R1
  - [ ] Khoảng 0,5 trang trong chương Dữ liệu
- [ ] **C3 · (Tuỳ chọn) Tấn công thích ứng nhắm cả hệ lai (mức 3)** · tuần 5 · 🟢 · R4
  - [ ] Greedy với hàm mục tiêu hạ cả bộ phân loại lẫn bộ bất thường
- [ ] **C4 · Giới thiệu, Kết luận và hạn chế** · tuần 5–6 · 🔴
  - [ ] Trả lời RQ1–RQ4 (`C01_results_summary`, mục 4)
  - [ ] Nêu hạn chế: dữ liệu mô phỏng, tấn công trong không gian đặc trưng…
- [ ] **C5 · Review chéo** · tuần 1–6 · 🔴
  - [ ] Code: review mỗi tuần trước khi merge vào `main`
  - [ ] Báo cáo: review chéo ở tuần 6
- [x] **C6 · Chạy lại toàn bộ từ dữ liệu thô** · tuần 6 · 🔴
  - [x] Môi trường sạch, làm đúng theo README, chạy `make all` · 21/12: CIC-2018 chuyển sang giữ toàn bộ 18,9 triệu flow; thêm `scripts/run_all.py` (chạy pytest, mọi bước, 12 notebook; chạy tiếp được khi bị ngắt) và notebook `colab/run_all_colab.ipynb` để chạy trên Colab High-RAM · 22/12: chạy xong trên Colab Pro (12 nhân ảo, 53 GiB RAM, không GPU), 42/42 bước trong 10 giờ 21 phút; RAM đỉnh 24,5 GiB (train S1 của CIC-2018), `make data` 12,9 GiB; bảng, hình, log và notebook đã chạy đưa vào repo, nhận xét trong notebook cập nhật theo số mới
  - [x] Kết quả khớp với kết quả trong báo cáo · 22/12: so với lần chạy trên máy cá nhân, ở S1–S3 của UNSW, XGBoost, Random Forest, Decision Tree, KNN, Naive Bayes, Isolation Forest, k-means và hệ lai cho đúng cùng số; Logistic Regression lệch nhiều nhất (macro-F1 S2 0,382 → 0,379), SVM và One-Class SVM lệch dưới 0,0001, LOF lệch 1,0 điểm % DR ở S1 (3,50% → 2,48%), phần đối kháng lệch không quá 0,006 Recall, TabPFN tới 0,0014 macro-F1, Autoencoder nhiều hơn (PyTorch trên CPU; DR S1 85,09% → 86,89%). CIC-2018 đổi vì dùng toàn bộ dữ liệu (XGBoost S2 macro-F1 0,749; S3-bruteforce: hệ lai bắt 96,01% so với 0,13% của XGBoost)
- [ ] **C7 · Slide và tập bảo vệ** · tuần 6 · 🔴
  - [ ] 4 slide chung (mục 6)
  - [ ] Mỗi người tập trình bày phần của người kia
- [ ] **C8 · (Tuỳ chọn) S4 trên ba mạng, thêm NF-ToN-IoT-v2** · tuần 6 · 🟢 · R3, R4
  - [x] Code, test và notebook Colab · 24/12: `src/cross.py`, `scripts/07_cross_network.py`, `run_all.py --set c8`, `colab/s4_ba_mang_colab.ipynb`; ToN-IoT có 16,9 triệu flow, còn 1.862.777 sau khử trùng lặp; ngưỡng phân loại lối tắt chốt trong code trước khi có kết quả
  - [ ] Chạy trên Colab (CPU, High-RAM, ước tính 4–5 giờ), gửi lại `ket_qua_C8.zip`
  - [ ] Đưa kết quả vào repo, viết nhận xét: lối tắt nào riêng của một mạng, lối tắt nào mang tính hệ thống
  - [ ] Cập nhật báo cáo và slide

## 6. Báo cáo và slide

### Báo cáo

Cả nhóm viết chung trên [Google Docs](https://docs.google.com/document/d/1PWkizUIBAZn_pZc29BnB8rvbn9BH37Zu/edit).

- [ ] **Chương 1. Giới thiệu:** vấn đề, mục tiêu, câu hỏi nghiên cứu RQ1–RQ4 · viết: chung
- [x] **Chương 2. Dữ liệu:** hai bộ dữ liệu, lý do chọn, làm sạch, EDA, ánh xạ nhãn · viết: B (A viết phần UNSW) · review: A · A viết cả chương vào file Word ngày 07/12, chờ review
- [ ] **Chương 3. Phương pháp:** tiền xử lý, bộ phân loại, bộ phát hiện bất thường, hệ lai · viết: A (tiền xử lý, bộ phân loại), B (bộ bất thường, hệ lai) · review chéo · đã viết mục 3.6 (kịch bản, cách chia, thước đo) ngày 07/12; mục 3.2 (tiền xử lý) và 3.3 (bộ phân loại, Bảng 3.1) ngày 18/12, còn chờ kết quả A7, A8
- [ ] **Chương 4. Kết quả S1–S4:** bảng chính, biểu đồ sụt giảm · viết: B · review: A · đã viết mục 4.1 cho các bước dữ liệu ngày 07/12 · 18/12: điền S1, S2 của bảy bộ phân loại vào Bảng 4.1, thêm Bảng 4.2 và Hình 4.1 (so sánh ở S2, mục 4.2), viết mục 4.4 cho bộ phân loại (Hình 4.3); bảng S3, S4 và hình sụt giảm đổi số thành Bảng 4.3, 4.4 và Hình 4.2
- [ ] **Chương 5. Phân tích lỗi:** confusion matrix, SHAP, shortcut, case study, dịch chuyển · viết: A (SHAP, shortcut, case study), B (confusion matrix, dịch chuyển) · review chéo
- [ ] **Chương 6. Mở rộng:** tấn công đối kháng, phòng vệ, conformal · viết: A (đối kháng), B (conformal, mức 2) · review chéo
- [ ] **Chương 7. Kết luận, hạn chế:** trả lời RQ1–RQ4, hạn chế, hướng phát triển · viết: chung

### Slide (khoảng 15 slide: A 5, B 6, chung 4)

- [ ] **Slide 1** · Tiêu đề, thành viên · chung
- [ ] **Slide 2** · Vấn đề: “Accuracy 99% có thật không?” · chung
- [ ] **Slide 3** · Dữ liệu và lý do chọn hai bộ NetFlow chuẩn hoá · B
- [ ] **Slide 4** · Kiến trúc hệ thống: bộ phân loại và bộ phát hiện bất thường · A
- [ ] **Slide 5** · Thước đo và lý do không dùng Accuracy · A
- [ ] **Slide 6** · Bảng 4 kịch bản (slide quan trọng nhất) · B
- [ ] **Slide 7** · Biểu đồ sụt giảm S1 → S4 · B
- [ ] **Slide 8** · Zero-day: bộ phát hiện bất thường cứu được bao nhiêu? · B
- [ ] **Slide 9** · SHAP và bằng chứng shortcut · A
- [ ] **Slide 10** · Dịch chuyển phân phối giữa hai mạng · B
- [ ] **Slide 11** · Tấn công đối kháng: Recall theo ε · A
- [ ] **Slide 12** · Phòng vệ và đánh đổi · A
- [ ] **Slide 13** · Conformal: đảm bảo FPR và khi nào bị phá vỡ · B
- [ ] **Slide 14** · Kết luận và hạn chế · chung
- [ ] **Slide 15** · Hỏi đáp · chung

---

## 7. Kiểm tra trước khi nộp

- [ ] Mọi bước fit (chuẩn hoá, SMOTE, chọn đặc trưng) nằm trong Pipeline, chỉ fit trên train · A
- [ ] Không có bản ghi trùng giữa train và test ở S2–S4 · B
- [ ] Không còn cột IP trong dữ liệu đưa vào mô hình · A (UNSW), B (CIC)
- [ ] Họ tấn công bị giấu ở S3 không xuất hiện khi train, tuning hay chọn ngưỡng · B
- [ ] Threat model của phần tấn công đối kháng được mô tả rõ · A
- [ ] Không dùng Accuracy làm thước đo chính; mọi bảng ghi rõ bộ dữ liệu, kịch bản, kích thước tập · chung
- [ ] `random_state` cố định; chạy lại từ dữ liệu thô cho cùng kết quả (C6) · chung
- [ ] Mỗi người trả lời được câu hỏi về phần của người kia · chung
- [ ] Trích dẫn đầy đủ nguồn dữ liệu và tài liệu tham khảo · chung

---

## 8. Cân đối khối lượng và quy định làm việc

| Mức ưu tiên | A | B | Chung |
|---|---|---|---|
| 🔴 Bắt buộc | 9 | 10 | 6 |
| 🟡 Nên có | 4 | 3 | 0 |
| 🟢 Có thì tốt | 2 | 3 | 2 |
| **Tổng** | **15** | **16** | **8** |

Số nhiệm vụ không phản ánh đúng khối lượng: A có vài nhiệm vụ lớn (A6, A12), B phải xử lý bộ dữ liệu nặng nhất (B1) và chạy nhiều kịch bản nhất (B8). Nếu sau tuần 2 một bên quá tải, chuyển bớt B10 hoặc A11 cho người còn lại.

- Họp 2 lần mỗi tuần, mỗi lần khoảng 30 phút: đầu tuần chia việc, cuối tuần demo kết quả và cập nhật checklist này.
- Mỗi nhiệm vụ một nhánh Git đặt theo mã (ví dụ `a6-classifiers`, `b8-s3-s4`); chạy `make test`, người còn lại review rồi mới merge vào `main`.
- Code dùng lại đặt trong `src/`; notebook chỉ để khám phá và vẽ hình, mỗi người chỉ sửa notebook có tiền tố của mình.
- Mọi thí nghiệm ghi bằng `tracking.log_experiment`, kể cả thí nghiệm thất bại.
- Nhiệm vụ 🔴 có nguy cơ trễ quá 2 ngày: báo ngay cho người kia, người kia hỗ trợ, tạm dừng các nhiệm vụ 🟢.
