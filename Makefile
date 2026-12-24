# Chạy lại toàn bộ dự án:  make all   (nhiệm vụ C6)
# Cả notebook, chạy tiếp được khi bị ngắt: python scripts/run_all.py  (C6; trên Colab: colab/run_all_colab.ipynb)
# Chạy từng bước:          make data | splits | classify | anomaly | attack | report
# So sánh mất cân bằng:    make imbalance   (A7, kịch bản S2)
# Tune bộ phân loại:       make tune        (A8, XGBoost ở S2)
# Giá trị SHAP:            make shap        (A9, XGBoost ở S1, S4)
# Loại bỏ shortcut:        make ablation    (A10, XGBoost ở S1, S2, S4)
# Case study bỏ sót:       make cases       (A11, XGBoost ở S2)
# TabPFN so với XGBoost:   make tabpfn      (A14, S2, tập train nhỏ; có GPU thì tự chạy cấu hình đầy đủ hơn)
# Autoencoder (B14):       make autoencoder (B14, S1–S4 so với Isolation Forest; có GPU thì thử 8 ứng viên)
# S4 trên ba mạng (C8):    make cross       (cần thêm CSV NF-ToN-IoT-v2; không thuộc make all, nên chạy trên Colab)
# Chỉ một số kịch bản:     make classify SCENARIOS="S1 S2"   (S3 = mọi S3-<họ>)
# Kiểm tra tự động:        make test
# Dùng Python khác:        make all PYTHON=.venv/bin/python

PYTHON ?= python

.PHONY: all setup test data splits classify imbalance tune tabpfn autoencoder shap ablation cases anomaly attack report \
        cross

all: data splits classify imbalance tune tabpfn autoencoder shap ablation cases anomaly attack report

setup: ; $(PYTHON) -m pip install -r requirements.txt
test: ; $(PYTHON) -m pytest
data: ; $(PYTHON) scripts/01_prepare_data.py --dataset all
splits: ; $(PYTHON) scripts/02_make_splits.py
classify: ; $(PYTHON) scripts/03_run_classifiers.py $(if $(SCENARIOS),--scenarios $(SCENARIOS))
imbalance: ; $(PYTHON) scripts/03_run_classifiers.py --scenarios S2 --imbalance none class_weight undersample smote
tune: ; $(PYTHON) scripts/03_tune_classifier.py
tabpfn: ; $(PYTHON) scripts/03_run_tabpfn.py
autoencoder: ; $(PYTHON) scripts/04_run_autoencoder.py
shap: ; $(PYTHON) scripts/03_explain_shap.py
ablation: ; $(PYTHON) scripts/03_shortcut_ablation.py
cases: ; $(PYTHON) scripts/03_case_study.py
anomaly: ; $(PYTHON) scripts/04_run_anomaly_hybrid.py
attack: ; $(PYTHON) scripts/05_run_adversarial.py
report: ; $(PYTHON) scripts/06_make_tables_figures.py
cross: ; $(PYTHON) scripts/run_all.py --set c8
