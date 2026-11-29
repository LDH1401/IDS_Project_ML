# Chạy lại toàn bộ dự án:  make all   (nhiệm vụ C6)
# Chạy từng bước:          make data | splits | classify | anomaly | attack | report
# Kiểm tra tự động:        make test
# Dùng Python khác:        make all PYTHON=.venv/bin/python

PYTHON ?= python

.PHONY: all setup test data splits classify anomaly attack report

all: data splits classify anomaly attack report

setup: ; $(PYTHON) -m pip install -r requirements.txt
test: ; $(PYTHON) -m pytest
data: ; $(PYTHON) scripts/01_prepare_data.py --dataset all
splits: ; $(PYTHON) scripts/02_make_splits.py
classify: ; $(PYTHON) scripts/03_run_classifiers.py
anomaly: ; $(PYTHON) scripts/04_run_anomaly_hybrid.py
attack: ; $(PYTHON) scripts/05_run_adversarial.py
report: ; $(PYTHON) scripts/06_make_tables_figures.py
