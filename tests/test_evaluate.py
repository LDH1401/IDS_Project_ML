"""Kiểm tra hàm đánh giá chung (B3). Mọi đáp án đều tính tay được."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import config, evaluate, tracking


def test_nhan_nhi_phan():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 0]
    m = evaluate.evaluate(y_true, y_pred)
    assert (m["n_samples"], m["n_attack"], m["n_benign"]) == (8, 4, 4)
    assert m["detection_rate"] == pytest.approx(3 / 4)
    assert m["fpr"] == pytest.approx(1 / 4)
    assert m["macro_f1"] == pytest.approx(3 / 4)          # F1 của cả hai lớp đều là 3/4
    assert set(m["per_class"]) == {"0", "1"}
    assert "pr_auc" not in m                               # không có score thì không tính
    assert evaluate.detection_rate(y_true, y_pred) == pytest.approx(3 / 4)
    assert evaluate.false_positive_rate(y_true, y_pred) == pytest.approx(1 / 4)


def test_unknown_cua_he_lai_la_canh_bao_nhung_khong_phai_mot_lop():
    y_true = ["benign", "benign", "dos", "dos", "recon"]
    y_pred = ["benign", config.UNKNOWN, "dos", config.UNKNOWN, "benign"]
    m = evaluate.evaluate(y_true, y_pred)                  # tự nhận "benign" là nhãn Benign
    assert m["detection_rate"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 2)
    assert set(m["per_class"]) == {"benign", "dos", "recon"}
    assert m["per_class"]["dos"]["recall"] == pytest.approx(1 / 2)      # "unknown" là đoán sai họ...
    assert m["per_class"]["dos"]["alert_rate"] == pytest.approx(1.0)    # ...nhưng vẫn là cảnh báo
    assert m["per_class"]["recon"]["alert_rate"] == 0.0
    assert m["per_class"]["benign"]["alert_rate"] == pytest.approx(m["fpr"])
    assert m["macro_f1"] == pytest.approx((1 / 2 + 2 / 3 + 0) / 3)       # F1 của benign, dos, recon


def test_pr_auc_va_fpr_tai_detection_rate():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.5, 0.7, 0.8, 0.9])
    assert evaluate.fpr_at_detection_rate(y, score, 0.75) == 0.0            # ngưỡng 0,7: bắt 3/4, không báo nhầm
    assert evaluate.fpr_at_detection_rate(y, score, 1.0) == pytest.approx(1 / 5)   # ngưỡng 0,5: Benign 0,6 bị báo
    m = evaluate.evaluate(y, (score >= 0.5).astype(int), score)
    assert m["fpr_at_dr95"] == pytest.approx(1 / 5)                         # DR ≥ 95% nghĩa là bắt đủ 4/4
    assert m["pr_auc"] == pytest.approx(0.25 * 3 + 0.25 * 4 / 5)            # average precision tính tay
    assert m["roc_auc"] == pytest.approx(19 / 20)                           # 19 trong 20 cặp (tấn công, Benign) đúng


def test_fpr_tai_detection_rate_khong_bo_diem_roc_thang_hang():
    # Mỗi ngưỡng thêm đúng 1 tấn công và 1 Benign nên các điểm ROC thẳng hàng; roc_curve để mặc định
    # sẽ bỏ điểm (0,5; 0,5) và cho kết quả sai là 1,0.
    y = np.array([1, 0] * 4)
    score = np.repeat([0.9, 0.8, 0.7, 0.6], 2)
    assert evaluate.fpr_at_detection_rate(y, score, 0.5) == pytest.approx(0.5)


def test_chi_so_khong_xac_dinh_tra_ve_nan():
    m = evaluate.evaluate([1, 1, 1], [1, 0, 1], score=[0.9, 0.1, 0.8])     # tập test không có Benign
    assert all(math.isnan(m[k]) for k in ("fpr", "pr_auc", "roc_auc", "fpr_at_dr95"))
    assert m["detection_rate"] == pytest.approx(2 / 3)


def test_ket_qua_ghi_duoc_vao_nhat_ky(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path)
    y_true = pd.Series([0, 1, 1, 0], dtype="int8")                          # giống cột label_bin
    score = np.array([0.2, 0.9, 0.4, 0.1], dtype=np.float32)
    m = evaluate.evaluate(y_true, np.array([0, 1, 0, 0]), score)
    json.dumps(m)                                                            # khoá và giá trị đều là kiểu Python
    tracking.log_experiment("B", "B3", "unsw", "S1", "thu", metrics=m)
    logged = json.loads(tracking.load_experiments()["metrics"][0])
    assert logged["per_class"]["1"]["support"] == 2


def test_bao_loi_khi_dau_vao_sai():
    with pytest.raises(ValueError):
        evaluate.evaluate([0, 1], [0, 1, 1])
    with pytest.raises(ValueError):
        evaluate.evaluate([0, 1], [0, 1], score=[0.5, np.nan])
    with pytest.warns(UserWarning, match="Benign"):
        evaluate.evaluate(["Benign", "DoS"], ["Benign", "DoS"])            # tên Attack gốc thay vì label_family
