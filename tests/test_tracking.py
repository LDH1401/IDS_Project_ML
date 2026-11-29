"""Kiểm tra quy ước tên file, lưu/đọc dự đoán và nhật ký thí nghiệm (phần hạ tầng đã viết sẵn)."""
import numpy as np
import pytest

from src import config, plots, tracking


def test_ten_file_du_doan_dung_quy_uoc(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREDS_DIR", tmp_path)
    path = tracking.pred_path("unsw", "S3-dos", "hybrid")
    assert path == tmp_path / "unsw_S3-dos_hybrid.parquet"
    assert tracking.parse_pred_name(path) == {"dataset": "unsw", "scenario": "S3-dos", "model": "hybrid"}


def test_tu_choi_ten_sai_quy_uoc():
    with pytest.raises(ValueError):
        tracking.pred_path("unsw", "S3_dos", "xgb")      # gạch dưới trong tên kịch bản
    with pytest.raises(ValueError):
        tracking.pred_path("nsl-kdd", "S1", "xgb")       # bộ dữ liệu không thuộc đề tài
    with pytest.raises(ValueError):
        plots.save_fig(None, "Recall vs eps")            # tên hình thiếu mã nhiệm vụ


def test_luu_va_doc_du_doan(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREDS_DIR", tmp_path)
    tracking.save_preds("cic2018", "S1", "rf", row_id=[0, 1, 2],
                        y_true=["benign", "dos", "dos"], y_pred=["benign", "dos", "benign"],
                        score=[0.1, 0.9, 0.4])
    preds = tracking.load_preds("cic2018", "S1", "rf")
    assert list(preds.columns) == [config.ID_COL, "y_true", "y_pred", "score"]
    assert len(preds) == 3


def test_nhat_ky_tach_file_theo_nguoi(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path)
    tracking.log_experiment("A", "A6", "unsw", "S1", "xgb",
                            params={"max_depth": 6}, metrics={"macro_f1": np.float32(0.91)})
    tracking.log_experiment("A", "A6", "unsw", "S2", "xgb")
    tracking.log_experiment("B", "B5", "cic2018", "S1", "iforest")
    assert (tmp_path / "experiments_A.csv").exists()
    assert (tmp_path / "experiments_B.csv").exists()
    log = tracking.load_experiments()
    assert len(log) == 3
    assert set(log["who"]) == {"A", "B"}
    with pytest.raises(ValueError):
        tracking.log_experiment("C", "C1", "unsw", "S1", "xgb")
