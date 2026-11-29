"""Kiểm tra ràng buộc của tấn công đối kháng (A12): chỉ tăng, đúng giới hạn ε, không sửa cột được bảo vệ."""
import numpy as np
from helpers import make_flows, needs_impl

from src import attacks

NOT_FEATURES = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "row_id", "Attack", "label_bin", "label_family"]


def test_file_rang_buoc_hop_le():
    cons = attacks.load_constraints()
    controllable = cons["attacker_controllable"]
    assert set(controllable.values()) <= {"increase", "increase_int"}
    assert not set(controllable) & set(cons["protected"]), "một cột không thể vừa sửa được vừa được bảo vệ"
    assert not set(controllable) & set(cons["derived"]), "cột dẫn xuất phải tính lại, không sửa trực tiếp"


@needs_impl
def test_project_dung_rang_buoc():
    cons = attacks.load_constraints()
    rng = np.random.default_rng(0)
    x0 = make_flows(200, n_duplicates=0).drop(columns=NOT_FEATURES).astype(float)
    x_adv = x0.copy()
    for col in cons["attacker_controllable"]:
        x_adv[col] = x0[col] * rng.uniform(0.5, 3.0, len(x0))   # có dòng bị giảm, có dòng tăng quá ε
    for col in cons["protected"]:
        x_adv[col] = x0[col] + 1                                  # cố tình sửa cột được bảo vệ

    eps = 0.2
    out = attacks.project(x_adv, x0, eps, cons)
    for col, rule in cons["attacker_controllable"].items():
        assert (out[col] >= x0[col] - 1e-9).all(), f"{col}: không được giảm"
        positive = x0[col] > 0
        assert (out.loc[positive, col] <= x0.loc[positive, col] * (1 + eps) + 1e-6).all(), f"{col}: vượt ε"
        if rule == "increase_int":
            assert (out[col] == np.floor(out[col])).all(), f"{col}: phải là số nguyên"
    for col in cons["protected"]:
        assert (out[col] == x0[col]).all(), f"{col}: cột được bảo vệ bị sửa"
