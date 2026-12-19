"""Tiền xử lý dùng chung cho bộ phân loại và bộ phát hiện bất thường.  Phụ trách: A (A5)

Mọi bước nằm trong sklearn Pipeline để chỉ fit trên tập train (tránh rò rỉ dữ liệu).

Ba nhóm cột, khai báo trong configs/features.yaml:
    categorical   PROTOCOL, L7_PROTO: lấy phần nguyên, one-hot, gộp giá trị hiếm
    codes         cột số mang ý nghĩa mã (cổng, TTL, cờ TCP, mã ICMP/DNS/FTP): chỉ chuẩn hoá
    còn lại       độ lớn (byte, gói, thời gian, tốc độ, độ dài gói): log1p rồi chuẩn hoá
kind="tree" giữ nguyên giá trị của hai nhóm cột số: cây không cần chuẩn hoá, và log1p không đổi
thứ tự các giá trị nên không đổi cách cây chia nhánh. Ngoại lệ duy nhất: cột độ lớn bị chặn trên ở
FLOAT32_MAX (xem _clip_float32).
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils import resample

from src import config

# Mô hình cây của sklearn và XGBoost ép dữ liệu về float32: giá trị lớn hơn mức này thành vô cực và gây lỗi
FLOAT32_MAX = float(np.finfo(np.float32).max)

# Cột không bao giờ đưa vào mô hình
NON_FEATURE_COLS = (config.ID_COL, config.ATTACK_COL, "Label", config.LABEL_BIN, config.LABEL_FAMILY)

KINDS = ("tree", "distance")
SELECT_METHODS = ("mi", "rf")

# Giá trị của cột phân loại chiếm dưới 0,01% số dòng train được gộp vào một cột chung
# "<cột>_infrequent_sklearn"; giá trị chưa gặp lúc train cũng rơi vào cột này. Không dùng ngưỡng 0,1%:
# nhiều mã gắn với một họ nằm giữa hai ngưỡng, ví dụ ở CIC-2018, L7_PROTO 127 chỉ chiếm 0,057% train S2
# nhưng 80% số flow có mã này thuộc họ other.
RARE_MIN_FREQUENCY = 1e-4

# select_k: điểm của từng cột tính trên tối đa từng này dòng train, lấy mẫu phân tầng theo nhãn
SELECT_MAX_ROWS = 20_000


def feature_columns(df: pd.DataFrame, exclude_groups: tuple[str, ...] = ()) -> list[str]:
    """Danh sách cột đưa vào mô hình, giữ thứ tự cột của df.  (A5, A10)

    Bỏ: NON_FEATURE_COLS, các cột trong features.yaml → drop và labels, và các nhóm trong
    features.yaml → shortcut_candidates có tên trong exclude_groups, ví dụ ("ttl", "port"),
    dùng cho thí nghiệm loại bỏ shortcut (A10).

    splits.dedup_columns khử trùng lặp theo đúng các cột này (cộng label_family): đổi danh sách mặc định
    thì phải tạo lại file chia.
    """
    cfg = config.load_yaml("features")
    groups = cfg["shortcut_candidates"]
    if isinstance(exclude_groups, str):
        exclude_groups = (exclude_groups,)
    unknown = [g for g in exclude_groups if g not in groups]
    if unknown:
        raise ValueError(f"Nhóm shortcut không có trong features.yaml: {unknown}. Các nhóm hiện có: {list(groups)}")

    skip = {*NON_FEATURE_COLS, *cfg["drop"], *cfg["labels"]}
    for group in exclude_groups:
        skip.update(groups[group])
    cols = [c for c in df.columns if c not in skip]
    not_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if not_numeric:
        raise ValueError(f"Cột không phải số, không đưa vào mô hình được: {not_numeric}")
    return cols


def build_preprocessor(kind: str = "tree", select_k: int | None = None,
                       pca_components: int | float | None = None, select_by: str = "mi",
                       seed: int = config.RANDOM_STATE, one_hot: bool = True) -> Pipeline:
    """Trả về Pipeline tiền xử lý CHƯA fit.  (A5)

    kind="tree":     cho Decision Tree, Random Forest, XGBoost: cột số giữ nguyên, trừ việc chặn trên
                     cột độ lớn ở FLOAT32_MAX
    kind="distance": cho LR, SVM, KNN, Naive Bayes và bộ phát hiện bất thường:
                     log1p cho cột độ lớn, rồi StandardScaler cho mọi cột số
    Cả hai kiểu: PROTOCOL, L7_PROTO lấy phần nguyên (L7_PROTO 7.178 là HTTP.Amazon → 7 là HTTP) rồi
    one-hot; giá trị hiếm (RARE_MIN_FREQUENCY) và giá trị chưa gặp lúc train vào chung một cột.
    one_hot=False (chỉ với kind="tree"): hai cột này giữ phần nguyên, không one-hot, nên đầu ra có đúng các
                    cột đầu vào. Dành cho mô hình tự xử lý cột hạng mục: TabPFN (A14) chạy chậm dần theo số
                    cột, mà one-hot trên vài nghìn dòng train biến 39 cột thành khoảng 100.

    select_k:       giữ select_k cột có điểm cao nhất theo select_by: "mi" (mutual information) hoặc
                    "rf" (độ quan trọng của Random Forest). Cần nhãn y khi fit, nên bộ phát hiện
                    bất thường (fit không có nhãn) không dùng được.
    pca_components: PCA ở bước cuối; số nguyên là số thành phần, số thực trong (0, 1) là tỉ lệ
                    phương sai cần giữ. Chỉ dùng với kind="distance", vì PCA cần dữ liệu đã chuẩn hoá.

    Đầu vào: DataFrame có tên cột, ví dụ df[feature_columns(df)]. Cột nhãn, định danh nếu lẫn vào
    cũng bị bỏ qua. Đầu ra: DataFrame, cùng tên cột với get_feature_names_out().
    """
    if kind not in KINDS:
        raise ValueError(f"kind phải là một trong {KINDS}, nhận {kind!r}")
    if select_by not in SELECT_METHODS:
        raise ValueError(f"select_by phải là một trong {SELECT_METHODS}, nhận {select_by!r}")
    if select_k is not None and not (isinstance(select_k, (int, np.integer)) and select_k >= 1):
        raise ValueError(f"select_k phải là số nguyên ≥ 1 hoặc None, nhận {select_k!r}")
    if pca_components is not None and kind != "distance":
        raise ValueError('PCA cần dữ liệu đã log1p và chuẩn hoá: dùng kind="distance"')
    if not one_hot and kind != "tree":
        raise ValueError('one_hot=False chỉ dùng với kind="tree": mã giao thức không chuẩn hoá theo khoảng cách được')

    cfg = config.load_yaml("features")
    categorical, codes = tuple(cfg["categorical"]), tuple(cfg["codes"])
    not_magnitude = (*categorical, *codes, *NON_FEATURE_COLS, *cfg["drop"], *cfg["labels"])
    if kind == "tree":
        magnitude_step = FunctionTransformer(_clip_float32, feature_names_out="one-to-one")
        code_step = "passthrough"
    else:
        magnitude_step = Pipeline([("log1p", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                                   ("scale", StandardScaler())])
        code_step = StandardScaler()
    category_step = Pipeline([
        ("integer", FunctionTransformer(_integer_part, feature_names_out="one-to-one")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_MIN_FREQUENCY,
                                 sparse_output=False) if one_hot else "passthrough"),
    ])
    columns = ColumnTransformer([
        ("magnitude", magnitude_step, partial(_columns, names=not_magnitude, inside=False)),
        ("code", code_step, partial(_columns, names=codes, inside=True)),
        ("category", category_step, partial(_columns, names=categorical, inside=True)),
    ], verbose_feature_names_out=False)

    steps = [("columns", columns)]
    if select_k is not None:
        score = partial(_feature_scores, method=select_by, max_rows=SELECT_MAX_ROWS, seed=seed)
        steps.append(("select", SelectKBest(score, k=select_k)))
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=seed)))
    return Pipeline(steps).set_output(transform="pandas")


# Các hàm dưới đây nằm ở cấp module (không dùng lambda) để Pipeline pickle và clone được.

def _columns(X: pd.DataFrame, names: tuple[str, ...], inside: bool) -> list[str]:
    """Các cột của X có (inside=True) hoặc không có (inside=False) trong names, giữ thứ tự cột của X."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Tiền xử lý cần DataFrame có tên cột, ví dụ df[preprocessing.feature_columns(df)]")
    return [c for c in X.columns if (c in names) == inside]


def _log1p(X):
    """log(1 + x) cho cột độ lớn; báo lỗi khi gặp giá trị âm thay vì lặng lẽ tạo ra NaN."""
    if (np.asarray(X) < 0).any():
        raise ValueError("log1p: cột độ lớn có giá trị âm. Dữ liệu đã làm sạch không có giá trị âm; kiểm tra đầu vào")
    return np.log1p(X)


def _clip_float32(X):
    """Chặn trên cột độ lớn ở FLOAT32_MAX (kind="tree"). Chỉ CIC-2018 có giá trị vượt mức này: 59 dòng
    SRC_TO_DST_SECOND_BYTES tới 6,6e304 (tốc độ tính khi thời lượng gần bằng 0). Thứ tự các giá trị
    không đổi nên cây chia nhánh như cũ; các giá trị vượt mức chỉ không còn phân biệt được với nhau."""
    return np.minimum(X, FLOAT32_MAX)


def _integer_part(X):
    """Phần nguyên của mã giao thức, kiểu số nguyên để tên cột one-hot gọn (L7_PROTO_7, không phải L7_PROTO_7.0)."""
    return np.floor(X).astype("int64")


def _feature_scores(X, y, method: str = "mi", max_rows: int = SELECT_MAX_ROWS,
                    seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Điểm của từng cột cho SelectKBest: mutual information ("mi") hoặc độ quan trọng Random Forest ("rf").

    Tính trên tối đa max_rows dòng lấy mẫu phân tầng theo y: MI trên vài trăm nghìn dòng mất nhiều phút.
    """
    if y is None:
        raise ValueError("select_k cần nhãn y khi fit. Bộ phát hiện bất thường fit không có nhãn: bỏ select_k")
    if len(y) > max_rows:
        X, y = resample(X, y, n_samples=max_rows, replace=False, stratify=y, random_state=seed)
    if method == "mi":
        return mutual_info_classif(X, y, random_state=seed)
    forest = RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=seed)
    return forest.fit(X, y).feature_importances_
