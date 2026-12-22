"""Bộ phát hiện bất thường; chỉ train trên flow Benign, chạy SAU bộ phân loại trong hệ lai.  Phụ trách: B (B5)

Quy ước: điểm bất thường càng CAO càng bất thường. Lưu ý score_samples của sklearn ngược lại
(cao = bình thường), nên phải đổi dấu trong anomaly_score.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src import config, preprocessing

MODEL_NAMES = ("iforest", "ocsvm", "lof", "kmeans")
OPTIONAL_MODELS = ("autoencoder",)  # B14, cần thư viện torch; make anomaly không chạy (xem make autoencoder)
AE_SCORES = ("mse", "scaled")       # AutoencoderDetector(score=...): cách gộp sai số tái tạo các cột
# One-Class SVM: Nystroem biến mỗi dòng thành 300 số thực 8 byte; đo được lúc fit cần thêm khoảng 3,2 lần chừng đó (C6).
# Với 9,3 triệu flow Benign ở S1 của CIC-2018 đầy đủ là khoảng 70 GB, quá RAM của Colab High-RAM. Giới hạn 2 triệu dòng
# cần khoảng 15 GB và lớn hơn tập train Benign của mọi kịch bản khác (UNSW lớn nhất 1.285.324 dòng ở S1), nên các kịch
# bản đó vẫn fit trên toàn bộ và ra đúng điểm như trước.
OCSVM_MAX_TRAIN_ROWS = 2_000_000
OCSVM_SCORE_BATCH = 200_000


class _SubsampleScoreWrapper(BaseEstimator):
    """Bọc estimator tốn thời gian hoặc bộ nhớ khi fit trên nhiều dòng (LOF, One-Class SVM): fit trên một mẫu
    xác định không quá max_samples dòng, chấm điểm theo lô batch_size dòng.

    dtype: kiểu số chuyển X sang trước khi fit và chấm; None là giữ nguyên (One-Class SVM giữ float64 như trước C6).
    """

    def __init__(
        self,
        estimator,
        max_samples: int = 10_000,
        batch_size: int = 25_000,
        dtype: str | None = "float32",
        random_state: int = config.RANDOM_STATE,
    ):
        self.estimator = estimator
        self.max_samples = max_samples
        self.batch_size = batch_size
        self.dtype = dtype
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=self.dtype)
        if len(X_arr) == 0:
            raise ValueError("Không thể fit bộ phát hiện bất thường trên tập rỗng")
        if len(X_arr) > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            idx = np.sort(rng.choice(len(X_arr), size=self.max_samples, replace=False))
            X_fit = X_arr[idx]
        else:
            X_fit = X_arr

        est = clone(self.estimator)
        if isinstance(est, LocalOutlierFactor) and est.n_neighbors >= len(X_fit):
            est.set_params(n_neighbors=max(1, len(X_fit) - 1))
        est.fit(X_fit)
        self.estimator_ = est
        return self

    def score_samples(self, X) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        X_arr = np.asarray(X, dtype=self.dtype)
        if len(X_arr) == 0:
            return np.empty(0, dtype=float)
        scorer = (
            self.estimator_.score_samples
            if hasattr(self.estimator_, "score_samples")
            else self.estimator_.decision_function
        )
        chunks = [scorer(X_arr[i : i + self.batch_size]) for i in range(0, len(X_arr), self.batch_size)]
        return np.concatenate(chunks).astype(float, copy=False)


class KMeansDetector(BaseEstimator):
    """Điểm bất thường = khoảng cách tới tâm cụm gần nhất.  (B5)"""

    def __init__(self, n_clusters: int = 8, random_state: int = config.RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            raise ValueError("Không thể fit KMeansDetector trên tập rỗng")
        k = min(self.n_clusters, len(X_arr))
        if len(X_arr) <= 20_000:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init="auto")
        else:
            km = MiniBatchKMeans(n_clusters=k, random_state=self.random_state, batch_size=4096, n_init="auto")
        km.fit(X_arr)
        self.kmeans_ = km
        return self

    def score_samples(self, X) -> np.ndarray:
        """Theo quy ước sklearn: càng cao càng bình thường, tức là trả về −khoảng cách."""
        check_is_fitted(self, "kmeans_")
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            return np.empty(0, dtype=float)
        batch_size = 50_000
        dists = [self.kmeans_.transform(X_arr[i : i + batch_size]).min(axis=1)
                 for i in range(0, len(X_arr), batch_size)]
        return -np.concatenate(dists).astype(float, copy=False)


def torch_device(spec: str = "auto"):
    """torch.device của "auto" (GPU nếu có CUDA, không thì CPU), "cpu" hoặc "cuda".  (B14)"""
    import torch

    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec != "cpu" and not spec.startswith("cuda"):
        raise ValueError(f"device phải là 'auto', 'cpu' hoặc 'cuda', nhận được {spec!r}")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' nhưng máy không có GPU dùng được (torch.cuda.is_available() là False)")
    return torch.device(spec)


class AutoencoderDetector(BaseEstimator):
    """Autoencoder học tái tạo lưu lượng Benign (PyTorch); điểm bất thường = sai số tái tạo.  (B14)

    - device: "auto" chạy trên GPU (CUDA) nếu máy có, không thì CPU; hoặc ghi rõ "cpu", "cuda". Trên CPU, với
      tham số mặc định, mô hình và điểm giống hệt bản trước khi có các tham số device, lr_patience, score.
    - max_samples: số dòng train tối đa (lấy mẫu ngẫu nhiên); None là train trên mọi dòng.
    - val_fraction: phần dòng giữ lại làm val cho early stopping (dừng sau patience epoch val MSE không giảm,
      lấy lại trọng số của epoch tốt nhất).
    - lr_patience: số epoch val MSE không giảm thì giảm learning rate một nửa (ReduceLROnPlateau, thấp nhất
      lr / 64); 0 là giữ nguyên learning rate.
    - score: cách gộp sai số tái tạo của các cột thành điểm (AE_SCORES):
        "mse"     trung bình bình phương sai số của các cột;
        "scaled"  bình phương sai số của mỗi cột chia cho MSE của chính cột đó trên phần val (feature_mse_,
                  Benign không dùng để train) rồi lấy trung bình, để cột khó tái tạo không lấn át các cột khác;
                  mẫu số không nhỏ hơn SCALE_FLOOR × trung bình feature_mse_.
      Đổi score sau khi fit (set_params) không cần train lại.
    torch được import bên trong hàm để module nhẹ khi chưa cần.
    """

    SCALE_FLOOR = 0.01

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (64, 32),
        latent_dim: int = 16,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        score_batch_size: int = 32_768,
        epochs: int = 20,
        patience: int = 4,
        val_fraction: float = 0.1,
        max_samples: int | None = 200_000,
        clip_value: float = 20.0,
        lr_patience: int = 0,
        score: str = "mse",
        device: str = "auto",
        random_state: int = config.RANDOM_STATE,
    ):
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.score_batch_size = score_batch_size
        self.epochs = epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.max_samples = max_samples
        self.clip_value = clip_value
        self.lr_patience = lr_patience
        self.score = score
        self.device = device
        self.random_state = random_state

    def _to_clean_array(self, X) -> np.ndarray:
        if hasattr(X, "toarray"):
            X = X.toarray()
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"AutoencoderDetector yêu cầu mảng 2 chiều, nhận được dạng {arr.shape}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=self.clip_value, neginf=-self.clip_value)
        return np.clip(arr, -self.clip_value, self.clip_value)

    def _check_score(self) -> None:
        if self.score not in AE_SCORES:
            raise ValueError(f"score phải là một trong {AE_SCORES}, nhận được {self.score!r}")

    @staticmethod
    def _build_network(input_dim: int, hidden_dims: tuple[int, ...], latent_dim: int, dropout: float):
        import torch.nn as nn

        enc_layers: list[nn.Module] = []
        in_d = input_dim
        for i, h in enumerate(hidden_dims):
            enc_layers.append(nn.Linear(in_d, h))
            if i == 0:
                enc_layers.append(nn.LayerNorm(h))
            enc_layers.append(nn.ReLU())
            if i == 0 and dropout > 0:
                enc_layers.append(nn.Dropout(dropout))
            in_d = h
        enc_layers.append(nn.Linear(in_d, latent_dim))

        dec_layers: list[nn.Module] = []
        in_d = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(in_d, h))
            dec_layers.append(nn.ReLU())
            in_d = h
        dec_layers.append(nn.Linear(in_d, input_dim))

        class _TabularAutoencoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(*enc_layers)
                self.decoder = nn.Sequential(*dec_layers)

            def forward(self, x):
                return self.decoder(self.encoder(x))

        return _TabularAutoencoder()

    def _mean_mse(self, model, data_tensor, torch_mod) -> float:
        model.eval()
        total_sq = 0.0
        n_rows = data_tensor.shape[0]
        with torch_mod.no_grad():
            for start in range(0, n_rows, self.score_batch_size):
                xb = data_tensor[start : start + self.score_batch_size]
                recon = model(xb)
                total_sq += float(((recon - xb) ** 2).mean(dim=1).sum().item())
        return total_sq / n_rows

    def _feature_mse(self, model, data_tensor, torch_mod) -> np.ndarray:
        """MSE tái tạo của từng cột trên data_tensor (float64)."""
        model.eval()
        total = torch_mod.zeros(data_tensor.shape[1], dtype=torch_mod.float64, device=data_tensor.device)
        with torch_mod.no_grad():
            for start in range(0, data_tensor.shape[0], self.score_batch_size):
                xb = data_tensor[start : start + self.score_batch_size]
                total += ((model(xb) - xb) ** 2).sum(dim=0, dtype=torch_mod.float64)
        return (total / data_tensor.shape[0]).cpu().numpy()

    def fit(self, X, y=None):
        import torch
        import torch.nn as nn

        self._check_score()
        device = torch_device(self.device)
        X_arr = self._to_clean_array(X)
        if len(X_arr) == 0:
            raise ValueError("Không thể fit AutoencoderDetector trên tập rỗng")

        rng = np.random.default_rng(self.random_state)
        torch.manual_seed(self.random_state)

        if self.max_samples is not None and len(X_arr) > self.max_samples:
            keep = np.sort(rng.choice(len(X_arr), size=self.max_samples, replace=False))
            X_fit = X_arr[keep]
        else:
            X_fit = X_arr

        n_total, input_dim = X_fit.shape
        use_val = n_total >= 20 and 0.0 < self.val_fraction < 0.5
        if use_val:
            perm = rng.permutation(n_total)
            n_val = max(1, int(round(n_total * self.val_fraction)))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            X_tr_t = torch.from_numpy(np.ascontiguousarray(X_fit[tr_idx])).to(device)
            X_val_t = torch.from_numpy(np.ascontiguousarray(X_fit[val_idx])).to(device)
        else:
            X_tr_t = torch.from_numpy(np.ascontiguousarray(X_fit)).to(device)
            X_val_t = None
        del X_arr, X_fit

        model = self._build_network(input_dim, tuple(self.hidden_dims), self.latent_dim, self.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = None
        if self.lr_patience > 0:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=self.lr_patience, min_lr=self.lr / 64)
        criterion = nn.MSELoss()

        train_losses: list[float] = []
        val_losses: list[float] = []
        lrs: list[float] = []
        best_metric = float("inf")
        best_epoch = 1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
        n_tr = X_tr_t.shape[0]
        bs = max(1, min(self.batch_size, n_tr))

        for epoch in range(1, self.epochs + 1):
            model.train()
            lrs.append(float(optimizer.param_groups[0]["lr"]))
            order = torch.from_numpy(rng.permutation(n_tr)).to(device)
            # Cộng loss trên thiết bị (float64), chỉ đọc về cuối epoch: trên GPU, đọc từng bước làm chậm vòng train
            ep_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            ep_count = 0
            for start in range(0, n_tr, bs):
                idx = order[start : start + bs]
                xb = X_tr_t[idx]
                optimizer.zero_grad(set_to_none=True)
                recon = model(xb)
                loss = criterion(recon, xb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ep_loss_sum += loss.detach().double() * xb.shape[0]
                ep_count += xb.shape[0]

            tr_loss = float(ep_loss_sum.item()) / max(1, ep_count)
            if not np.isfinite(tr_loss):
                raise FloatingPointError(f"Autoencoder loss không hữu hạn tại epoch {epoch}: {tr_loss}")
            train_losses.append(tr_loss)
            if X_val_t is not None:
                v_loss = self._mean_mse(model, X_val_t, torch)
                val_losses.append(v_loss)
                monitor = v_loss
            else:
                val_losses.append(tr_loss)
                monitor = tr_loss

            if not np.isfinite(monitor):
                raise FloatingPointError(f"Autoencoder validation loss không hữu hạn tại epoch {epoch}: {monitor}")
            if scheduler is not None:
                scheduler.step(monitor)

            if monitor < best_metric - 1e-7:
                best_metric = monitor
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if self.patience > 0 and no_improve >= self.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        self.device_ = str(device)
        self.n_features_in_ = input_dim
        self.input_dim_ = input_dim
        self.n_train_samples_ = n_tr
        self.train_losses_ = train_losses
        self.val_losses_ = val_losses
        self.lrs_ = lrs
        self.best_epoch_ = best_epoch
        self.feature_mse_ = self._feature_mse(model, X_val_t if X_val_t is not None else X_tr_t, torch)
        return self

    def score_samples(self, X) -> np.ndarray:
        """Theo quy ước sklearn: càng cao càng bình thường, tức là trả về −(sai số tái tạo theo score)."""
        import torch

        check_is_fitted(self, "model_")
        self._check_score()
        X_arr = self._to_clean_array(X)
        if len(X_arr) == 0:
            return np.empty(0, dtype=float)
        if X_arr.shape[1] != self.input_dim_:
            raise ValueError(f"Số đặc trưng không khớp: kỳ vọng {self.input_dim_}, nhận được {X_arr.shape[1]}")

        self.model_.eval()
        device = next(self.model_.parameters()).device
        weights = None
        if self.score == "scaled":
            scale = np.maximum(self.feature_mse_, max(self.SCALE_FLOOR * float(self.feature_mse_.mean()), 1e-12))
            weights = torch.from_numpy((1.0 / scale).astype(np.float32)).to(device)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_arr), self.score_batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(X_arr[start : start + self.score_batch_size])).to(device)
                err = (self.model_(xb) - xb) ** 2
                if weights is not None:
                    err = err * weights
                mse = err.mean(dim=1).cpu().numpy()
                chunks.append(-mse.astype(np.float64, copy=False))
        return np.concatenate(chunks)


def make_detector(name: str, seed: int = config.RANDOM_STATE) -> Pipeline:
    """Trả về Pipeline CHƯA fit: build_preprocessor(kind="distance") + detector.  (B5, B14)

    - iforest: Isolation Forest (200 cây, max_samples=256).
    - ocsvm: Nystroem (RBF) + SGDOneClassSVM chạy tuyến tính trên hàng trăm nghìn flow; qua wrapper fit trên
      không quá OCSVM_MAX_TRAIN_ROWS flow Benign và chấm điểm theo lô (C6).
    - lof: LocalOutlierFactor(novelty=True) qua wrapper lấy mẫu 10.000 flow Benign và chấm điểm theo lô.
    - kmeans: KMeansDetector (khoảng cách Euclid tới tâm cụm gần nhất).
    - autoencoder (tuỳ chọn B14, cần torch): AutoencoderDetector học tái tạo Benign, chấm bằng MSE.
    """
    valid = (*MODEL_NAMES, *OPTIONAL_MODELS)
    if name not in valid:
        raise ValueError(f"detector phải là một trong {valid}, nhận được {name!r}")

    pre = preprocessing.build_preprocessor(kind="distance", seed=seed)
    if name == "iforest":
        det = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=-1)
    elif name == "ocsvm":
        det = _SubsampleScoreWrapper(
            Pipeline([
                ("nystroem", Nystroem(kernel="rbf", n_components=300, random_state=seed)),
                ("sgd_ocsvm", SGDOneClassSVM(nu=0.05, random_state=seed)),
            ]),
            max_samples=OCSVM_MAX_TRAIN_ROWS,
            batch_size=OCSVM_SCORE_BATCH,
            dtype=None,
            random_state=seed,
        )
    elif name == "lof":
        det = _SubsampleScoreWrapper(
            LocalOutlierFactor(n_neighbors=20, novelty=True, algorithm="brute", metric="euclidean", n_jobs=-1),
            max_samples=10_000,
            batch_size=25_000,
            random_state=seed,
        )
    elif name == "autoencoder":
        det = AutoencoderDetector(random_state=seed)
    else:
        det = KMeansDetector(n_clusters=8, random_state=seed)

    return Pipeline([("preprocess", pre), ("detector", det)])


def anomaly_score(detector, X) -> np.ndarray:
    """Điểm bất thường (càng cao càng bất thường) cho mọi loại detector ở trên.  (B5)"""
    if hasattr(detector, "score_samples"):
        raw = detector.score_samples(X)
    elif hasattr(detector, "decision_function"):
        raw = detector.decision_function(X)
    else:
        raise TypeError("detector phải cài score_samples hoặc decision_function")

    scores = -np.asarray(raw, dtype=float)
    if scores.ndim != 1:
        raise ValueError(f"anomaly_score phải là mảng 1 chiều, nhận được dạng {scores.shape}")
    if np.isnan(scores).any():
        raise ValueError("anomaly_score chứa giá trị NaN")
    return scores
