"""Prompt 10: Data Preprocessing, ML Regression Models, Evaluation, and Persistence.

Implements:
    - Leakage-free preprocessing (missing-value validation, train-only StandardScaler,
      reproducible train/val/test split)
    - RandomForestRegressorModel (bootstrap CART ensemble)
    - GradientBoostingRegressorModel (stagewise residual CART boosting)
    - MLPNeuralNetworkModel (2-hidden-layer ReLU MLP trained via Adam with history)
    - Standardized regression metrics (MAE, MSE, RMSE, R^2, train/predict latency)
    - Model saving & loading in results/models/

Note: Implemented in pure vectorized NumPy so all three ML architectures run
reliably even under strict Windows Application Control environments where
third-party Cython .pyd binaries (e.g., scikit-learn) may be blocked.
"""

from __future__ import annotations

import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.ai_models.dataset_generator import FEATURE_COLUMNS, TARGET_COLUMNS

DEFAULT_MODEL_BUNDLE_PATH = (
    Path(__file__).resolve().parents[2] / "results" / "models" / "ai_wireless_optimizer.pkl"
)


@dataclass
class _TreeNode:
    feature_idx: int | None = None
    threshold: float | None = None
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None
    value: np.ndarray | None = None


class _DecisionTreeRegressor:
    """Fast multi-output CART decision tree regressor in pure NumPy."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 4,
        max_features: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(42)
        self.root: _TreeNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_DecisionTreeRegressor":
        y_2d = y[:, None] if y.ndim == 1 else y
        self.root = self._build_tree(X, y_2d, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples < self.min_samples_split or np.all(np.var(y, axis=0) < 1e-12):
            return _TreeNode(value=np.mean(y, axis=0))

        feat_indices = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            feat_indices = self.rng.choice(n_features, size=self.max_features, replace=False)

        best_feat = None
        best_thresh = None
        best_mse = float("inf")
        total_sum = np.sum(y, axis=0)

        for f_idx in feat_indices:
            col = X[:, f_idx]
            order = np.argsort(col)
            col_sorted = col[order]
            y_sorted = y[order]

            # Evaluate split thresholds via prefix sums in O(N log N)
            left_sum = np.cumsum(y_sorted[:-1], axis=0)
            left_sq_sum = np.cumsum(y_sorted[:-1] ** 2, axis=0)
            total_sq_sum = np.sum(y_sorted ** 2, axis=0)

            valid_mask = col_sorted[:-1] < col_sorted[1:] - 1e-12
            if not np.any(valid_mask):
                continue

            left_counts = np.arange(1, n_samples, dtype=float)[:, None]
            right_counts = float(n_samples) - left_counts
            right_sum = total_sum[None, :] - left_sum
            right_sq_sum = total_sq_sum[None, :] - left_sq_sum

            left_sse = np.sum(left_sq_sum - (left_sum ** 2) / left_counts, axis=1)
            right_sse = np.sum(right_sq_sum - (right_sum ** 2) / right_counts, axis=1)
            total_sse = left_sse + right_sse
            total_sse[~valid_mask] = float("inf")

            idx_min = int(np.argmin(total_sse))
            if total_sse[idx_min] < best_mse:
                best_mse = float(total_sse[idx_min])
                best_feat = int(f_idx)
                best_thresh = float(0.5 * (col_sorted[idx_min] + col_sorted[idx_min + 1]))

        if best_feat is None or best_thresh is None:
            return _TreeNode(value=np.mean(y, axis=0))

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return _TreeNode(value=np.mean(y, axis=0))

        return _TreeNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build_tree(X[left_mask], y[left_mask], depth + 1),
            right=self._build_tree(X[right_mask], y[right_mask], depth + 1),
        )

    def _predict_one(self, row: np.ndarray, node: _TreeNode) -> np.ndarray:
        while node.value is None:
            assert node.feature_idx is not None and node.threshold is not None
            if row[node.feature_idx] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root is not None
        preds = np.vstack([self._predict_one(row, self.root) for row in X])
        return preds


class RandomForestRegressorModel:
    """Multi-output Random Forest Regressor with bootstrap aggregation."""

    name = "Random Forest Regressor"

    def __init__(self, n_estimators: int = 35, max_depth: int = 7, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees: list[_DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressorModel":
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        max_feat = max(1, int(math.sqrt(n_features)))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n_samples, size=n_samples)
            tree = _DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=3,
                max_features=max_feat,
                rng=rng,
            ).fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.mean([t.predict(X) for t in self.trees], axis=0)
        return preds


class GradientBoostingRegressorModel:
    """Multi-output Gradient Boosting Regressor via stagewise residual trees."""

    name = "Gradient Boosting Regressor"

    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.12,
        max_depth: int = 4,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.init_pred: np.ndarray | None = None
        self.trees: list[_DecisionTreeRegressor] = []
        self.train_loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressorModel":
        rng = np.random.default_rng(self.random_state)
        self.init_pred = np.mean(y, axis=0)
        pred = np.tile(self.init_pred, (X.shape[0], 1))
        self.trees = []
        self.train_loss_history = []
        for _ in range(self.n_estimators):
            residuals = y - pred
            tree = _DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=4,
                rng=rng,
            ).fit(X, residuals)
            self.trees.append(tree)
            pred = pred + self.learning_rate * tree.predict(X)
            self.train_loss_history.append(float(np.mean((y - pred) ** 2)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.init_pred is not None
        pred = np.tile(self.init_pred, (X.shape[0], 1))
        for tree in self.trees:
            pred = pred + self.learning_rate * tree.predict(X)
        return pred


class MLPNeuralNetworkModel:
    """2-hidden-layer ReLU MLP Regressor trained with Adam & target normalization."""

    name = "MLP Neural Network"

    def __init__(
        self,
        hidden_sizes: tuple[int, int] = (48, 32),
        epochs: int = 250,
        learning_rate: float = 0.01,
        l2_reg: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.params: dict[str, np.ndarray] = {}
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.train_loss_history: list[float] = []
        self.val_loss_history: list[float] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "MLPNeuralNetworkModel":
        rng = np.random.default_rng(self.random_state)
        self.y_mean = np.mean(y, axis=0)
        self.y_std = np.where(np.std(y, axis=0) > 1e-8, np.std(y, axis=0), 1.0)
        y_norm = (y - self.y_mean) / self.y_std
        y_val_norm = ((y_val - self.y_mean) / self.y_std) if y_val is not None else None

        in_dim = X.shape[1]
        h1, h2 = self.hidden_sizes
        out_dim = y.shape[1]

        self.params = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, h1)),
            "b1": np.zeros(h1),
            "W2": rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2)),
            "b2": np.zeros(h2),
            "W3": rng.normal(0.0, math.sqrt(2.0 / h2), size=(h2, out_dim)),
            "b3": np.zeros(out_dim),
        }

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        n = float(X.shape[0])
        self.train_loss_history = []
        self.val_loss_history = []

        for step in range(1, self.epochs + 1):
            # Forward pass
            z1 = X @ self.params["W1"] + self.params["b1"]
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ self.params["W2"] + self.params["b2"]
            a2 = np.maximum(0.0, z2)
            out = a2 @ self.params["W3"] + self.params["b3"]

            diff = out - y_norm
            loss = float(np.mean(diff ** 2))
            self.train_loss_history.append(loss)

            if X_val is not None and y_val_norm is not None:
                val_out = self._forward_norm(X_val)
                self.val_loss_history.append(float(np.mean((val_out - y_val_norm) ** 2)))

            # Backpropagation
            dout = (2.0 / (n * out_dim)) * diff
            grads = {
                "W3": a2.T @ dout + self.l2_reg * self.params["W3"],
                "b3": np.sum(dout, axis=0),
            }
            da2 = dout @ self.params["W3"].T
            dz2 = da2 * (z2 > 0.0)
            grads["W2"] = a1.T @ dz2 + self.l2_reg * self.params["W2"]
            grads["b2"] = np.sum(dz2, axis=0)
            da1 = dz2 @ self.params["W2"].T
            dz1 = da1 * (z1 > 0.0)
            grads["W1"] = X.T @ dz1 + self.l2_reg * self.params["W1"]
            grads["b1"] = np.sum(dz1, axis=0)

            for k in self.params:
                m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                m_hat = m[k] / (1.0 - beta1 ** step)
                v_hat = v[k] / (1.0 - beta2 ** step)
                self.params[k] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        return self

    def _forward_norm(self, X: np.ndarray) -> np.ndarray:
        a1 = np.maximum(0.0, X @ self.params["W1"] + self.params["b1"])
        a2 = np.maximum(0.0, a1 @ self.params["W2"] + self.params["b2"])
        return a2 @ self.params["W3"] + self.params["b3"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None
        return self._forward_norm(X) * self.y_std + self.y_mean


@dataclass
class DatasetSplits:
    """Preprocessed, leakage-free train/val/test arrays and feature scaler stats."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]


def preprocess_dataset(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> DatasetSplits:
    """Validate dataset, check missing/non-finite entries, split, and fit scaler on train only."""
    if df.empty or len(df) < 15:
        raise ValueError(f"Dataset must contain at least 15 rows, got {len(df)}.")
    for col in FEATURE_COLUMNS + TARGET_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col!r}.")

    clean_df = df[FEATURE_COLUMNS + TARGET_COLUMNS]
    if clean_df.isna().any().any():
        raise ValueError("Dataset contains NaN or missing values.")

    X_all = clean_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_all = clean_df[TARGET_COLUMNS].to_numpy(dtype=float)
    if not (np.all(np.isfinite(X_all)) and np.all(np.isfinite(y_all))):
        raise ValueError("Dataset contains infinite values.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(clean_df))
    n_train = max(1, int(len(clean_df) * train_ratio))
    n_val = max(1, int(len(clean_df) * val_ratio))
    if n_train + n_val >= len(clean_df):
        n_val = max(1, (len(clean_df) - n_train) // 2)

    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    # Fit standardizer strictly on training data to prevent data leakage
    mean = np.mean(X_all[idx_train], axis=0)
    std = np.where(np.std(X_all[idx_train], axis=0) > 1e-8, np.std(X_all[idx_train], axis=0), 1.0)

    return DatasetSplits(
        X_train=(X_all[idx_train] - mean) / std,
        y_train=y_all[idx_train],
        X_val=(X_all[idx_val] - mean) / std,
        y_val=y_all[idx_val],
        X_test=(X_all[idx_test] - mean) / std,
        y_test=y_all[idx_test],
        feature_mean=mean,
        feature_std=std,
        feature_names=tuple(FEATURE_COLUMNS),
        target_names=tuple(TARGET_COLUMNS),
    )


def evaluate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_time_s: float,
    pred_time_ms: float,
    model_name: str,
) -> dict[str, float | str]:
    """Compute MAE, MSE, RMSE, R^2, and timing metrics across multi-output targets."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(math.sqrt(mse))
    # Macro-averaged R^2 across target dimensions
    ss_res = np.sum(err ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    r2_per_target = 1.0 - np.where(ss_tot > 1e-12, ss_res / ss_tot, 0.0)
    r2 = float(np.mean(r2_per_target))

    return {
        "model": model_name,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2_score": r2,
        "angle_mae_deg": float(np.mean(np.abs(err[:, 0]))),
        "power_mae_dbm": float(np.mean(np.abs(err[:, 1]))),
        "se_mae_bps_hz": float(np.mean(np.abs(err[:, 2]))),
        "train_time_s": train_time_s,
        "predict_time_ms": pred_time_ms,
    }


@dataclass
class TrainedAIModelBundle:
    """Trained models, scaler metadata, evaluation metrics, and version info."""

    version: str
    best_model_name: str
    models: dict[str, Any]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    metrics_df: pd.DataFrame
    mlp_train_loss: list[float]
    mlp_val_loss: list[float]
    dataset_size: int

    def predict_raw_features(self, features: np.ndarray, model_name: str | None = None) -> np.ndarray:
        """Validate, standardize, and predict targets for input feature rows."""
        arr = np.asarray(features, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {arr.shape[1]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input features must be finite (no NaN or Inf).")
        x_scaled = (arr - self.feature_mean) / self.feature_std
        chosen = model_name or self.best_model_name
        if chosen not in self.models:
            raise ValueError(f"Unknown model {chosen!r}.")
        return self.models[chosen].predict(x_scaled)


def train_and_evaluate_models(
    df: pd.DataFrame,
    seed: int = 42,
    save_path: Path | str | None = DEFAULT_MODEL_BUNDLE_PATH,
) -> TrainedAIModelBundle:
    """Train Random Forest, Gradient Boosting, and MLP models and benchmark on test split."""
    splits = preprocess_dataset(df, seed=seed)

    rf = RandomForestRegressorModel(n_estimators=35, max_depth=7, random_state=seed)
    gb = GradientBoostingRegressorModel(n_estimators=45, learning_rate=0.12, max_depth=4, random_state=seed)
    mlp = MLPNeuralNetworkModel(hidden_sizes=(48, 32), epochs=220, learning_rate=0.01, random_state=seed)

    model_list = [rf, gb, mlp]
    metrics_rows: list[dict[str, float | str]] = []
    trained_dict: dict[str, Any] = {}

    for model in model_list:
        t0 = time.perf_counter()
        if isinstance(model, MLPNeuralNetworkModel):
            model.fit(splits.X_train, splits.y_train, splits.X_val, splits.y_val)
        else:
            model.fit(splits.X_train, splits.y_train)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_test_pred = model.predict(splits.X_test)
        pred_ms = (time.perf_counter() - t1) * 1000.0

        metrics_rows.append(
            evaluate_regression_metrics(splits.y_test, y_test_pred, train_s, pred_ms, model.name)
        )
        trained_dict[model.name] = model

    metrics_df = pd.DataFrame(metrics_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    best_name = str(metrics_df.iloc[0]["model"])

    bundle = TrainedAIModelBundle(
        version="1.0.0",
        best_model_name=best_name,
        models=trained_dict,
        feature_mean=splits.feature_mean,
        feature_std=splits.feature_std,
        feature_names=splits.feature_names,
        target_names=splits.target_names,
        metrics_df=metrics_df,
        mlp_train_loss=mlp.train_loss_history,
        mlp_val_loss=mlp.val_loss_history,
        dataset_size=len(df),
    )

    if save_path is not None:
        save_model_bundle(bundle, save_path)
    return bundle


def save_model_bundle(bundle: TrainedAIModelBundle, path: Path | str = DEFAULT_MODEL_BUNDLE_PATH) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        pickle.dump(bundle, handle)
    return out


def load_model_bundle(path: Path | str = DEFAULT_MODEL_BUNDLE_PATH) -> TrainedAIModelBundle:
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Saved AI model bundle not found: {in_path}")
    with in_path.open("rb") as handle:
        return pickle.load(handle)
