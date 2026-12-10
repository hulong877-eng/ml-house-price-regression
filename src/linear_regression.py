"""线性回归核心算法：纯 numpy 从零实现（不使用 scikit-learn）。

包含：
- 闭式解（正规方程 / 最小二乘）
- 批量梯度下降（含损失曲线）
- 特征标准化
- 回归指标（MAE / RMSE / R²）
- K 折交叉验证切分
- Cook 距离（异常点诊断）
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 数据准备

def add_intercept(X: np.ndarray) -> np.ndarray:
    """在特征矩阵最左侧补一列 1，使截距项并入权重向量。"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.hstack([np.ones((X.shape[0], 1)), X])


class Standardizer:
    """按列做 z-score 标准化；梯度下降需要，闭式解不需要但可用于对比。"""

    def fit(self, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------- 两种求解

def fit_closed_form(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """闭式解 β = (XᵀX)⁻¹Xᵀy。

    用 lstsq 而不是显式求逆：数值上更稳（不做矩阵求逆），
    但数学上等价于正规方程的最小二乘解。
    """
    Xb = add_intercept(X)
    y = np.asarray(y, dtype=float)
    beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return beta


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    epochs: int = 500,
) -> tuple[np.ndarray, list[float]]:
    """批量梯度下降。返回 (标准化空间的 β, 每轮 MSE 损失)。

    注意：这里在“标准化后”的空间里优化，否则学习率对量纲极其敏感。
    返回的 β 已经是原始量纲下的参数（含截距），可直接喂给 predict()。
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y, dtype=float)

    xs = Standardizer().fit(X)
    ys_mean, ys_std = y.mean(), y.std() if y.std() != 0 else 1.0

    Xs = add_intercept(xs.transform(X))
    ys = (y - ys_mean) / ys_std

    n, p = Xs.shape
    beta = np.zeros(p)
    losses: list[float] = []
    for _ in range(epochs):
        err = Xs @ beta - ys
        grad = (2.0 / n) * (Xs.T @ err)
        beta -= lr * grad
        losses.append(float(np.mean(err ** 2)))

    # 标准化空间的 β 还原到原始量纲
    w = beta[1:] * ys_std / xs.std_
    b = ys_mean + ys_std * beta[0] - float(np.sum(w * xs.mean_))
    return np.concatenate([[b], w]), losses


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """用 β（含截距，位于第 0 位）预测。"""
    return add_intercept(X) @ np.asarray(beta, dtype=float)


# ---------------------------------------------------------------- 评估指标

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "R2": r2(y_true, y_pred)}


# ---------------------------------------------------------------- 交叉验证

def kfold_indices(n: int, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """返回 k 组 (训练下标, 验证下标)。先打乱再切，保证可复现。"""
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((np.sort(train), np.sort(val)))
    return out


# ---------------------------------------------------------------- 异常点诊断

def leverage(X: np.ndarray) -> np.ndarray:
    """帽子矩阵对角元 h_ii：样本在 x 方向有多「孤立」（杠杆值）。

    h_ii 越大，这条样本的位置越特殊，它把拟合线拉向自己的能力越强。
    Σh_ii = 参数个数 p，所以平均杠杆是 p/n。
    """
    Xb = add_intercept(X)
    xtx_inv = np.linalg.pinv(Xb.T @ Xb)
    return np.einsum("ij,jk,ik->i", Xb, xtx_inv, Xb)


def cooks_distance(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Cook 距离：单个样本对回归系数的影响强度。

    D_i = e_i² / (p·s²) · h_ii / (1 - h_ii)²
    其中 h_ii 是帽子矩阵对角元（杠杆值），p 是参数个数。
    """
    Xb = add_intercept(X)
    y = np.asarray(y, dtype=float)
    pred = Xb @ beta
    resid = y - pred
    n, p = Xb.shape
    s2 = float(resid @ resid) / (n - p)

    xtx_inv = np.linalg.pinv(Xb.T @ Xb)
    h = np.einsum("ij,jk,ik->i", Xb, xtx_inv, Xb)
    h = np.clip(h, 0.0, 1.0 - 1e-12)
    return (resid ** 2 / (p * s2)) * (h / (1.0 - h) ** 2)


def standardized_residuals(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """标准化残差（学生化外残差的简化版），用于 |z| > 2.5 的经验判定。"""
    Xb = add_intercept(X)
    y = np.asarray(y, dtype=float)
    resid = y - Xb @ beta
    n, p = Xb.shape
    s = float(np.sqrt(resid @ resid / max(n - p, 1)))
    xtx_inv = np.linalg.pinv(Xb.T @ Xb)
    h = np.einsum("ij,jk,ik->i", Xb, xtx_inv, Xb)
    denom = s * np.sqrt(np.clip(1.0 - h, 1e-12, None))
    return resid / denom
