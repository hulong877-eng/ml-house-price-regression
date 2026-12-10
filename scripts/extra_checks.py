"""补充诊断：杠杆值、反事实对照、梯度下降的稳定上限。

主实验 scripts/experiment.py 给出的是主链路结论；这里把报告里引用的
三个“深入一点”的数字集中算出来，方便复现：

    python scripts/extra_checks.py

1. 每个样本的杠杆值 h_ii 与 Cook 距离（谁真正在影响拟合）；
2. 反事实：同样的录入错误放到面积最大的样本上，斜率会偏多少；
3. 标准化后 (1/n)XᵀX 的 λ_max，以及批量梯度下降的稳定上限 1/λ_max。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from linear_regression import (  # noqa: E402
    Standardizer,
    add_intercept,
    cooks_distance,
    fit_closed_form,
    leverage,
    predict,
    standardized_residuals,
)
from experiment import load_rows, to_xy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    rows = load_rows(ROOT / "data" / "house_prices.csv")
    train = [r for r in rows if r["split"] == "train"]

    X, y, idx = to_xy(train)
    beta_raw = fit_closed_form(X, y)
    h = leverage(X)
    z = standardized_residuals(X, y, beta_raw)
    cook = cooks_distance(X, y, beta_raw)
    n = len(y)

    print("=" * 70)
    print("1) 杠杆值 / 残差 / Cook 距离（未清洗拟合，n=%d）" % n)
    print("=" * 70)
    print(f"{'行':<5}{'面积':>8}{'价格':>9}{'杠杆 h':>10}{'标准化残差':>12}{'Cook D':>10}")
    order = np.argsort(-cook)[:3]
    for j in order:
        print(f"{idx[j] + 1:<5}{X[j, 0]:>8.1f}{y[j]:>9.1f}{h[j]:>10.4f}{z[j]:>12.2f}{cook[j]:>10.3f}")
    print(f"\n平均杠杆 p/n = 2/{n} = {2.0 / n:.4f}")
    j0 = int(np.argmax(cook))
    print(f"异常样本杠杆 h = {h[j0]:.4f}，低于平均值 → 影响来自残差，不是位置孤立")

    # 清洗后拟合
    keep = np.ones(n, dtype=bool)
    keep[j0] = False
    beta_clean = fit_closed_form(X[keep], y[keep])

    print()
    print("=" * 70)
    print("2) 反事实：同样的 610 万元错记到面积最大的样本上")
    print("=" * 70)
    i_max = int(np.argmax(X[keep][:, 0]))
    # 找到 keep 后数据中面积最大的原始下标
    kept_idx = np.where(keep)[0]
    i_max = int(kept_idx[i_max])
    y_cf = y.copy()
    y_cf[j0] = float(predict(X[j0:j0 + 1], beta_clean)[0])  # 原错误样本恢复为“正常价”
    y_cf[i_max] = float(y[j0])                              # 把 610 挪到面积最大的样本
    beta_cf = fit_closed_form(X, y_cf)
    d_true = abs(beta_clean[1] - beta_raw[1])
    d_cf = abs(beta_cf[1] - beta_clean[1])
    print(f"清洗后斜率            = {beta_clean[1]:.4f}")
    print(f"真实情形（错误在 {X[j0, 0]:.1f} ㎡）斜率 = {beta_raw[1]:.4f}  偏离 {d_true:.4f}")
    print(f"反事实（错误在 {X[i_max, 0]:.1f} ㎡）斜率 = {beta_cf[1]:.4f}  偏离 {d_cf:.4f}")
    print(f"杠杆放大倍数          = {d_cf / d_true:.1f} 倍")

    print()
    print("=" * 70)
    print("3) 梯度下降的稳定上限")
    print("=" * 70)
    Xs = add_intercept(Standardizer().fit(X[keep]).transform(X[keep]))
    lam_max = float(np.linalg.eigvalsh(Xs.T @ Xs / len(Xs))[-1])
    print(f"标准化后 (1/n)XᵀX 的 λ_max = {lam_max:.6f}")
    print(f"本实验损失为 (1/n)Σ误差²，稳定条件 η < 1/λ_max = {1.0 / lam_max:.4f}")
    print("（若损失定义带 1/2，则上限是 2/λ_max；两种写法差一个常数因子）")


if __name__ == "__main__":
    main()
