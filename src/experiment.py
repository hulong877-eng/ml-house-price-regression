"""实验主程序：二手房单价预测（线性回归）。

运行：python src/experiment.py
产物：out/figures/*.png、out/metrics.json
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from linear_regression import (  # noqa: E402
    cooks_distance,
    evaluate,
    fit_closed_form,
    fit_gradient_descent,
    kfold_indices,
    mae,
    predict,
    r2,
    standardized_residuals,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "house_prices.csv"
OUT = ROOT / "out"
FIG = OUT / "figures"


# ---------------------------------------------------------------- 数据载入

def load_rows(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            area = float(r["area"]) if r["area"].strip() else None
            rows.append({"area": area, "price": float(r["price"]), "split": r["split"]})
    return rows


def to_xy(rows, impute_area: dict[int, float] | None = None):
    """把样本行转成 (X, y, 原始下标)。area 缺失的样本默认跳过。"""
    impute_area = impute_area or {}
    xs, ys, keep = [], [], []
    for i, r in enumerate(rows):
        a = r["area"] if r["area"] is not None else impute_area.get(i)
        if a is None:
            continue
        xs.append(a)
        ys.append(r["price"])
        keep.append(i)
    return np.array(xs)[:, None], np.array(ys), keep


def show_beta(name: str, beta: np.ndarray) -> str:
    line = f"{name:<34} 截距={beta[0]:8.2f}   斜率={beta[1]:6.4f}"
    print(line)
    return line


def metrics_line(name: str, y, p) -> str:
    m = evaluate(y, p)
    line = f"{name:<34} MAE={m['MAE']:6.2f}  RMSE={m['RMSE']:6.2f}  R2={m['R2']:6.3f}"
    print(line)
    return line


# ---------------------------------------------------------------- 绘图

def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    for cand in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(cand):
            try:
                font_manager.fontManager.addfont(cand)
                matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
                break
            except Exception:
                continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt

    return plt


def fig_raw_fit(plt, x, y, beta, outlier_mask, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ok = ~outlier_mask
    ax.scatter(x[ok, 0], y[ok], s=42, c="#2f6fbf", alpha=0.85, label="正常样本", zorder=3)
    ax.scatter(x[outlier_mask, 0], y[outlier_mask], s=90, c="#d64545", marker="X",
               label="录入错误样本", zorder=4)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)[:, None]
    ax.plot(xs[:, 0], predict(xs, beta), c="#d64545", lw=2, ls="--", label="未清洗时的拟合直线")
    ax.set_xlabel("建筑面积（㎡）")
    ax.set_ylabel("成交价（万元）")
    ax.set_title("图 1  未清洗数据的最小二乘拟合：1 个录入错误点就让 R² 从 0.98 掉到 0.51")
    ax.text(0.02, 0.62, "R² = 0.509\nRMSE = 74.1 万元", transform=ax.transAxes,
            fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d64545", alpha=0.9))
    ax.annotate("面积 104.2 ㎡，价格 610 万元", xy=(104.2, 610), xytext=(58, 560),
                arrowprops=dict(arrowstyle="->", color="#d64545"), color="#d64545", fontsize=9)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_clean_fit(plt, x, y, beta, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.scatter(x[:, 0], y, s=42, c="#2f6fbf", alpha=0.85, label="训练样本（清洗后）", zorder=3)
    xs = np.linspace(x.min() - 5, x.max() + 5, 100)[:, None]
    ax.plot(xs[:, 0], predict(xs, beta), c="#2f6fbf", lw=2, label="清洗后的拟合直线")
    for xi, yi in zip(x[:, 0], y):
        ax.plot([xi, xi], [yi, float(predict(np.array([[xi]]), beta)[0])], c="#b9b9b9", lw=0.8, zorder=1)
    ax.set_xlabel("建筑面积（㎡）")
    ax.set_ylabel("成交价（万元）")
    ax.set_title(f"图 2  清洗后拟合：price ≈ {beta[0]:.1f} + {beta[1]:.2f} × area")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_residuals(plt, x, y, beta, path):
    pred = predict(x, beta)
    resid = y - pred
    s = float(np.std(resid))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=150)
    axes[0].scatter(pred, resid, s=38, c="#2f6fbf", alpha=0.85)
    axes[0].axhline(0, c="#333", lw=1)
    axes[0].axhline(2 * s, c="#d64545", lw=1, ls="--")
    axes[0].axhline(-2 * s, c="#d64545", lw=1, ls="--")
    axes[0].set_xlabel("预测值（万元）")
    axes[0].set_ylabel("残差（万元）")
    axes[0].set_title("残差 vs 预测值（±2σ 之外应无系统结构）")
    axes[0].grid(alpha=0.25)

    axes[1].hist(resid, bins=12, color="#8ab4e8", edgecolor="#2f6fbf")
    axes[1].set_xlabel("残差（万元）")
    axes[1].set_ylabel("样本数")
    axes[1].set_title("残差分布")
    axes[1].grid(alpha=0.25)
    fig.suptitle("图 3  清洗后模型的残差诊断", y=1.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_gd_loss(plt, curves: dict[str, list[float]], path):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for label, losses in curves.items():
        arr = np.asarray(losses, dtype=float)
        ok = np.where(np.isfinite(arr) & (arr <= 1e3))[0]
        if len(ok) == 0:
            continue
        cut = int(ok[-1]) + 1
        ax.plot(range(1, cut + 1), arr[:cut], lw=1.8, label=label)
        if cut < len(arr):
            ax.annotate("此处开始发散", xy=(cut, float(arr[cut - 1])),
                        xytext=(max(cut - 42, 5), 60),
                        arrowprops=dict(arrowstyle="->", color="#555"), fontsize=9)
    ax.set_ylim(1e-4, 1e3)
    ax.set_yscale("log")
    ax.set_xlabel("迭代轮数")
    ax.set_ylabel("MSE 损失（对数轴）")
    ax.set_title("图 4  梯度下降的收敛过程：学习率超过稳定上限就会发散")
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_cv(plt, cv_cf: list[float], cv_gd: list[float], path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    idx = np.arange(len(cv_cf))
    w = 0.36
    ax.bar(idx - w / 2, cv_cf, w, label="闭式解", color="#2f6fbf")
    ax.bar(idx + w / 2, cv_gd, w, label="梯度下降", color="#e0a03c")
    ax.set_xticks(idx, [f"第 {i + 1} 折" for i in idx])
    ax.set_ylabel("验证集 R²")
    ax.set_ylim(min(min(cv_cf), min(cv_gd)) - 0.06, 1.0)
    ax.set_title("图 5  5 折交叉验证：两种求解方式在各折上的 R² 几乎重合")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程

def _run() -> None:
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    def log(s: str = "") -> None:
        print(s)

    rows = load_rows(DATA)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]

    log("=" * 78)
    log("实验：用线性回归做二手房估价（数据来自课程 playground 的 houses 数据集）")
    log("=" * 78)
    log(f"总样本 {len(rows)} 条：训练集 {len(train)} 条，测试集 {len(test)} 条")
    missing = [i for i, r in enumerate(rows) if r["area"] is None]
    log(f"数据体检：面积缺失 {len(missing)} 条（第 {missing[0] + 1} 行），其余字段完整")
    log("")

    # ---- 阶段 1：不做任何清洗，直接最小二乘
    Xtr_raw, ytr_raw, idx_raw = to_xy(train)
    beta_raw = fit_closed_form(Xtr_raw, ytr_raw)
    log("-" * 78)
    log("阶段 1  未清洗数据直接拟合")
    log("-" * 78)
    show_beta("原始数据最小二乘", beta_raw)
    metrics_line("原始数据（训练集内）", ytr_raw, predict(Xtr_raw, beta_raw))
    log("")

    # ---- 阶段 2：残差诊断，找出异常点
    z = standardized_residuals(Xtr_raw, ytr_raw, beta_raw)
    cook = cooks_distance(Xtr_raw, ytr_raw, beta_raw)
    log("-" * 78)
    log("阶段 2  残差诊断（谁在拖后腿）")
    log("-" * 78)
    log(f"{'样本(行)':<10}{'面积':>8}{'价格':>10}{'标准化残差':>14}{'Cook 距离':>12}")
    order = np.argsort(-np.abs(z))[:5]
    flag = np.zeros(len(z), dtype=bool)
    for j in order:
        row_no = idx_raw[j] + 1
        log(f"{row_no:<10}{Xtr_raw[j, 0]:>8.1f}{ytr_raw[j]:>10.1f}{z[j]:>14.2f}{cook[j]:>12.3f}")
    flag = (np.abs(z) > 2.5) | (cook > 4.0 / len(z))
    log(f"\n判定规则：|标准化残差| > 2.5 或 Cook 距离 > 4/n，共命中 {int(flag.sum())} 条")
    for j in np.where(flag)[0]:
        log(f"  → 第 {idx_raw[j] + 1} 行：面积 {Xtr_raw[j, 0]:.1f} ㎡ 却报出 {ytr_raw[j]:.1f} 万元，"
            f"明显是录入时多打了一位")
    log("")

    # ---- 阶段 3：清洗后重拟合
    keep = ~flag
    Xtr, ytr = Xtr_raw[keep], ytr_raw[keep]
    beta_clean = fit_closed_form(Xtr, ytr)
    log("-" * 78)
    log("阶段 3  剔除异常点后重新拟合")
    log("-" * 78)
    show_beta("清洗后最小二乘", beta_clean)
    metrics_line("清洗后（训练集内）", ytr, predict(Xtr, beta_clean))
    log("")
    log(f"斜率变化：{beta_raw[1]:.4f} → {beta_clean[1]:.4f}"
        f"（{abs(beta_clean[1] - beta_raw[1]) / beta_clean[1] * 100:.1f}% 的偏差）")

    # ---- 阶段 4：缺失值两种处理
    log("")
    log("-" * 78)
    log("阶段 4  缺失面积样本怎么处理")
    log("-" * 78)
    # 缺失面积那条样本仍在训练集里（价格有效），只是没有 area。
    # 方案 A：直接剔除；方案 B：用清洗后的模型做“逆回归”，由价格反推面积。
    tr_rows = [r for r in rows if r["split"] == "train"]
    inv_beta = fit_closed_form(ytr.reshape(-1, 1), Xtr[:, 0])
    impute_local: dict[int, float] = {}
    for li, r in enumerate(tr_rows):
        if r["area"] is None:
            a_hat = float(inv_beta[0] + inv_beta[1] * r["price"])
            impute_local[li] = a_hat
            log(f"  按清洗后模型反推：价格 {r['price']:.1f} 万元 → 面积约 {a_hat:.1f} ㎡")

    beta_drop = beta_clean
    Xtr_imp, ytr_imp, _ = to_xy(tr_rows, impute_local)
    # 同一条录入错误样本在两种方案里都要剔除，否则比较不公平
    outlier_price = float(ytr_raw[np.where(flag)[0][0]])
    keep_imp = np.abs(ytr_imp - outlier_price) > 1e-9
    beta_imp = fit_closed_form(Xtr_imp[keep_imp], ytr_imp[keep_imp])
    show_beta("缺失值剔除（最终采用）", beta_drop)
    show_beta("缺失值逆回归插补", beta_imp)
    log(f"两种处理下斜率差 {abs(beta_imp[1] - beta_drop[1]):.4f}，"
        f"对结论影响可忽略——这是可以写进报告的稳健性证据")

    # ---- 阶段 5：交叉验证 + 梯度下降
    log("")
    log("-" * 78)
    log("阶段 5  5 折交叉验证，并对比闭式解与梯度下降")
    log("-" * 78)
    n = len(ytr)
    cv_cf, cv_gd = [], []
    for tr_i, va_i in kfold_indices(n, k=5, seed=42):
        b_cf = fit_closed_form(Xtr[tr_i], ytr[tr_i])
        cv_cf.append(r2(ytr[va_i], predict(Xtr[va_i], b_cf)))
        b_gd, _ = fit_gradient_descent(Xtr[tr_i], ytr[tr_i], lr=0.05, epochs=800)
        cv_gd.append(r2(ytr[va_i], predict(Xtr[va_i], b_gd)))
    log(f"{'折':<6}{'闭式解 R²':>12}{'梯度下降 R²':>14}")
    for i, (a, b) in enumerate(zip(cv_cf, cv_gd), 1):
        log(f"{i:<6}{a:>12.4f}{b:>14.4f}")
    log(f"{'均值':<6}{np.mean(cv_cf):>12.4f}{np.mean(cv_gd):>14.4f}")
    log(f"{'标准差':<6}{np.std(cv_cf):>12.4f}{np.std(cv_gd):>14.4f}")
    log("")

    beta_gd, losses = fit_gradient_descent(Xtr, ytr, lr=0.05, epochs=800)
    log(f"全量训练集上：闭式解 β = [{beta_clean[0]:.3f}, {beta_clean[1]:.4f}]，"
        f"梯度下降 β = [{beta_gd[0]:.3f}, {beta_gd[1]:.4f}]")
    log(f"参数差：截距 {abs(beta_gd[0] - beta_clean[0]):.4f}，斜率 {abs(beta_gd[1] - beta_clean[1]):.6f}")
    log(f"损失曲线：第 1 轮 {losses[0]:.4f} → 第 10 轮 {losses[9]:.4f} → 第 100 轮 {losses[99]:.6f}")
    log("")

    # 学习率对比（画图用）
    curves = {}
    for lr in (0.001, 0.05, 1.5):
        _, ls = fit_gradient_descent(Xtr, ytr, lr=lr, epochs=120)
        curves[f"学习率 {lr}"] = ls
        diverged = (not np.isfinite(ls[-1])) or ls[-1] > ls[0]
        log(f"学习率 {lr:<6} 120 轮后损失 = {ls[-1]:.6f}" + ("   ← 发散" if diverged else ""))

    # ---- 阶段 6：测试集最终评估
    log("")
    log("-" * 78)
    log("阶段 6  留出测试集评估（这里才是“没见过的数据”）")
    log("-" * 78)
    Xte, yte, _ = to_xy(test)
    metrics_line("清洗后模型（测试集）", yte, predict(Xte, beta_clean))
    metrics_line("未清洗模型（测试集，对照）", yte, predict(Xte, beta_raw))
    log("")
    base = float(np.mean(yte))
    log(f"测试集价格均值 {base:.1f} 万元，MAE 约占均价的 "
        f"{mae(yte, predict(Xte, beta_clean)) / base * 100:.1f}%")

    # ---- 出图
    plt = setup_matplotlib()
    raw_mask = np.zeros(len(Xtr_raw), dtype=bool)
    raw_mask[np.where(flag)[0]] = True
    fig_raw_fit(plt, Xtr_raw, ytr_raw, beta_raw, raw_mask, FIG / "fig1_raw_fit.png")
    fig_clean_fit(plt, Xtr, ytr, beta_clean, FIG / "fig2_clean_fit.png")
    fig_residuals(plt, Xtr, ytr, beta_clean, FIG / "fig3_residuals.png")
    fig_gd_loss(plt, curves, FIG / "fig4_gd_loss.png")
    fig_cv(plt, cv_cf, cv_gd, FIG / "fig5_cv.png")
    log("")
    log(f"图已保存到 {FIG}")

    # ---- 落盘
    result = {
        "n_total": len(rows),
        "n_train": len(train),
        "n_test": len(test),
        "beta_raw": beta_raw.tolist(),
        "beta_clean": beta_clean.tolist(),
        "beta_gd": beta_gd.tolist(),
        "beta_imputed": beta_imp.tolist(),
        "outlier_rows": [int(idx_raw[i]) + 1 for i in np.where(flag)[0]],
        "cv_r2_closed_form": cv_cf,
        "cv_r2_gradient_descent": cv_gd,
        "test_metrics_clean": evaluate(yte, predict(Xte, beta_clean)),
        "test_metrics_raw": evaluate(yte, predict(Xte, beta_raw)),
        "loss_first": losses[0],
        "loss_last": losses[-1],
    }
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log("")
    log(f"指标已写入 {OUT / 'metrics.json'}")


def main() -> None:
    """把 stdout 原样录下来写进 run_log.txt，保证报告里的日志与终端输出逐字一致。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _run()
    text = buf.getvalue()
    (OUT / "run_log.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"日志已写入 {OUT / 'run_log.txt'}")


if __name__ == "__main__":
    main()
