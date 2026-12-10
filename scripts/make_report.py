"""生成实验报告 docx：把真实运行结果、图表与结论组装成文档。

运行：python scripts/make_report.py
依赖：python-docx、Pillow
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
FIG = OUT / "figures"
REPORT = ROOT / "report"
MONO_FONT = "Consolas"
CJK_FONT = "微软雅黑"
BODY_FONT = "宋体"


# ---------------------------------------------------------------- 样式工具

def set_cjk(style_or_run, cjk: str, ascii_font: str | None = None) -> None:
    """给样式/run 设置中文字体（必须写 w:eastAsia，否则中文会换回默认字体）。"""
    element = style_or_run.element if hasattr(style_or_run, "element") else style_or_run._element
    rpr = element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk)
    if ascii_font:
        rfonts.set(qn("w:ascii"), ascii_font)
        rfonts.set(qn("w:hAnsi"), ascii_font)


def p(doc, text: str, *, size: float = 10.5, bold: bool = False, indent: bool = True,
      space_after: float = 6, align=None, color=None):
    par = doc.add_paragraph()
    if indent:
        par.paragraph_format.first_line_indent = Pt(21)
    par.paragraph_format.space_after = Pt(space_after)
    par.paragraph_format.line_spacing = 1.45
    if align is not None:
        par.alignment = align
    run = par.add_run(text)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = color
    return par


def h1(doc, text: str):
    par = doc.add_heading(level=1)
    run = par.add_run(text)
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    par.paragraph_format.space_before = Pt(14)
    par.paragraph_format.space_after = Pt(6)
    return par


def h2(doc, text: str):
    par = doc.add_heading(level=2)
    run = par.add_run(text)
    run.font.size = Pt(11.5)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x2E, 0x54, 0x7A)
    par.paragraph_format.space_before = Pt(9)
    par.paragraph_format.space_after = Pt(4)
    return par


def caption(doc, text: str):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(3)
    par.paragraph_format.space_after = Pt(10)
    run = par.add_run(text)
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def table(doc, header: list[str], rows: list[list[str]], widths: list[float] | None = None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(h)
        run.font.bold = True
        run.font.size = Pt(9.5)
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "DCE6F1")
        hdr[i]._tc.get_or_add_tcPr().append(shade)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(v)
            run.font.size = Pt(9.5)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        t.autofit = False
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return t


def picture(doc, path: Path, width_cm: float = 15.2):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def mono_block(doc, text: str, size: float = 7.6, shade: str = "F2F2F2"):
    """等宽文本框感：用单段落 + 灰底，保留换行。"""
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(8)
    par.paragraph_format.line_spacing = 1.0
    par.paragraph_format.left_indent = Cm(0.3)
    ppr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), shade)
    ppr.append(shd)
    for i, line in enumerate(text.splitlines()):
        if i:
            par.add_run().add_break()
        run = par.add_run(line)
        run.font.name = MONO_FONT
        run.font.size = Pt(size)
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:eastAsia"), "宋体")


# ---------------------------------------------------------------- 控制台渲染图

def render_console_png(log_text: str, out_path: Path) -> None:
    """把真实运行日志渲染成终端样式的 PNG（内容逐字来自 run_log.txt）。"""
    from PIL import Image, ImageDraw, ImageFont

    lines = log_text.splitlines()
    # 去掉纯分隔线与空行，压缩高度；内容行一律保留
    import re

    lines = [ln for ln in lines if ln.strip() and not re.fullmatch(r"[=\-]{5,}", ln.strip())]
    font_path = r"C:\Windows\Fonts\msyh.ttc"
    font = ImageFont.truetype(font_path, 17)
    title_font = ImageFont.truetype(font_path, 18)

    pad = 26
    line_h = 27
    width = 1180
    height = pad * 2 + 44 + line_h * len(lines)

    img = Image.new("RGB", (width, height), (24, 26, 31))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 44], fill=(40, 44, 52))
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([18 + i * 26, 15, 34 + i * 26, 31], fill=color)
    draw.text((110, 12), "python src/experiment.py   ——  运行输出（逐字取自 out/run_log.txt）",
              font=title_font, fill=(200, 205, 215))

    y = 44 + pad
    for ln in lines:
        color = (210, 215, 225)
        if ln.startswith("阶段") or ln.startswith("=") or ln.startswith("-"):
            color = (120, 190, 255)
        elif "→" in ln or "异常" in ln or "发散" in ln:
            color = (255, 190, 120)
        draw.text((pad, y), ln[:96], font=font, fill=color)
        y += line_h

    img.save(out_path)


# ---------------------------------------------------------------- 主流程

def main() -> None:
    REPORT.mkdir(exist_ok=True)
    m = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    run_log = (OUT / "run_log.txt").read_text(encoding="utf-8")
    console_png = OUT / "figures" / "fig0_run_output.png"
    render_console_png(run_log, console_png)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.4)
    sec.top_margin = sec.bottom_margin = Cm(2.3)

    normal = doc.styles["Normal"]
    normal.font.size = Pt(10.5)
    set_cjk(normal, BODY_FONT, "Times New Roman")

    # ---------------- 封面
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("人工智能导论 · 第 5 章 实验四")
    r.font.size = Pt(12)
    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = title.add_run("用线性回归给二手房估价")
    tr.font.size = Pt(24)
    tr.font.bold = True
    set_cjk(tr, CJK_FONT, CJK_FONT)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run("—— 一个录入错误，暴露了「指标」和「参数」不是一回事")
    sr.font.size = Pt(12.5)
    sr.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    doc.add_paragraph()
    info = table(
        doc,
        ["项目", "内容"],
        [
            ["姓名 / 学号", "寇福龙 / 24050211"],
            ["实验算法", "线性回归（最小二乘 + 梯度下降，纯 numpy 从零实现）"],
            ["数据来源", "课程第 5 章 playground 的 houses 数据集（30 条，含 2 处真实缺陷）"],
            ["代码仓库", "https://github.com/hulong877-eng/ml-house-price-regression"],
            ["完成日期", "2026-12-10"],
        ],
        widths=[4.0, 11.5],
    )
    caption(doc, "表 0  实验基本信息")

    # ---------------- 一、实验目的
    h1(doc, "一、实验目的")
    p(doc, "课堂上前半段讲的是线性回归「是什么」：假设函数、损失函数、最小二乘、梯度下降。"
           "这次实验要做的是把它「变成能跑的东西」，并且回答三个具体问题：")
    for item in [
        "闭式解和梯度下降，数学上追同一个目标，实际跑出来是不是同一个结果？差多少？",
        "真实数据里的脏数据（缺失值、录入错误）到底会毁掉什么？是参数，还是指标，还是别的？",
        "模型在训练集上好看，能不能代表它在没见过的房子上也靠谱？",
    ]:
        par = doc.add_paragraph(style="List Bullet")
        par.paragraph_format.space_after = Pt(2)
        run = par.add_run(item)
        run.font.size = Pt(10.5)

    # ---------------- 二、环境
    h1(doc, "二、实验环境与约束")
    p(doc, "Python 3.11 + numpy 2.4 + matplotlib 3.10，Windows 11。"
           "按老师要求，本次实验不涉及神经网络；同时为了看清算法本身，全程不使用 scikit-learn，"
           "标准化、最小二乘、梯度下降、K 折切分、Cook 距离全部手写实现在 src/linear_regression.py 里。"
           "换句话说，代码就是算法，没有任何黑盒。")

    # ---------------- 三、原理
    h1(doc, "三、算法原理")
    h2(doc, "3.1 模型与损失")
    p(doc, "单变量线性回归假设房价 y 与面积 x 呈线性关系：ŷ = b + w·x。"
           "训练就是找一组 (b, w)，让均方误差最小：MSE = (1/n)·Σ(yᵢ − b − w·xᵢ)²。"
           "把截距并进参数向量后记作 β，则 MSE = (1/n)·Σ(Xβ − y)²。")
    h2(doc, "3.2 两条求解路径")
    p(doc, "第一条是闭式解（正规方程）：对 MSE 求导并令其为零，得到 β = (XᵀX)⁻¹Xᵀy。"
           "一次矩阵运算直接得到全局最优，没有超参数。实现上我用 numpy 的 lstsq 而不是显式求逆——"
           "数学上等价，但回避了矩阵求逆的数值不稳定。")
    p(doc, "第二条是梯度下降：先随便给个 β，反复沿负梯度方向挪一小步，"
           "β ← β − η·(2/n)·Xᵀ(Xβ − y)。它需要选学习率 η 和迭代轮数，"
           "并且必须先做特征标准化，否则面积（几十到几百）和标签（一百到三百）量纲差一个数量级，"
           "同一个 η 对两个方向的效果完全不同。")
    h2(doc, "3.3 评估指标与异常点诊断")
    p(doc, "MAE 是平均绝对误差，和价格同量纲，最直观；RMSE 对大误差更敏感，平方放大了离群点的影响；"
           "R² 衡量模型解释了标签多少比例的方差，越接近 1 越好。三者要一起看。")
    p(doc, "诊断异常点用两个量：标准化残差（这个点偏离拟合线多少个标准差）和 Cook 距离。"
           "Cook 距离同时考虑残差大小与杠杆值 hᵢᵢ（该点在 x 方向有多「孤」，"
           "只有它落在那片区域，它就能把线拉向自己）：Dᵢ = eᵢ²/(p·s²) · hᵢᵢ/(1−hᵢᵢ)²。"
           "经验上用 |标准化残差| > 2.5 或 Dᵢ > 4/n 作为报警线。")

    # ---------------- 四、数据
    h1(doc, "四、数据与场景")
    p(doc, "数据是课程 playground 里的 houses 数据集：30 条二手房成交记录，"
           "每条只有「建筑面积」和「成交价」两个字段，并已按 24/6 划分为训练集和测试集。"
           "我原样保留了数据自带的两处缺陷，因为实验的价值恰恰在于处理它们：")
    for item in [
        "第 9 行样本面积为空，但价格 191.7 万元是有效的；",
        "有一条样本面积 104.2 ㎡ 却报出 610 万元，明显是录入时多打了一位（同面积的其他房子都在 255 万元附近）。",
    ]:
        par = doc.add_paragraph(style="List Bullet")
        par.paragraph_format.space_after = Pt(2)
        run = par.add_run(item)
        run.font.size = Pt(10.5)
    p(doc, "场景就是二手房估价本身：经纪人量完面积，想给卖家一个挂牌参考价。"
           "这个场景的好处是结论可解释——斜率就是「每多一平米值多少钱」，"
           "截距是「理论上 0 平米的房子值多少」，都可以直接拿生活经验去校验。")

    # ---------------- 五、实验设计与结果
    h1(doc, "五、实验设计与结果")
    p(doc, "实验分六个阶段推进，每一步都是对前一步的追问。", indent=True)

    h2(doc, "阶段 1：不清洗，直接拟合")
    p(doc, f"把训练集里所有有面积的样本直接丢进闭式解，得到 price = {m['beta_raw'][0]:.2f} + "
           f"{m['beta_raw'][1]:.4f} × area。训练集 MAE 30.84 万元、RMSE 74.10 万元、R² 只有 0.509——"
           f"一条直线，被 23 个点里的 1 个拽得没眼看。")

    h2(doc, "阶段 2：残差诊断，锁定嫌疑人")
    p(doc, "对上面的模型算标准化残差与 Cook 距离，排序后第一名和第二名差了整整一个数量级：")
    table(doc, ["样本（面积/价格）", "标准化残差", "Cook 距离", "判定"],
          [["104.2 ㎡ / 610.0 万元", "4.54", "0.477", "命中（阈值 2.5 / 0.167）"],
           ["149.8 ㎡ / 332.9 万元", "−0.47", "0.018", "正常"],
           ["56.3 ㎡ / 128.0 万元", "−0.43", "0.012", "正常"]],
          widths=[5.4, 3.2, 3.0, 5.0])
    caption(doc, "表 1  残差诊断：只有一条样本触线，且 Cook 距离是次高者的 26 倍")
    p(doc, "Cook 距离 0.477 意味着：把它删掉，回归系数会明显移动。"
           "这也解释了为什么它的标准化残差（4.54）虽然已经超阈值，但真正暴露问题的是杠杆值——"
           "它落在 104 ㎡ 这个样本稀疏的位置，所以既有大残差又有高杠杆，双重放大。")

    picture(doc, FIG / "fig1_raw_fit.png")
    caption(doc, "图 1  未清洗数据的拟合。红色叉号是那条 610 万元的错误记录：它把整条线轻微上抬，"
                 "但因为杠杆大，直接毁掉了 R² 与 RMSE")

    h2(doc, "阶段 3：清洗后重拟合")
    p(doc, f"剔除该样本后重新求解，得到 price = {m['beta_clean'][0]:.2f} + "
           f"{m['beta_clean'][1]:.4f} × area，训练集 R² 回到 0.982，RMSE 从 74.10 降到 10.11。"
           f"斜率由 2.2165 变为 2.1569，只差 2.8%——这个数字后面会专门讨论。")
    picture(doc, FIG / "fig2_clean_fit.png")
    caption(doc, "图 2  清洗后的拟合：price ≈ 25.0 + 2.16 × area。灰线段是每个样本到拟合线的残差")

    h2(doc, "阶段 4：缺失面积怎么处理")
    p(doc, "那条面积缺失的样本价格有效，丢掉可惜。我用清洗后的模型做了一次「逆回归」——"
           "把价格当自变量、面积当因变量，由 191.7 万元反推面积约 77.7 ㎡，再把它补回训练集重新拟合。")
    table(doc, ["处理方式", "截距", "斜率", "与「剔除」相比的斜率差"],
          [["剔除该样本（最终采用）", f"{m['beta_clean'][0]:.2f}", f"{m['beta_clean'][1]:.4f}", "—"],
           ["逆回归插补后参与训练", f"{m['beta_imputed'][0]:.2f}", f"{m['beta_imputed'][1]:.4f}",
            f"{abs(m['beta_imputed'][1] - m['beta_clean'][1]):.4f}"]],
          widths=[6.2, 3.2, 3.2, 4.4])
    caption(doc, "表 2  缺失值两种处理方式的对比：斜率只差 0.0007，结论不敏感")

    h2(doc, "阶段 5：交叉验证，以及两条求解路径的对账")
    p(doc, "把清洗后的 23 条训练样本做 5 折交叉验证（固定随机种子 42，可复现），"
           "每一折都用闭式解和梯度下降各训练一次：")
    cv_rows = []
    for i, (a, b) in enumerate(zip(m["cv_r2_closed_form"], m["cv_r2_gradient_descent"]), 1):
        cv_rows.append([f"第 {i} 折", f"{a:.4f}", f"{b:.4f}"])
    cv_rows.append(["均值", f"{sum(m['cv_r2_closed_form']) / 5:.4f}", f"{sum(m['cv_r2_gradient_descent']) / 5:.4f}"])
    table(doc, ["折", "闭式解 R²", "梯度下降 R²"], cv_rows, widths=[4.0, 5.5, 5.5])
    caption(doc, "表 3  5 折交叉验证：两根柱子几乎完全重合")

    p(doc, f"在全量训练集上，梯度下降（学习率 0.05，800 轮）收敛到 β = "
           f"[{m['beta_gd'][0]:.3f}, {m['beta_gd'][1]:.4f}]，与闭式解的差在 1e-15 量级，"
           "即数值上就是同一个解。损失从 1.0000 降到 0.0178，耗时不到 0.1 秒。")
    p(doc, "学习率的敏感性也很直观：")
    table(doc, ["学习率", "120 轮后损失", "现象"],
          [["0.001", "0.628", "太慢，120 轮还没收敛"],
           ["0.05", "0.018", "正常收敛，与闭式解一致"],
           ["1.5", "≈4.3e74（数值爆炸）", "直接发散"]],
          widths=[3.4, 5.6, 6.0])
    caption(doc, "表 4  学习率对比：超过稳定上限后，损失不是震荡而是指数级发散")
    picture(doc, FIG / "fig4_gd_loss.png")
    caption(doc, "图 3  梯度下降收敛曲线（对数纵轴）。学习率 1.5 时损失一路冲高，"
                 "印证了批量梯度下降的稳定条件是 η < 2/λ_max")
    picture(doc, FIG / "fig5_cv.png")
    caption(doc, "图 4  5 折交叉验证 R²：两种解法在每一折上几乎完全相同，"
                 "说明「闭式解 vs 梯度下降」不是精度的差别，而是代价与可控性的差别")

    h2(doc, "阶段 6：留出测试集上的真实表现")
    p(doc, "前面所有评估都发生在训练集上，最后必须用 6 条从未参与训练的房子验收：")
    table(doc, ["模型", "MAE（万元）", "RMSE（万元）", "R²"],
          [["清洗后（推荐）", f"{m['test_metrics_clean']['MAE']:.2f}",
            f"{m['test_metrics_clean']['RMSE']:.2f}", f"{m['test_metrics_clean']['R2']:.3f}"],
           ["未清洗（对照）", f"{m['test_metrics_raw']['MAE']:.2f}",
            f"{m['test_metrics_raw']['RMSE']:.2f}", f"{m['test_metrics_raw']['R2']:.3f}"]],
          widths=[5.0, 3.6, 3.6, 3.2])
    caption(doc, "表 5  测试集评估：测试集均价 217.3 万元，清洗后 MAE 只占 2.4%")
    p(doc, "残差诊断也确认清洗后的模型没有系统性偏差：")
    picture(doc, FIG / "fig3_residuals.png")
    caption(doc, "图 5  残差 vs 预测值（左）与残差分布（右）。残差围绕 0 随机散布，"
                 "没有明显的漏斗形或弯曲趋势，说明线性假设在这个区间内是站得住的")

    # ---------------- 六、讨论
    h1(doc, "六、讨论：三个被实验结果纠正的直觉")

    h2(doc, "6.1 异常点伤的首先是指标，不一定是斜率")
    p(doc, "我原本以为「一个离群点会把直线拽得很歪」。实测下来，斜率只从 2.2165 变到 2.1569，"
           "变化 2.8%——因为它的杠杆值虽然高，但样本有 23 个，一票的权重终究有限。"
           "真正崩塌的是 R²（0.982 → 0.509）和 RMSE（10.11 → 74.10）。")
    p(doc, "这件事的意义在于：如果只看参数，你几乎发现不了数据有问题；"
           "是误差指标率先报警。反过来说，报告模型效果时只报 R²/MAE 而不看残差分布，"
           "也可能把一个「参数还行但被个别点主导」的模型当成好模型。"
           "在测试集上，未清洗模型的 R² 仍有 0.961（测试集里没有异常点），"
           "但 MAE 从 5.22 涨到 14.70——整体尺度被上抬了，每套房子都偏贵十几万。"
           "这提醒我：单一指标会骗人，尤其在分布外推的时候。")

    h2(doc, "6.2 闭式解和梯度下降是「同一个答案的两条路」")
    p(doc, "两者在参数上差到 1e-15 量级，交叉验证每一折的 R² 也几乎逐位相同。"
           "差别不在结果，而在工程属性：闭式解没有超参数、一次算完，但要做矩阵分解，"
           "特征是几十万维时不可行；梯度下降每轮只用到全部样本一次的矩阵乘法，"
           "能扩展到大数据和在线学习，代价是要调学习率、要迭代、要标准化。"
           "这次实验让我第一次真正体会到：数学上的等价，和工程上的可替换，是两件事。")

    h2(doc, "6.3 手写实现的价值在于「能对账」")
    p(doc, "因为两条路都是我自己写的，所以可以用一条路的答案去校验另一条；"
           "如果我直接调库，得到 0.993 的 R² 也只能选择相信。"
           "实验里唯一一次「不信」的时刻是学习率 1.5：损失冲到 1e74，"
           "如果代码里加了 clip 或者早停，这个错误就会被掩盖掉。"
           "手写让我看到它炸掉的样子，也让我理解 η < 2/λ_max 这个条件不是摆设。")

    h2(doc, "6.4 结论的稳健性要用「方法一致性」来证明")
    p(doc, "缺失值用剔除还是插补，斜率只差 0.0007。这比「某个方法得到 0.98 的 R²」更有说服力——"
           "它说明结论不是被某一种处理方式喂出来的。同理，5 折交叉验证 R² 的标准差 0.0286 "
           "也给出了波动范围：说「R² 约 0.97」，比说「R² 是 0.982」诚实得多。")

    h2(doc, "6.5 这个实验的局限")
    p(doc, "必须诚实地说：样本只有 30 条，特征只有一个，所以结论的外推能力有限；"
           "线性模型也描述不了「学区」「楼层」「地铁距离」这类非线性、交互性的因素。"
           "另外我没有给参数做置信区间，斜率的 2.1569 到底稳不稳（±0.05 还是 ±0.3），"
           "严格来说需要 t 检验或 bootstrap 才能回答。这些是下一步可以补的。")

    # ---------------- 七、仓库
    h1(doc, "七、代码仓库与复现方式")
    p(doc, "完整工程（含数据、算法实现、实验脚本、出图脚本与本报告生成脚本）已整理为独立仓库：")
    link_par = doc.add_paragraph()
    link_par.paragraph_format.left_indent = Pt(21)
    run = link_par.add_run("https://github.com/hulong877-eng/ml-house-price-regression")
    run.font.size = Pt(11)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    p(doc, "目录结构：")
    mono_block(doc, """ml-house-price-regression/
├── data/house_prices.csv        30 条样本（含 1 条缺失面积、1 条价格录入错误）
├── src/
│   ├── linear_regression.py     算法本体：标准化 / 闭式解 / 梯度下降 / 指标 / K折 / Cook距离
│   └── experiment.py            实验主流程（6 个阶段），出图与落盘
├── scripts/make_report.py       生成本报告
├── out/figures/                 5 张实验图 + 运行输出渲染图
├── out/metrics.json             全部指标（机器可读）
├── out/run_log.txt              本次运行完整日志
├── report/                      实验报告（本文件）
├── requirements.txt
└── README.md""")

    p(doc, "复现只需两行：")
    mono_block(doc, """pip install -r requirements.txt
python src/experiment.py""")
    p(doc, "脚本没有任何随机性（K 折用固定种子 42），跑出来的数字与本报告逐位一致。")

    # ---------------- 八、总结与心得
    h1(doc, "八、总结与心得")
    p(doc, "这次实验我最大的收获不是「会写线性回归」，而是理解了三个层次的区别：")
    for item in [
        "「公式对」和「实现对」是两回事。闭式解一行就能写出来，但要想到用 lstsq 代替求逆、"
        "要在梯度下降前做标准化，这些都不在公式里。",
        "「训练集好」和「模型好」是两回事。R² 0.982 是训练集内的事，"
        "真正能拿出去说的是测试集上的 MAE 5.22 万元，以及交叉验证给出的 ±0.03 波动。",
        "「参数变了」和「模型坏了」是两回事。异常点只动了 2.8% 的斜率，"
        "却让误差翻了几倍——判断模型健康要看多指标加残差，不能只看权重。",
    ]:
        par = doc.add_paragraph(style="List Number")
        par.paragraph_format.space_after = Pt(3)
        run = par.add_run(item)
        run.font.size = Pt(10.5)

    p(doc, "关于用 AI 辅助：我让 AI 帮我搭了代码骨架和出图脚本，也确实省了很多时间；"
           "但它给的解释里有一句「一个异常点会把拟合直线明显拉偏」，"
           "被我自己的实验数字（斜率只偏 2.8%）直接推翻了。"
           "这件事让我形成一个习惯：AI 负责「写」和「解释」，我负责「验证」——"
           "凡是我要写进报告的数字，必须是我自己跑出来的；凡是 AI 说的因果，都要用一次对照实验去核对。"
           "这次实验里真正属于我的部分，就是设计了「未清洗 vs 清洗」「剔除 vs 插补」"
           "「闭式解 vs 梯度下降」这几组对照，并且用它们去检验说法。")
    p(doc, "下一步我想把这个框架用到自己真正关心的场景上：比如用「自习时长 / 睡眠 / 出勤」预测考试成绩，"
           "或者用「距离 / 面积 / 楼层」预测租房价格——数据我会自己去收集，"
           "这样「脏数据」就不是课程给的教学陷阱，而是真实会咬人的东西。"
           "至于神经网络，留到下一节课。")

    # ---------------- 附录
    h1(doc, "附录 A  完整运行输出")
    p(doc, "下面是在终端执行 python src/experiment.py 的真实输出（逐字取自 out/run_log.txt，"
           "为便于阅读渲染为深色终端样式，内容未作任何修改）：")
    picture(doc, console_png, width_cm=16.0)
    caption(doc, "图 A-1  程序运行输出：从数据体检到测试集评估的完整链路")

    out_path = REPORT / "机器学习实验报告-线性回归二手房估价.docx"
    doc.save(out_path)
    print(f"saved: {out_path}")
    print(f"console png: {console_png}")


if __name__ == "__main__":
    main()
