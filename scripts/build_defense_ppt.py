"""Build the 14-slide SET4750G final-defense deck (16:9, editable PPTX).

Run from the project root:
    python scripts/build_defense_ppt.py
Output:
    reports/defense/SET4750G_final_defense.pptx
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "reports" / "defense"
OUT.mkdir(parents=True, exist_ok=True)

INK = RGBColor(0x15, 0x2E, 0x46)
SLATE = RGBColor(0x41, 0x5B, 0x70)
TEAL = RGBColor(0x02, 0x6D, 0x73)
BLUE = RGBColor(0x00, 0x72, 0xB2)
ORANGE = RGBColor(0xD5, 0x5E, 0x00)
GREY = RGBColor(0x76, 0x76, 0x76)
LIGHT = RGBColor(0xF2, 0xF5, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1B, 0x7F, 0x4B)
RED = RGBColor(0xB2, 0x2A, 0x2A)

FONT = "Arial"
W, H = 13.333, 7.5


def slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def rect(slide, x, y, w, h, color, line=None):
    from pptx.enum.shapes import MSO_SHAPE
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
    shape.shadow.inherit = False
    return shape


def textbox(slide, x, y, w, h, text, size=18, color=INK, bold=False,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.line_spacing = spacing
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def bullets(slide, x, y, w, h, items, size=17, color=INK, gap=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    first = True
    for item in items:
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        paragraph.level = level
        paragraph.space_after = Pt(gap)
        paragraph.line_spacing = 1.05
        run = paragraph.add_run()
        run.text = ("• " if level == 0 else "– ") + text
        run.font.name = FONT
        run.font.size = Pt(size if level == 0 else size - 2)
        run.font.color.rgb = color if level == 0 else SLATE
    return box


def header(slide, kicker, title, number=None, subtitle=None):
    rect(slide, 0, 0, W, 0.10, TEAL)
    textbox(slide, 0.62, 0.36, 9.0, 0.30, kicker.upper(), size=11, color=TEAL, bold=True)
    textbox(slide, 0.62, 0.66, 12.0, 0.75, title, size=30, color=INK, bold=True)
    if subtitle:
        textbox(slide, 0.62, 1.38, 12.0, 0.35, subtitle, size=14, color=SLATE)
    footer(slide, number)


def footer(slide, number=None):
    rect(slide, 0.62, 7.10, 12.1, 0.012, RGBColor(0xD8, 0xD8, 0xD8))
    textbox(slide, 0.62, 7.18, 8.0, 0.24,
            "SET4750G  ·  Lightweight three-class fatigue detection", size=9, color=GREY)
    if number is not None:
        textbox(slide, 11.9, 7.18, 0.8, 0.24, f"{number:02d}", size=10, color=GREY,
                align=PP_ALIGN.RIGHT)


def picture(slide, path, x, y, w=None, h=None):
    kwargs = {}
    if w is not None:
        kwargs["width"] = Inches(w)
    if h is not None:
        kwargs["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


def caption(slide, x, y, w, text):
    textbox(slide, x, y, w, 0.42, text, size=9.5, color=GREY, italic=True, spacing=1.0)


def takeaway(slide, text, y=6.20):
    rect(slide, 0.62, y, 0.08, 0.52, ORANGE)
    textbox(slide, 0.84, y + 0.02, 11.7, 0.52, text, size=16, color=INK, bold=True)


def table(slide, x, y, w, h, data, col_widths=None, font_size=13, header_size=12,
          first_col_bold=False):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for index, width in enumerate(col_widths):
            tbl.columns[index].width = Inches(w * width / total)
    for r, row in enumerate(data):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if r == 0 else (WHITE if r % 2 else LIGHT)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = str(value)
            run.font.name = FONT
            run.font.size = Pt(header_size if r == 0 else font_size)
            run.font.bold = (r == 0) or (first_col_bold and c == 0)
            run.font.color.rgb = WHITE if r == 0 else INK
    return tbl


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # 01 — Title
    s = slide(prs)
    rect(s, 0, 0, W, 7.5, INK)
    rect(s, 0.9, 1.35, 0.10, 2.9, TEAL)
    textbox(s, 1.25, 1.25, 11.2, 0.35, "SET4750G  ·  UNDERGRADUATE DEEP LEARNING  ·  FINAL DEFENSE",
            size=12, color=RGBColor(0x9F, 0xD3, 0xD6), bold=True)
    textbox(s, 1.25, 1.75, 11.2, 1.55,
            "Lightweight Video-Based\nThree-Class Fatigue Detection", size=42, color=WHITE, bold=True, spacing=1.0)
    textbox(s, 1.25, 3.42, 11.2, 0.5,
            "Fusing interpretable facial priors with temporal visual features",
            size=21, color=RGBColor(0xC9, 0xD6, 0xDF))
    rect(s, 1.25, 4.25, 4.4, 0.02, RGBColor(0x4A, 0x6A, 0x82))
    textbox(s, 1.25, 4.50, 11.2, 0.40, "Yutong Mao  ·  Yiqi Cai", size=19, color=WHITE, bold=True)
    textbox(s, 1.25, 4.95, 11.2, 0.35, "12 December 2026", size=13, color=RGBColor(0xC9, 0xD6, 0xDF))
    textbox(s, 1.25, 5.85, 11.2, 0.55,
            "“Same windows, two protocols: why 99% is a protocol artifact.”",
            size=17, color=RGBColor(0x9F, 0xD3, 0xD6), italic=True)
    notes(s, "开场 20 秒：我们想知道，给模型一段从没见过的人的视频，它能否分辨清醒、低警觉和困倦。"
             "我们的答案不是一个更高的准确率，而是一个更公平的评估协议，以及它暴露出的失败模式。")

    # 02 — The 99% problem
    s = slide(prs)
    header(s, "Motivation", "The 99% problem", 2,
           "What exactly does a headline accuracy measure?")
    bullets(s, 0.75, 1.95, 6.5, 3.6, [
        ("Papers report 99.63% / 99.15% on NTHU-DDD and YawDD.", 0),
        ("Most numbers come from subject-dependent, frame-level protocols.", 0),
        ("The same driver — and adjacent frames — appear in train and test.", 0),
        ("Identity, background and lighting become shortcuts.", 0),
        ("The question is not “is 99% wrong?”, but “what does it measure?”", 0),
    ], size=18, gap=12)
    rect(s, 7.55, 1.95, 4.95, 3.5, LIGHT)
    textbox(s, 7.85, 2.15, 4.35, 0.35, "OUR QUESTION", size=12, color=TEAL, bold=True)
    textbox(s, 7.85, 2.55, 4.35, 2.6,
            "On people the model has never seen, how well does a lightweight video model distinguish alert, low-vigilance and drowsy?",
            size=20, color=INK, bold=False, spacing=1.12)
    takeaway(s, "Establish a fair evaluation before arguing about model design.")
    notes(s, "不是质疑文献，而是问这个 99% 测的是什么。受试者相关、帧级评估会把身份和背景当成捷径。")

    # 03 — Setup
    s = slide(prs)
    header(s, "Setup", "A controlled 2×2 on frozen features", 3)
    bullets(s, 0.75, 1.75, 5.6, 4.6, [
        ("UTA-RLDD: 60 subjects, 182 videos, 22,553 five-second windows.", 0),
        ("Three classes: alert / low-vigilant / drowsy.", 0),
        ("Frozen MobileNetV3-Small: 576-d per frame, no fine-tuning.", 0),
        ("2×2: frame pooling vs causal GRU × no prior vs FiLM prior.", 0),
        ("Subject-disjoint split: 42 / 9 / 9 subjects, 3 seeds.", 0),
        ("Same cached features for every cell and both protocols.", 0),
    ], size=16, gap=10)
    picture(s, FIG / "Figure1_architecture.png", 6.55, 1.62, w=6.25)
    caption(s, 6.55, 6.25, 6.25, "Architecture: frozen encoder → frame pooling / GRU → FiLM gate over 34 facial priors.")
    notes(s, "55 秒：60 人、182 段视频、22,553 个五秒窗口。16 帧送进冻结的 MobileNetV3-Small，"
             "用帧平均或 GRU 聚合，再分别加入或移除先验。第五个模型只看 34 个先验。")

    # 04 — Two protocols
    s = slide(prs)
    header(s, "Protocol", "Two protocols, the same windows", 4,
           "Change only the split; keep the windows, features and recipe fixed.")
    data = [
        ["", "Subject-disjoint (primary)", "Within-subject (contrast)"],
        ["Train / val / test", "42 / 9 / 9 subjects", "70 / 15 / 15 windows per (subject, class)"],
        ["Subject overlap", "None", "All 60 subjects in every split"],
        ["Video overlap", "None", "Same videos can cross splits"],
        ["Used for", "All performance claims", "Only the honesty-gap H3"],
    ]
    table(s, 0.75, 1.95, 11.85, 2.55, data, col_widths=[2.2, 3.0, 4.4], font_size=13)
    textbox(s, 0.75, 4.95, 11.8, 0.9,
            "Same windows, same cached features, same training recipe. The only change is which identities the model may see.",
            size=17, color=SLATE, italic=True)
    takeaway(s, "The within-subject split is a leakage upper bound, not deployment performance.", y=5.85)
    notes(s, "60 秒：主实验按人分成 42、9、9 人。对照实验在每个人的每类状态里打乱窗口。"
             "后者的训练和测试可能来自同一段视频。两种协议用同一批窗口。")

    # 05 — Main result
    s = slide(prs)
    header(s, "Result 1", "On unseen people, RF beats every CNN", 5)
    data = [
        ["Model", "Test Macro-F1", "Alert recall", "Test QWK"],
        ["RF-Prior (34 features)", "0.453 ± 0.003", "0.452", "0.170"],
        ["CNN-Frame", "0.232 ± 0.015", "0.135", "−0.175"],
        ["CNN-Frame-Prior", "0.253 ± 0.023", "0.210", "−0.126"],
        ["CNN-GRU", "0.253 ± 0.013", "0.079", "−0.113"],
        ["CNN-GRU-Fusion", "0.268 ± 0.021", "0.169", "−0.052"],
        ["Majority class", "0.167", "—", "0"],
    ]
    table(s, 0.75, 1.80, 11.85, 3.15, data, col_widths=[3.3, 2.7, 2.2, 2.2],
          font_size=13, first_col_bold=True)
    textbox(s, 0.75, 5.15, 11.8, 0.7,
            "The four CNN cells cluster in 0.232–0.268. Neither temporal modeling nor prior injection changes the conclusion.",
            size=16, color=SLATE)
    takeaway(s, "A frozen ImageNet encoder + a shallow head is a strict negative result on new people.")
    notes(s, "50 秒：在新受试者上，随机森林 Macro-F1 为 0.453，表现最好的视觉模型 GRU 加先验为 0.268。"
             "这个结论只覆盖当前的冻结特征和训练配方。")

    # 06 — Honesty gap
    s = slide(prs)
    header(s, "Result 2  ·  hero", "The honesty gap: 99% is protocol leakage", 6)
    picture(s, FIG / "Figure3_within_vs_disjoint.png", 2.62, 1.55, w=8.10)
    caption(s, 2.62, 5.92, 8.10, "Window test Macro-F1, subject-disjoint (dark) vs within-subject (light); mean ± seed SD, n = 3.")
    textbox(s, 0.75, 6.32, 11.85, 0.55,
            "RF +0.363   ·   CNN +0.730 to +0.765   ·   within-subject accuracy is an upper bound on leakage",
            size=15, color=INK, bold=True)
    notes(s, "75 秒：在熟悉身份上，视觉模型达到 0.997 至 0.998，随机森林也达到 0.816。"
             "测试身份是否出现过会明显影响结果。两种协议的测试样本也不同，无法把全部差距都解释成身份记忆。"
             "这是全文最重要的一张图，停 5 秒。")

    # 07 — Alert failure
    s = slide(prs)
    header(s, "Result 3", "The failure mode is alert recall", 7)
    picture(s, FIG / "Figure2_confusion_matrices.png", 0.75, 1.55, w=7.0)
    caption(s, 0.75, 5.55, 7.0, "Row-normalized test confusion matrices: RF-Prior (a) vs CNN-GRU-Fusion (b).")
    rect(s, 8.05, 1.65, 4.35, 3.9, LIGHT)
    textbox(s, 8.30, 1.85, 3.9, 0.30, "PER-CLASS RECALL", size=12, color=TEAL, bold=True)
    bullets(s, 8.30, 2.25, 3.85, 3.1, [
        ("Alert: RF 0.452 vs CNN 0.079–0.210", 0),
        ("Low-vigilant: comparable (0.27–0.37)", 0),
        ("Drowsy: RF 0.567 vs CNN 0.21–0.37", 0),
        ("The gap is driven by collapsed alert recall, not by low-vigilant confusion.", 0),
    ], size=14, gap=9)
    takeaway(s, "The CNN is not “confused about drowsy”; alert is swallowed by the middle class.", y=6.20)
    notes(s, "60 秒：看清醒这一行。随机森林更常把清醒错判成困倦，GRU 加先验最常判成低警觉。"
             "只看总体得分会漏掉这类差别。")

    # 08 — Prior groups
    s = slide(prs)
    header(s, "Post-midterm  ·  W15", "Which priors actually carry the signal?", 8)
    picture(s, FIG / "w15" / "FigureW15_1_prior_groups.png", 0.75, 1.65, w=7.0)
    caption(s, 0.75, 5.55, 7.0, "Leave-one-prior-group-out change in RF test Macro-F1; error bars are seed SD (n = 3).")
    bullets(s, 8.05, 1.80, 4.55, 3.9, [
        ("Head pose: −0.0425 (largest)", 0),
        ("Mouth: −0.0286", 0),
        ("Eye: −0.0081, within seed noise", 0),
        ("Events: strong alone (0.4132) but redundant in the full model (−0.0047)", 0),
        ("“Prior injection” is not monolithic: EAR/PERCLOS are not the main driver.", 0),
    ], size=15, gap=10)
    takeaway(s, "Head pose and mouth matter; the canonical eye cues are largely redundant.", y=6.20)
    notes(s, "70 秒：我们把 34 个特征分为五组，先看删掉一组损失多少，再看只留这一组还能得多少。"
             "删掉头姿下降 0.0425，删掉嘴部下降 0.0286，眼部只有 0.0081。"
             "单独留事件组最高，但删掉它损失很小，说明信息冗余。")

    # 09 — FiLM vs concat
    s = slide(prs)
    header(s, "Post-midterm  ·  W15", "FiLM vs concat is a trade-off, not a winner", 9)
    picture(s, FIG / "w15" / "FigureW15_2_fusion.png", 0.75, 1.65, w=7.1)
    caption(s, 0.75, 5.45, 7.1, "Paired FiLM − concat Macro-F1; positive favors FiLM. Intervals: one SD over three paired differences.")
    bullets(s, 8.15, 1.80, 4.45, 3.8, [
        ("Clean: FiLM +0.018 (frame), +0.022 (GRU)", 0),
        ("Gaussian blur: concat leads, GRU −0.059 in 3/3 seeds", 0),
        ("FiLM also adds parameters, so this is not a pure gate effect.", 0),
        ("The gate is prior-only: it cannot see visual degradation.", 0),
        ("H2 tested by prior ablation, not gate statistics.", 0),
    ], size=15, gap=9)
    takeaway(s, "FiLM buys clean accuracy; concat buys shift stability. Neither is universally robust.", y=6.20)
    notes(s, "75 秒：每个点是三个种子中 FiLM 减拼接的平均分差。原图上 FiLM 领先，"
             "高斯模糊下 GRU 反过来由拼接领先 0.0593，三个种子方向一致。"
             "这里用的是为对照重新训练的模型，不能和正式 W14 表横向相减。")

    # 10 — Errors and calibration
    s = slide(prs)
    header(s, "Post-midterm  ·  W15 / W16", "Wrong, and confidently wrong", 10)
    picture(s, FIG / "w15" / "FigureW15_4_subject_errors.png", 0.75, 1.65, w=6.2)
    caption(s, 0.75, 5.35, 6.2, "Per-subject error rate: the GRU with priors is worse on 8 of 9 subjects.")
    data = [
        ["Model", "Confidence", "Accuracy", "ECE"],
        ["CNN (4 cells)", "0.83–0.92", "0.23–0.27", "0.58–0.66"],
        ["RF-Prior", "0.55", "0.46", "0.098"],
    ]
    table(s, 7.25, 1.85, 5.2, 1.55, data, col_widths=[1.7, 1.3, 1.2, 1.0], font_size=13)
    bullets(s, 7.25, 3.75, 5.2, 2.0, [
        ("GRU + priors: 1,839 errors with confidence ≥ 0.90; RF: 37.", 0),
        ("Temperature scaling: ECE → 0.10–0.19, accuracy unchanged.", 0),
        ("Fixing calibration is not fixing discrimination.", 0),
    ], size=14, gap=9)
    takeaway(s, "CNN failures are subject-clustered and overconfident; calibration is a second failure axis.", y=6.15)
    notes(s, "85 秒：3,323 个测试窗口里，五个模型有 1,007 个窗口都判错，其中 482 个真实标签是清醒。"
             "GRU 加先验平均置信度 91.4%，准确率只有 25.7%。温度缩放把 ECE 降到 0.1–0.19，但准确率不变。")

    # 11 — Corruption
    s = slide(prs)
    header(s, "Post-midterm  ·  W14", "Corruption moves the boundary; it is not robustness", 11)
    picture(s, FIG / "w14" / "w14_corruption_delta.png", 0.75, 1.65, w=6.35)
    caption(s, 0.75, 5.85, 6.35, "Change in Macro-F1 under five deterministic visual conditions; priors stay clean.")
    bullets(s, 8.05, 1.80, 4.55, 3.7, [
        ("Low light raises Macro-F1 for every cell (+0.04 to +0.08).", 0),
        ("Fixed eye mask raises all four cells; alert recall still collapses.", 0),
        ("Motion blur is the only consistently negative condition for prior cells.", 0),
        ("Matched augmix removes blur loss but the clean score drops; mouth shift persists.", 0),
        ("A fixed mask is a detectable shortcut, not natural occlusion.", 0),
    ], size=14, gap=8)
    takeaway(s, "Do not read a higher corrupted score as robustness; read the per-class recalls.", y=6.30)
    notes(s, "70 秒：换回正式的 W14 实验。这里仅改变图像输入，先验固定。"
             "无先验的 GRU 遇到嘴部遮挡时，把约 83% 的窗口都预测为低警觉；"
             "经过五条件均匀混合训练，这个比例变成约 26%。真实低警觉占比是 33.5%。")

    # 12 — What survives
    s = slide(prs)
    header(s, "Synthesis", "What survives, and what does not", 12)
    rect(s, 0.75, 1.70, 5.85, 4.15, RGBColor(0xEC, 0xF6, 0xEF))
    textbox(s, 1.05, 1.90, 5.3, 0.35, "SURVIVES", size=13, color=GREEN, bold=True)
    bullets(s, 1.05, 2.30, 5.25, 3.3, [
        ("Temporal effect: +0.018 Macro-F1, consistent across seeds", 0),
        ("Honesty gap: RF +0.363; CNN +0.730–0.765", 0),
        ("RF > CNN under subject-disjoint evaluation", 0),
        ("Prior groups: head pose and mouth matter; eye is redundant", 0),
        ("Calibration gap: CNN ECE 0.58–0.66 vs RF 0.098", 0),
    ], size=14, gap=9)
    rect(s, 6.90, 1.70, 5.70, 4.15, RGBColor(0xFB, 0xEE, 0xEC))
    textbox(s, 7.20, 1.90, 5.1, 0.35, "DOES NOT SURVIVE", size=13, color=RED, bold=True)
    bullets(s, 7.20, 2.30, 5.05, 3.3, [
        ("Adaptive gate H2: gate is prior-only; prior swap is flat", 0),
        ("Corruption robustness: score gains are boundary shifts", 0),
        ("Cross-dataset transfer: NTHU frame-level Macro-F1 0.480 (AUC 0.540)", 0),
        ("“CNN is deployable”: alert recall and calibration fail", 0),
        ("A single 99% number as evidence of fatigue understanding", 0),
    ], size=14, gap=9)
    takeaway(s, "The contribution is a credible evaluation and diagnosis, not a higher score.", y=6.15)
    notes(s, "60 秒：成立的包括时序小效应、诚实差距、RF 更强、先验分组和校准差异。"
             "不成立的是自适应门控、corruption 鲁棒性和 CNN 可用性。")

    # 13 — Limitations
    s = slide(prs)
    header(s, "Limitations", "What this study cannot claim", 13)
    bullets(s, 0.75, 1.75, 6.2, 4.4, [
        ("Nine test subjects, three seeds; the test split has been inspected repeatedly.", 0),
        ("Windows are correlated and video labels are not per-window ground truth.", 0),
        ("Corruption is deterministic and fixed-parameter, not natural degradation.", 0),
        ("The backbone is frozen; no fine-tuning pilot was completed.", 0),
        ("External probe is frame-level, binary, and uses a four-subject Kaggle NTHU-DDD mirror.", 0),
        ("Temperature is fitted on nine validation subjects.", 0),
        ("The demo is a research prototype, not a medical or driving-safety product.", 0),
    ], size=14, gap=9)
    rect(s, 7.35, 1.75, 5.25, 4.2, LIGHT)
    textbox(s, 7.65, 1.95, 4.7, 0.35, "NEXT STEPS", size=12, color=TEAL, bold=True)
    bullets(s, 7.65, 2.35, 4.65, 3.4, [
        ("Run the full temporal pipeline on the official NTHU-DDD videos.", 0),
        ("Fine-tune the last MobileNet block as a causal test.", 0),
        ("Quality-conditioned gate + matched training.", 0),
        ("Prospective, subject-disjoint calibration study.", 0),
    ], size=14, gap=10)
    takeaway(s, "We state these limits explicitly; they are part of the result, not a footnote.", y=6.20)
    notes(s, "75 秒：主动说局限，比被问出来好。测试集只有九个人，同一个人的相邻窗口有关联，"
             "三个随机种子也没有引入新的人。下一步会把外部二分类验证和三分类主结果分开报告。")

    # 14 — Conclusion
    s = slide(prs)
    rect(s, 0, 0, W, 7.5, INK)
    rect(s, 0.9, 1.55, 0.10, 2.2, TEAL)
    textbox(s, 1.25, 1.45, 11.2, 0.35, "CONCLUSION", size=12, color=RGBColor(0x9F, 0xD3, 0xD6), bold=True)
    textbox(s, 1.25, 1.85, 11.3, 1.9,
            "Establish fair evaluation\nbefore arguing about model design.",
            size=36, color=WHITE, bold=True, spacing=1.05)
    bullets(s, 1.25, 3.95, 11.2, 1.7, [
        ("A reproducible honesty gap on the same windows and features.", 0),
        ("A diagnosed negative result: alert recall, subject shift, calibration.", 0),
        ("A reusable protocol for priors, corruption, fusion and external probes.", 0),
    ], size=17, color=RGBColor(0xD9, 0xE2, 0xE9), gap=8)
    textbox(s, 1.25, 5.95, 11.2, 0.45, "Thank you.  Questions?", size=24, color=WHITE, bold=True)
    textbox(s, 1.25, 6.55, 11.2, 0.35,
            "Yutong Mao  ·  Yiqi Cai  ·  SET4750G  ·  12 December 2026",
            size=11, color=RGBColor(0x9F, 0xD3, 0xD6))
    notes(s, "45 秒：我们建议优先看新受试者上的结果。随机森林里，头姿和嘴部提供了最大的边际贡献。"
             "融合方式的优势随输入条件发生反转。接下来最需要验证的是新身份、新场景和预测置信度能否同时泛化。")

    target = OUT / "SET4750G_final_defense.pptx"
    prs.save(target)
    return target


if __name__ == "__main__":
    path = build()
    print(f"wrote {path}  ({path.stat().st_size / 1024:.0f} KB)")
