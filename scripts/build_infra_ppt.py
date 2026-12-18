#!/usr/bin/env python3
"""Build the AI-infra share deck (30 min): "AI Native 时代：拆开 AI 应用的黑盒".

15 pages，沿用 build_ppt.py 的视觉模板；复用 charts/ 里由 build_ppt.make_charts() 生成的实测图。
  1  封面                       8  框架（PyTorch / transformers）
  2  AI 系统全栈架构图           9  推理引擎（vLLM / SGLang / ONNX Runtime）
  3  硬件层                     10  应用层与 AI Native
  4  网络（NVLink/RDMA/IB）     11  一个请求的完整链路
  5  集合通信（NCCL/gloo）      12  收尾实验：纯 CPU 跑通
  6  算子库                     13  用全栈知识预判每个实测数字
  7  编译器（LLVM/Triton/TVM）  14  训练视角：为什么必须多卡
                                15  总结 + 一键部署
"""
import json, os
import matplotlib
matplotlib.use("Agg")
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.expanduser("~/cpu-llm-demo")
D1 = json.load(open(os.path.join(BASE, "results.json")))
D2 = json.load(open(os.path.join(BASE, "results_more.json")))
CHART_DIR = os.path.join(BASE, "charts")
IMG_DIR = os.path.join(BASE, "shots", "terminal_imgs")
OUT_PPTX = os.path.join(BASE, "AI_Infra_Stack_30min_Share.pptx")
TOTAL = 15

NAVY, NAVY_MID, BG_LIGHT, WHITE = RGBColor(0x0F, 0x17, 0x2A), RGBColor(0x1E, 0x29, 0x3B), RGBColor(0xF8, 0xFA, 0xFC), RGBColor(0xFF, 0xFF, 0xFF)
BLUE, BLUE_SOFT = RGBColor(0x25, 0x63, 0xEB), RGBColor(0xEB, 0xF3, 0xFF)
TEAL, TEAL_SOFT = RGBColor(0x0D, 0x94, 0x88), RGBColor(0xE6, 0xF7, 0xF5)
ORANGE, ORNG_SOFT = RGBColor(0xEA, 0x58, 0x0C), RGBColor(0xFF, 0xF1, 0xE6)
PURPLE, PURP_SOFT = RGBColor(0x7C, 0x3A, 0xED), RGBColor(0xF3, 0xEE, 0xFF)
TEXT_DARK, TEXT_MUTED, BORDER, ROW_ALT = RGBColor(0x0F, 0x17, 0x2A), RGBColor(0x47, 0x55, 0x69), RGBColor(0xCB, 0xD5, 0xE1), RGBColor(0xF1, 0xF5, 0xF9)
SKY, SLATE, LIGHT = RGBColor(0x93, 0xC5, 0xFD), RGBColor(0x94, 0xA3, 0xB8), RGBColor(0xCB, 0xD5, 0xE1)
PALE = RGBColor(0xE2, 0xE8, 0xF0)
PPT_FONT = "Noto Sans CJK SC"
MONO_FONT = "DejaVu Sans Mono"


def set_bg(slide, color):
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = color

def add_rect(slide, x, y, w, h, fill_color=WHITE, border_color=None, border_pt=1.0, radius=True):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius and len(s.adjustments) > 0:
        s.adjustments[0] = 0.04
    if fill_color is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill_color
    if border_color is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = border_color; s.line.width = Pt(border_pt)
    s.shadow.inherit = False
    return s

def add_text(slide, x, y, w, h, text, size=14, color=TEXT_DARK, bold=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.22):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = valign
    for attr in ("margin_left", "margin_right"):
        setattr(tf, attr, Inches(0.05))
    tf.margin_top = Inches(0.03); tf.margin_bottom = Inches(0.03)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = line_spacing
        r = p.add_run(); r.text = line
        r.font.name = PPT_FONT; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return tb

def add_bullets(slide, x, y, w, h, items, size=13, color=TEXT_DARK, bullet_color=BLUE, space_after=6, body_color=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after); p.line_spacing = 1.2
        r0 = p.add_run(); r0.text = "▸ "
        r0.font.name = PPT_FONT; r0.font.size = Pt(size); r0.font.bold = True; r0.font.color.rgb = bullet_color
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run(); r1.text = lead
            r1.font.name = PPT_FONT; r1.font.size = Pt(size); r1.font.bold = True; r1.font.color.rgb = color
            r2 = p.add_run(); r2.text = body
            r2.font.name = PPT_FONT; r2.font.size = Pt(size); r2.font.color.rgb = body_color or (TEXT_MUTED if color == TEXT_DARK else LIGHT)
        else:
            r1 = p.add_run(); r1.text = item
            r1.font.name = PPT_FONT; r1.font.size = Pt(size); r1.font.color.rgb = color
    return tb

def add_mono(slide, x, y, w, h, lines, size=10.5, color=TEXT_DARK, fill_color=BG_LIGHT, border_color=BORDER, spacing=1.28):
    add_rect(slide, x, y, w, h, fill_color=fill_color, border_color=border_color, border_pt=1.0, radius=True)
    tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.10), Inches(w - 0.34), Inches(h - 0.20))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0); tf.margin_right = Inches(0); tf.margin_top = Inches(0); tf.margin_bottom = Inches(0)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT; p.line_spacing = spacing
        r = p.add_run(); r.text = line
        r.font.name = MONO_FONT if all(ord(c) < 128 for c in line) else PPT_FONT
        r.font.size = Pt(size); r.font.color.rgb = color
    return tb

def add_header(slide, tag, title, page, dark=False):
    add_rect(slide, 0, 0, 13.333, 0.08, fill_color=BLUE, radius=False)
    add_rect(slide, 0.55, 0.28, 2.75, 0.32, fill_color=(RGBColor(0x1E, 0x3A, 0x8A) if dark else BLUE_SOFT))
    add_text(slide, 0.55, 0.28, 2.75, 0.32, tag, size=10.5, color=(SKY if dark else BLUE), bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 0.55, 0.65, 12.0, 0.55, title, size=22, color=(WHITE if dark else TEXT_DARK), bold=True)
    add_rect(slide, 0.55, 1.24, 12.23, 0.02, fill_color=(RGBColor(0x33, 0x41, 0x55) if dark else BORDER), radius=False)
    ft = SLATE if dark else TEXT_MUTED
    add_text(slide, 0.55, 7.08, 9.5, 0.3, "AI Native · AI 应用背后的基础设施（30 分钟技术分享）", size=9.5, color=ft)
    add_text(slide, 11.4, 7.08, 1.38, 0.3, f"{page:02d} / {TOTAL:02d}", size=10, color=ft, bold=True, align=PP_ALIGN.RIGHT)

def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

def add_kpi(slide, x, y, w, h, label, value, sub, accent=BLUE):
    add_rect(slide, x, y, w, h, fill_color=WHITE, border_color=BORDER)
    add_rect(slide, x, y, 0.08, h, fill_color=accent, radius=False)
    add_text(slide, x + 0.18, y + 0.09, w - 0.25, 0.26, label, size=10.5, color=TEXT_MUTED, bold=True)
    add_text(slide, x + 0.18, y + 0.36, w - 0.25, 0.42, value, size=19, color=accent, bold=True)
    add_text(slide, x + 0.18, y + 0.80, w - 0.25, 0.30, sub, size=9.3, color=TEXT_MUTED)

def style_table(table, col_widths, headers, rows, font_size=10.5, align_last_left=True):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for c, h in enumerate(headers):
        cell = table.cell(0, c); cell.fill.solid(); cell.fill.fore_color.rgb = NAVY; cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = h; r.font.name = PPT_FONT; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = WHITE
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.cell(ri + 1, ci); cell.fill.solid(); cell.fill.fore_color.rgb = WHITE if ri % 2 == 0 else ROW_ALT
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if (align_last_left and len(str(val)) > 16) else PP_ALIGN.CENTER
            p.line_spacing = 1.12
            r = p.add_run(); r.text = str(val); r.font.name = PPT_FONT; r.font.size = Pt(font_size - 0.5)
            r.font.bold = (ci == 0); r.font.color.rgb = TEXT_DARK


def build():
    prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    dc, sy = D2["decode"], D2["system"]
    b1 = D1["benchmarks"]
    C = lambda n: os.path.join(CHART_DIR, n)
    TERM = lambda n: os.path.join(IMG_DIR, n)
    fp32_ms = dc["fp32_t4"]["median_ms"]; fp32_tps = dc["fp32_t4"]["tok_s"]
    bf16_ms = dc["bf16_t4"]["median_ms"]; int8_ms = dc["int8_dyn_t4"]["median_ms"]
    ttft = dc["fp32_t4"]["ttft_median_ms"]
    decode_pct = 2 * D2["params"]["total"] / (fp32_ms / 1000) / 1e9 / sy["peak_fp32_gemm_t4_gflops"] * 100

    # ---------------- 1 封面（深蓝）
    s = prs.slides.add_slide(blank); set_bg(s, NAVY)
    add_rect(s, 0, 0, 13.333, 0.12, fill_color=BLUE, radius=False)
    add_rect(s, 8.85, 0.85, 3.95, 5.8, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_text(s, 9.12, 1.12, 3.4, 0.4, "本次分享的内容", size=14, color=SKY, bold=True)
    add_bullets(s, 9.12, 1.62, 3.45, 4.85, [
        ("全景：", "一张 AI 系统全栈架构图"),
        ("逐层：", "自下而上，每层解决什么问题"),
        ("串线：", "一个请求的完整链路"),
        ("验证：", "纯 CPU 推理实测，数字可逐层预判"),
        ("带走：", "一键部署脚本，回去自己跑"),
    ], size=11.5, color=WHITE, bullet_color=TEAL, space_after=11)
    add_rect(s, 0.75, 1.35, 3.6, 0.38, fill_color=RGBColor(0x1E, 0x3A, 0x8A))
    add_text(s, 0.75, 1.35, 3.6, 0.38, "AI Native · 基础设施内功 · 30 分钟", size=11, color=SKY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.75, 2.0, 7.9, 1.8, "AI Native 时代：\n拆开 AI 应用的黑盒", size=37, color=WHITE, bold=True, line_spacing=1.2)
    add_text(s, 0.75, 4.15, 7.8, 1.2, "你每天都在用 AI 应用；这场分享把它的技术栈拆成 8 层：\n硬件 · 网络 · 集合通信 · 算子库 · 编译器 · 框架 · 推理引擎 · 应用\n最后在一台纯 CPU 的云主机上，把全部结论逐层验证", size=15, color=LIGHT, line_spacing=1.35)
    add_rect(s, 0.75, 5.55, 2.2, 0.05, fill_color=TEAL, radius=False)
    add_text(s, 0.75, 5.82, 7.6, 0.5, "收尾实测环境：Ubuntu 24.04 · 4 vCPU · 15 GB · PyTorch 2.15 CPU · Qwen2.5-0.5B-Instruct", size=12, color=SLATE)
    add_notes(s, "【第1页 · 1分钟】开场：AI native 的应用大家都在做，但背后是一整套基础设施。今天按一张全栈架构图自下而上过一遍，再跟一个请求走完链路，最后用纯 CPU 实验验证所有结论。")

    # ---------------- 2 AI 系统全栈架构图
    s = prs.slides.add_slide(blank); set_bg(s, WHITE)
    add_header(s, "00 · 全景", "AI 系统全栈架构图", 2)
    add_text(s, 0.55, 1.28, 12.2, 0.30,
             "自上而下：越靠近用户越靠上层，越靠下越贴近硬件；相邻层之间只通过接口依赖。编号 01 → 08 为今天自下而上的讲解顺序。",
             size=11.5, color=TEXT_MUTED)
    layers = [
        ("AI 应用", "08 · 模型应用", PURP_SOFT, PURPLE,
         ["RAG", "Agent 智能体", "Copilot 代码助手", "多模态应用", "生成式推荐"]),
        ("推理服务化", "07 · 推理引擎", RGBColor(0xE8, 0xF5, 0xE9), ORANGE,
         ["vLLM", "SGLang", "ONNX Runtime", "TensorRT-LLM", "llama.cpp"]),
        ("训练与推理框架", "06 · 框架", BLUE_SOFT, BLUE,
         ["PyTorch", "transformers", "JAX"]),
        ("AI 编译", "05 · 编译器", RGBColor(0xFF, 0xF6, 0xDE), PURPLE,
         ["LLVM", "Triton", "TVM", "torch.compile", "XLA"]),
        ("算子库", "04 · 算子库（Kernel）", TEAL_SOFT, TEAL,
         ["cuBLAS", "CUTLASS", "oneDNN", "FlashAttention"]),
        ("集合通信", "03 · 集合通信", ORNG_SOFT, ORANGE,
         ["NCCL", "gloo", "HCCL"]),
        ("互联网络", "02 · 互联（网）", ROW_ALT, SLATE,
         ["NVLink（机内）", "IB（跨机）", "RoCE", "Ethernet"]),
        ("AI 硬件", "01 · AI 硬件（算 / 存）", RGBColor(0xFB, 0xEA, 0xE8), RGBColor(0xC2, 0x41, 0x0C),
         ["GPU", "CPU", "NPU", "HBM / DDR"]),
    ]
    y = 1.62
    for label, cap, band_col, box_col, boxes in layers:
        add_rect(s, 1.95, y, 10.80, 0.52, fill_color=band_col, radius=False)
        n = len(boxes)
        bw = (8.20 - (n - 1) * 0.10) / n
        bx = 2.05
        for tech in boxes:
            add_rect(s, bx, y + 0.09, bw, 0.34, fill_color=WHITE, border_color=box_col, border_pt=1.2)
            add_text(s, bx, y + 0.09, bw, 0.34, tech, size=9.5, color=TEXT_DARK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
            bx += bw + 0.10
        add_text(s, 10.40, y + 0.14, 2.25, 0.26, cap, size=9.5, color=TEXT_MUTED, bold=True, align=PP_ALIGN.RIGHT)
        add_text(s, 0.35, y + 0.09, 1.50, 0.34, label, size=13, color=TEXT_DARK, bold=True, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
        y += 0.665
    add_text(s, 0.55, 6.90, 12.2, 0.26,
             "本分享按 01 → 08 自下而上逐层讲；每一层只回答一个问题——它为上一层解决了什么。",
             size=10.5, color=TEXT_MUTED)
    add_notes(s, "【第2页 · 2.5分钟】全景图，后面每一页都能挂上来。三个读法：① 越靠上离用户越近，越靠下越贴近硬件；② 编号 01→08 是今天的讲解顺序，自下而上；③ 相邻层之间只通过接口依赖——这也是新技术能逐层替换而不推翻全局的原因：换推理引擎不用动硬件，换集合通信库不用动框架。")

    # ---------------- 3 硬件层
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "01 · 硬件", "硬件：一切上限的来处", 3)
    add_rect(s, 0.55, 1.42, 6.60, 4.30, fill_color=WHITE, border_color=BORDER)
    t = s.shapes.add_table(6, 3, Inches(0.75), Inches(1.60), Inches(6.20), Inches(3.95)).table
    style_table(t, [1.30, 2.45, 2.45], ["维度", "GPU", "CPU"], [
        ["擅长", "大规模并行吞吐", "通用逻辑与控制流"],
        ["算力组织", "数千小核 + 张量指令", "少数大核 + SIMD"],
        ["内存", "HBM：贴着芯片、TB/s 级（公开规格）", "DDR：几十 GB/s（本机实测有效 23.5）"],
        ["单位算力成本", "贵，且常缺货", "便宜，随处可得"],
        ["在 AI 里的角色", "训练与推理的主力", "兜底：没有 GPU 也能跑（第 12 页）"]], font_size=10)
    add_text(s, 0.75, 5.68, 6.2, 0.30, "NPU：手机 / 车机里的专用加速器，牺牲通用性换能效，思路与 GPU 同源。", size=10, color=TEXT_MUTED)
    add_kpi(s, 7.35, 1.42, 5.43, 1.16, "本机实测锚点（CPU）", f"{sy['peak_fp32_gemm_t4_gflops']:.0f} GFLOP/s 峰值", f"4 线程 FP32 GEMM · 内存有效带宽 {sy['gemv256MB_t4_gbps']} GB/s", TEAL)
    add_rect(s, 7.35, 2.74, 5.43, 4.14, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 7.58, 2.92, 5.0, 3.9, [
        ("内存墙：", "算力的增长长期快过带宽——瓶颈往往不是「算不动」，而是「搬不动」。后面每一页都在和这道墙搏斗。"),
        ("为什么 HBM 贵：", "和计算芯片封在一起、又宽又近；DDR 又远又便宜——这是 GPU 与 CPU 的根本差异。"),
        ("选型视角：", "模型大小 × 精度 ≈ 需要多少内存；并发 × 上下文 ≈ 需要多少带宽。"),
        ("这一层的性格：", "最贵、迭代最慢、最难改——所以上面每一层都在围绕它做设计。"),
    ], size=11.5, bullet_color=BLUE, space_after=11)
    add_notes(s, "【第3页 · 2.5分钟】硬件层决定上限。两个数字贯穿全场：算力（能算多快）和带宽（能搬多快）。本机实测锚点先立在这：134 GFLOP/s、23.5 GB/s——收尾 CPU 实验的所有数字都会对照它们。表格里的 HBM/DDR 是公开规格的量级，实测锚点是我们自己的数据。")

    # ---------------- 4 网络
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "02 · 网络", "网络：显存的延伸，不是「上网」", 4)
    add_rect(s, 0.55, 1.42, 6.60, 4.30, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 1.54, 6.1, 0.32, "互联带宽的数量级（条长示意，公开规格）", size=12.5, color=TEXT_DARK, bold=True)
    bars = [
        ("NVLink（机内 GPU 间）", 4.90, "900 GB/s 量级", ORANGE),
        ("InfiniBand（跨机器）", 1.60, "400 Gb/s ≈ 50 GB/s", TEAL),
        ("RoCE（以太网承载 RDMA）", 1.05, "25~100 Gb/s", BLUE),
        ("普通以太网", 0.30, "1~3 GB/s", SLATE),
    ]
    by = 2.02
    for name, wlen, lab, col in bars:
        add_text(s, 0.78, by, 3.2, 0.26, name, size=10, color=INK if False else TEXT_DARK, bold=True)
        add_rect(s, 0.78, by + 0.28, wlen, 0.24, fill_color=col, radius=False)
        add_text(s, 0.90 + wlen, by + 0.26, 2.4, 0.28, lab, size=9.5, color=TEXT_MUTED)
        by += 0.72
    add_rect(s, 0.78, 5.02, 6.10, 0.62, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_text(s, 0.92, 5.08, 5.85, 0.52, "RDMA：绕过双方 CPU / 内核，直接写对方内存——微秒级延迟。在 AI 集群里，它就是「跨机器的内存拷贝」。", size=10, color=NAVY, line_spacing=1.2, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s, 7.35, 1.42, 5.43, 4.30, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 7.58, 1.60, 5.0, 4.0, [
        ("为什么必须：", "单机放不下 / 算不完 → 数据要在机器之间流动；流动速度决定集群是「一台逻辑大机器」，还是「一堆饿着的卡」。"),
        ("队形：", "机内 8 卡靠 NVLink 全互联；跨机器靠 RDMA（IB / RoCE）；日常运维才走普通以太网。"),
        ("摆放原则：", "通信量大的并行（张量 / 专家）放机内走 NVLink；通信少的并行（数据 / 流水）才跨机器走 IB。"),
        ("体验差别：", "同一次梯度同步，NVLink 不到 0.1 秒，普通以太网要 8 秒（第 5 页有账本）。"),
    ], size=11.5, bullet_color=ORANGE, space_after=11)
    add_rect(s, 0.55, 5.90, 12.23, 0.60, fill_color=NAVY)
    add_text(s, 0.80, 5.96, 11.7, 0.48, "一句话：网络把「很多台机器」变成「一台逻辑机器」——AI 集群里，网络不是上网，是显存的延伸。", size=11.5, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "【第4页 · 2分钟】把网络讲成「显存的延伸」而不是上网。四个数量级：NVLink 900 GB/s、IB 50、RoCE 中档、以太网个位数——差两个数量级以上，所以并行方式摆放错了，集群就是灾难。RDMA 的关键是绕过 CPU 直接写对方内存。")

    # ---------------- 5 集合通信
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "03 · 集合通信", "集合通信：多卡协作的通信规范", 5)
    add_rect(s, 0.55, 1.42, 4.85, 5.42, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("primitives.png"), Inches(0.68), Inches(1.56), width=Inches(4.60))
    add_rect(s, 5.60, 1.42, 7.18, 2.42, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 5.82, 1.56, 6.7, 2.2, [
        ("是什么：", "多张卡「同步参与」的通信动作。NCCL（NVIDIA，GPU 深度优化）· gloo（开源，CPU / 通用，PyTorch 自带）· HCCL（华为）。"),
        ("为什么必须有：", "模型切到多卡后，每张卡只剩局部信息——梯度、激活、参数必须按规范拼回来，数学上才等价于一张巨型卡。"),
        ("原语就四个：", "All-Reduce（梯度平均）· All-Gather（拼参数）· Reduce-Scatter（散发梯度）· All-to-All（专家分发）。"),
    ], size=11.5, bullet_color=PURPLE, space_after=9)
    add_rect(s, 5.60, 3.96, 7.18, 2.88, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("comm_time.png"), Inches(5.99), Inches(4.08), width=Inches(4.60))
    add_text(s, 10.68, 4.30, 1.95, 2.20, "同一份 7B 梯度\n（BF16 14 GB，\n8 卡 Ring）：\n\nNVLink 0.08 s\nIB 约 1 s\n以太网约 8 s\n\n（理论下限）", size=10, color=TEXT_MUTED, line_spacing=1.25)
    add_notes(s, "【第5页 · 2.5分钟】左图认脸：四个原语各干什么。右图是账本：同样的梯度同步，走 NVLink 不到 0.1 秒、走以太网 8 秒——比算一步还久。开源的 gloo 在 CPU 和小集群上很常用，PyTorch 默认后端就是它；GPU 大集群基本是 NCCL 的天下。")

    # ---------------- 6 算子库
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "04 · 算子库", "算子库：快，全靠手工微内核", 6)
    add_rect(s, 0.55, 1.42, 6.45, 4.30, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("module_attr.png"), Inches(0.62), Inches(1.50), width=Inches(6.31))
    add_rect(s, 0.55, 5.84, 6.45, 1.14, fill_color=NAVY)
    add_text(s, 0.74, 5.90, 6.07, 1.02, "这张图是纯 CPU 实测：单步 Decode 91% 的 CPU 时间是矩阵乘（aten::mm + addmm）。\nGPU 上结论相同且更极端——所以算子库的全部火力都对准矩阵乘。", size=10.2, color=PALE, line_spacing=1.22)
    add_rect(s, 7.20, 1.42, 5.58, 5.56, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 7.42, 1.60, 5.15, 5.3, [
        ("算子库是什么：", "把矩阵乘、注意力、归一化穷尽手工优化的 kernel 仓库。厂商：cuBLAS / CUTLASS（NVIDIA）、oneDNN（Intel）；社区：FlashAttention。"),
        ("为什么手写能快：", "SIMD / 张量指令、分块喂 cache、读写与计算重叠——把硬件的每一个周期都榨出来，通常比朴素实现快数倍。"),
        ("你的代码很朴素：", "框架里一行 nn.Linear，底下是这些微内核在跑；90% 的时间都花在这一层。"),
        ("FlashAttention 单讲：", "注意力本来要物化 S×S 的分数矩阵，它改成流式分块计算——显存从平方降到线性，长上下文的奠基。"),
    ], size=11.5, bullet_color=TEAL, space_after=11)
    add_notes(s, "【第6页 · 2分钟】算子库是「快」的真正来源。用我们自己的 CPU 实测图说话：91% 时间是矩阵乘。GPU 上一致。FlashAttention 单独点一句——它不是把注意力写快一点，而是换了算法的物化方式，长上下文全靠它。")

    # ---------------- 7 编译器
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "05 · 编译器", "编译器：把你写的数学，变成硬件喜欢的指令", 7)
    add_rect(s, 0.55, 1.42, 6.55, 4.20, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 1.54, 6.1, 0.30, "算子融合：把三次内存往返变成零次（示意）", size=12.5, color=TEXT_DARK, bold=True)
    add_text(s, 0.78, 1.96, 2.6, 0.26, "改写前：逐算子", size=10, color=TEXT_MUTED)
    bx = 0.78
    for nm in ("RMSNorm", "残差相加", "SiLU 门控"):
        add_rect(s, bx, 2.26, 1.60, 0.58, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
        add_text(s, bx, 2.26, 1.60, 0.58, nm, size=10.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, bx, 2.88, 1.60, 0.24, "中间结果 ↔ 内存", size=8.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
        bx += 1.75
    add_text(s, 2.90, 3.18, 2.0, 0.30, "↓ 编译器融合", size=11, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, 0.78, 3.52, 2.6, 0.26, "改写后：一个 kernel", size=10, color=TEXT_MUTED)
    add_rect(s, 0.78, 3.80, 5.04, 0.62, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=1.2)
    add_text(s, 0.92, 3.86, 4.80, 0.52, "RMSNorm + 残差 + SiLU：中间结果不落内存，带宽省下来了", size=10.2, color=NAVY, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.78, 4.56, 6.0, 0.60, "融合省的是「搬运」而不是「计算」；配合自动调优（tiling / 流水），同一份代码在不同硬件上都能接近该硬件的极限。", size=9.8, color=TEXT_MUTED, line_spacing=1.2)
    add_rect(s, 7.35, 1.42, 5.43, 4.20, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 7.58, 1.60, 5.0, 3.9, [
        ("LLVM：", "通用编译器底座——很多 AI 编译器站在它肩上做后端代码生成。"),
        ("Triton：", "用 Python 直接写 GPU kernel（OpenAI 出品），已是大模型 kernel 的事实标准之一。"),
        ("TVM / torch.compile：", "把整张计算图编译：算子融合 + 自动调优 + 跨硬件部署。"),
        ("关系：", "LLVM 在最底下做通用代码生成；Triton / TVM 在上面做领域专属的调度与调优。"),
    ], size=11.5, bullet_color=PURPLE, space_after=10)
    add_rect(s, 0.55, 5.74, 12.23, 1.24, fill_color=ORNG_SOFT, border_color=ORANGE, border_pt=1.2)
    add_text(s, 0.74, 5.80, 11.85, 1.12, "为什么单独一层：框架写的是「数学」，算子库提供「零件」，编译器负责按具体硬件把两者重新编排——\n同一份模型代码，跑到 NVIDIA、AMD、国产卡、CPU 上，编排结果完全不同。引擎里那些「开箱即快」的部分，多数是编译器在兜底。",
             size=10.8, color=NAVY, line_spacing=1.26)
    add_notes(s, "【第7页 · 2分钟】左图把「融合」讲穿：省的是搬运不是计算。右图理清四个名字的关系：LLVM 是通用底座，Triton 是写 kernel 的语言，TVM/torch.compile 是图级编译。不展开自动调优细节，点到为止。")

    # ---------------- 8 框架
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "06 · 框架", "框架：研究者的画布，也是性能的天花板", 8)
    add_rect(s, 0.55, 1.42, 6.45, 4.40, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 0.78, 1.60, 6.0, 4.1, [
        ("PyTorch：", "定义模型 + 自动微分；eager 模式逐算子即时执行——灵活、直观，研究期的事实标准。"),
        ("transformers：", "模型的「统一说明书」：一份接口跑几百种模型；generate() 里就是完整采样流水线（温度 / Top-P / 惩罚）。"),
        ("分布式抽象：", "DDP / FSDP / TP / PP 把「多卡」伪装成「单卡」——底下调用集合通信（第 5 页的四个原语就在这里被触发）。"),
    ], size=12, bullet_color=BLUE, space_after=12)
    add_rect(s, 7.20, 1.42, 5.58, 4.40, fill_color=WHITE, border_color=BORDER)
    t = s.shapes.add_table(4, 3, Inches(7.42), Inches(1.62), Inches(5.15), Inches(2.60)).table
    style_table(t, [1.25, 2.05, 1.85], ["模式", "特点", "什么时候用"], [
        ["eager", "逐算子解释执行", "研究 / 调试"],
        ["图编译", "融合 + 自动调优", "上线提效"],
        ["分布式", "多卡伪装成单卡", "大模型训练 / 推理"]], font_size=10)
    add_bullets(s, 7.42, 4.42, 5.15, 1.3, [
        ("框架的性格：", "通用优先、性能其次——所以才需要第 6 页兜底、第 9 页接管。"),
    ], size=11, bullet_color=BLUE, space_after=4)
    add_rect(s, 0.55, 5.94, 12.23, 1.04, fill_color=NAVY)
    add_text(s, 0.80, 6.02, 11.7, 0.88, "框架回答的问题：怎么让上百万人把模型「写出来」。它的便利是以性能为代价换的——\n本实验就停在框架层：PyTorch eager + transformers，没有任何更快的兜底（第 12 页会看到代价）。", size=11, color=WHITE, line_spacing=1.26)
    add_notes(s, "【第8页 · 1.5分钟】框架层两件事：统一接口（写出来）和分布式抽象（多卡伪装成单卡）。埋一个伏笔：收尾实验就停在框架层，没有任何更快的兜底——这就是它慢的原因之一。")

    # ---------------- 9 推理引擎
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "07 · 推理引擎", "推理引擎：从「算得对」到「算得便宜」", 9)
    add_rect(s, 0.55, 1.42, 6.45, 5.56, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 0.78, 1.60, 6.0, 5.3, [
        ("vLLM：", "PagedAttention——像操作系统分页管内存一样管 KV Cache，显存利用率大幅提升，吞吐数倍。"),
        ("SGLang：", "RadixAttention——前缀缓存复用；多轮对话、共享系统提示词的场景命中即省。"),
        ("ONNX / ONNX Runtime：", "ONNX 是模型交换格式，Runtime 是跨硬件引擎——「一次导出，多处部署」。"),
        ("TensorRT-LLM：", "NVIDIA 的闭源快车，深度绑定自家硬件。"),
        ("共同点：", "都不改模型数学，只改「调度与显存」——工程价值立竿见影。"),
    ], size=12, bullet_color=ORANGE, space_after=12)
    add_rect(s, 7.20, 1.42, 5.58, 5.56, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.42, 1.56, 5.15, 0.32, "服务化的三件套", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.42, 1.98, 5.15, 3.0, [
        ("Continuous Batching：", "新请求随时插入当前批，不必等整批结束。"),
        ("PagedAttention：", "KV Cache 分页共享，碎片几乎归零。"),
        ("Prefill / Decode 分离：", "算力型与带宽型负载分家，互不拖累。"),
    ], size=11.5, bullet_color=ORANGE, space_after=9)
    add_rect(s, 7.42, 5.00, 5.15, 0.62, fill_color=ORNG_SOFT, border_color=ORANGE, border_pt=1.0)
    add_text(s, 7.56, 5.06, 4.90, 0.52, "实测：批量算一个 Token 8.8 ms vs 逐个 152 ms（1/17）—— batching 是引擎存在的理由。", size=9.8, color=NAVY, line_spacing=1.2, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 7.42, 5.74, 5.15, 1.10, "延迟两指标：TTFT（首字延迟）与 TPOT（每 Token 延迟）——\n应用层「跟不跟得上」的手感，全部来自这两个数。", size=10.2, color=TEXT_MUTED, line_spacing=1.25)
    add_notes(s, "【第9页 · 2.5分钟】引擎层是当下最热的工程赛道。三个关键词：PagedAttention（显存分页）、Continuous Batching（动态拼批）、PD 分离（负载分家）。用实测数字 8.8 vs 152 ms 说明 batching 为什么是引擎的灵魂。TTFT/TPOT 两个词留给应用层。")

    # ---------------- 10 应用层与 AI Native
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "08 · 应用层", "应用层：AI Native 与三个工程约束", 10)
    add_rect(s, 0.55, 1.42, 6.60, 3.55, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 0.78, 1.60, 6.15, 3.3, [
        ("对话 / 助手：", "Chat 形态，考验 TTFT 与流式输出。"),
        ("Agent：", "模型 + 工具调用 + 多步规划，一次任务 = 几十次模型调用，成本敏感。"),
        ("RAG：", "检索增强生成——外挂知识库，考验长上下文与前缀复用。"),
        ("Copilot：", "代码 / 设计副驾，考验低延迟与编辑器集成。"),
        ("多模态：", "语音 / 图像 / 视频进同一个技术栈，底层不变、各层照旧。"),
    ], size=11.5, bullet_color=PURPLE, space_after=8)
    add_rect(s, 7.35, 1.42, 5.43, 3.55, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.58, 1.56, 5.0, 0.32, "AI Native：把模型当组件来设计", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.58, 1.98, 5.0, 2.9, [
        ("产品从第一天就假设：", "模型会升级、会换、会降级，接口不变。"),
        ("上下文即产品：", "提示词、检索、工具结果都是「喂给模型的上下文」，需要版本管理。"),
        ("体验 = 工程问题：", "「回复慢」「答非所问」「太贵」，拆开全是下面几层的参数。"),
    ], size=11.5, bullet_color=PURPLE, space_after=9)
    cards = [("延迟", "TTFT < 500 ms 才有「跟得上」的手感 → 决定模型大小、量化、分流与缓存。", BLUE),
             ("成本", "每个 Token 都是真金白银 → 决定批处理、前缀缓存、小模型路由。", TEAL),
             ("数据私有", "敏感数据不出门 → 决定自建推理栈还是调 API——这正是基础设施的用武之地。", ORANGE)]
    for i, (ct, cd, cc) in enumerate(cards):
        cx = 0.55 + i * 4.13
        add_rect(s, cx, 5.16, 3.94, 1.70, fill_color=WHITE, border_color=BORDER)
        add_rect(s, cx, 5.16, 3.94, 0.07, fill_color=cc, radius=False)
        add_text(s, cx + 0.16, 5.30, 3.62, 0.30, ct, size=12.5, color=cc, bold=True)
        add_text(s, cx + 0.16, 5.64, 3.62, 1.12, cd, size=10.5, color=TEXT_MUTED, line_spacing=1.24)
    add_notes(s, "【第10页 · 2分钟】回到应用层。AI Native 不是营销词：应用从第一天按「模型是组件、栈是基础设施」设计。三个工程约束（延迟、成本、私有）决定技术选型——而每个约束的解法都落在前面讲的某一层。")

    # ---------------- 11 一个请求的旅程
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "09 · 全链路", "一个请求的完整链路：穿过 8 层", 11)
    steps = [
        ("① 发消息", "应用层", "你的问题进入服务", PURPLE),
        ("② 拼批 + 分 KV 页", "推理引擎", "Continuous Batching · PagedAttention", ORANGE),
        ("③ 构建前向图", "框架", "transformers / 编译后的图", BLUE),
        ("④ 选算子与融合", "编译器", "kernel 已由 Triton / cuBLAS 备好", PURPLE),
        ("⑤ 矩阵乘执行", "算子库 → 硬件", "91% 时间在此；GPU 或 CPU", TEAL),
        ("⑥ 多卡同步", "集合通信 · 网络", "All-Reduce；NVLink / RDMA", ORANGE),
        ("⑦ 采样下一个词", "框架", "温度 / Top-P / 重复惩罚", BLUE),
        ("⑧ 流式吐字", "应用层", "TTFT / TPOT 决定手感", PURPLE),
    ]
    for i, (t1, t2, t3, col) in enumerate(steps):
        row = i // 4; colx = i % 4
        bx = 0.55 + colx * 3.09
        by = 1.50 + row * 1.95
        add_rect(s, bx, by, 2.85, 1.60, fill_color=col)
        add_text(s, bx + 0.10, by + 0.08, 2.65, 0.32, t1, size=12.5, color=WHITE, bold=True)
        add_text(s, bx + 0.10, by + 0.42, 2.65, 0.26, t2, size=9, color=SKY, bold=True)
        add_text(s, bx + 0.10, by + 0.72, 2.65, 0.80, t3, size=9.5, color=PALE, line_spacing=1.15)
        if colx < 3:
            add_text(s, bx + 2.85, by + 0.55, 0.24, 0.5, "→", size=14, color=TEXT_MUTED, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, 11.9, 2.95, 0.9, 0.45, "↓", size=20, color=TEXT_MUTED, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, 0.55, 5.55, 12.23, 0.34, "注：多数请求只走单机路径——第 ⑥ 步只在多卡 / 多机部署时发生；训练则是同一条路的逆向 + 反向传播。", size=11, color=TEXT_MUTED)
    add_rect(s, 0.55, 5.98, 12.23, 0.98, fill_color=NAVY)
    add_text(s, 0.80, 6.06, 11.7, 0.84, "一个请求，八个环节，八层各就各位——这就是「AI 应用背后的东西」的全部骨架。\n下一节：只保留框架和硬件，看看会发生什么。", size=11.2, color=WHITE, bold=True, line_spacing=1.26)
    add_notes(s, "【第11页 · 2.5分钟】全场串线页。跟着一个请求从应用层下去再回到应用层，每一格标注它所在的层。强调第⑥步的「可选」：多数部署单机就够，多卡才需要集合通信和网络。训练是同一条路的逆向——所以懂推理，训练的链路也通了。")

    # ---------------- 12 收尾实验：纯 CPU 跑通
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "10 · 收尾实验", "收尾实验：只保留框架和硬件，能跑吗？", 12)
    add_kpi(s, 0.55, 1.42, 2.9, 1.16, "实验模型", "Qwen2.5-0.5B", "4.94 亿参数 · 24 层 · 词表 15.2 万", BLUE)
    add_kpi(s, 3.65, 1.42, 2.9, 1.16, "生成速度", f"{fp32_tps} tok/s", f"{fp32_ms:.0f} ms / Token（FP32 · 4 线程）", TEAL)
    add_kpi(s, 6.75, 1.42, 2.9, 1.16, "首 Token 延迟", f"{ttft:.0f} ms", "5 个 Token 的提示词", PURPLE)
    add_kpi(s, 9.85, 1.42, 2.9, 1.16, "内存", "常驻 2.3 GB", "权重 1.88 GB · 无 GPU · 无引擎", ORANGE)
    add_rect(s, 0.55, 2.78, 6.60, 3.42, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 2.90, 6.1, 0.30, "实验设定：只有框架 + 硬件", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 0.78, 3.28, 6.15, 2.2, [
        ("环境：", "Ubuntu 24.04 · 4 vCPU（AVX2/FMA）· 15 GB DDR · PyTorch 2.15 CPU（eager，4 线程）"),
        ("关闭的层：", "推理引擎（无 vLLM）、编译器（无 torch.compile）、集合通信与网络（单机）、GPU（无）"),
        ("输入输出：", "「大模型推理的本质是」5 个 Token 进；贪心解码 24 个 Token 出，回答完整通顺。"),
    ], size=11.5, bullet_color=BLUE, space_after=8)
    add_text(s, 0.78, 5.52, 6.1, 0.60, "复现：bash deploy.sh（第 15 页有完整一键脚本，已在全新云主机端到端验证）。", size=10.5, color=TEXT_MUTED)
    add_rect(s, 7.35, 2.78, 5.43, 3.42, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(TERM("04-terminal-min-example.png"), Inches(7.50), Inches(2.94), width=Inches(5.15))
    add_text(s, 7.50, 3.94, 5.15, 0.26, "真实运行日志（按日志渲染的终端样式截图）", size=8.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
    add_bullets(s, 7.58, 4.36, 5.0, 1.7, [
        ("代码就 20 行：", "框架层写法，任何人都会写——重点从来不是「能不能跑」。"),
        ("重点是：", "多慢？慢在哪？每个数字能不能被前面的层解释？"),
    ], size=11.5, bullet_color=ORANGE, space_after=8)
    add_rect(s, 0.55, 6.34, 12.23, 0.62, fill_color=NAVY)
    add_text(s, 0.80, 6.40, 11.7, 0.50, "它依然能跑，回答完整通顺——基础设施决定的是「多快、多便宜」，不是「能不能」。", size=11.5, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "【第12页 · 1.5分钟】收尾实验开场：只保留框架 + 硬件，引擎、编译器、多卡、GPU 全部缺席。KPI 四个数字先摆出来（6.6 tok/s、201 ms、2.3 GB）。强调：能跑，且回答质量正常——基础设施决定的是快与便宜，不是能不能。")

    # ---------------- 13 用全栈知识预判每个数字
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "10 · 收尾实验", "用全栈知识，预判每一个数字", 13)
    add_rect(s, 0.55, 1.42, 6.60, 4.20, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("kv_cache.png"), Inches(0.63), Inches(1.50), width=Inches(6.44))
    add_rect(s, 7.35, 1.42, 5.43, 4.20, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("decode_bytes.png"), Inches(7.28), Inches(1.50), width=Inches(5.42))
    add_rect(s, 0.55, 5.74, 12.23, 1.24, fill_color=NAVY)
    add_text(s, 0.74, 5.80, 11.85, 1.12,
             f"逐层对账：① 硬件层——Decode 算力只用出 {decode_pct:.1f}%，瓶颈在内存墙；② 框架/引擎层——KV Cache 24 KB/Token，关掉 6.84 s → 开启 3.71 s（1.85×）；\n③ 算子库/字节观——权重减半耗时减半：FP32 {fp32_ms:.0f} → BF16 {bf16_ms:.0f} → INT8 {int8_ms:.0f} ms（4.1×）；④ 引擎层的 batching：批量算 8.8 ms = 逐个的 1/17。前面每一层的知识，在这个 CPU 实验里全部应验。",
             size=10.6, color=PALE, line_spacing=1.24)
    add_notes(s, "【第13页 · 2.5分钟】全场收官页。左图 KV Cache（框架/引擎知识），右图字节÷带宽（硬件知识）。底部四条对账：每个实测数字都能被前面某层的知识预判——这就是「懂全栈」的意义：看到数字就知道瓶颈在哪一层。")

    # ---------------- 14 训练视角
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "10 · 收尾实验", "训练视角：为什么大模型必须多卡", 14)
    add_rect(s, 0.55, 1.42, 6.60, 3.42, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("mem_train.png"), Inches(0.62), Inches(1.50), width=Inches(6.46))
    add_rect(s, 0.55, 4.96, 6.60, 1.10, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=1.0)
    add_text(s, 0.74, 5.02, 6.25, 0.98, "同一台机器实测：推理常驻 2.3 GB，训练一步峰值 9.35 GB；梯度检查点：S=512 前向临时内存 1997 → 752 MB（-62%），反向多算 27%。", size=10, color=NAVY, line_spacing=1.22)
    add_rect(s, 7.35, 1.42, 5.43, 4.64, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 7.58, 1.60, 5.0, 4.4, [
        ("训练的账：", "权重 + 梯度 + Adam 状态 = 16 字节/参数；激活值随 batch × 序列长增长。"),
        ("放大：", "0.5B ≈ 7.9 GB；7B = 112 GB；70B = 1.12 TB——单卡（80~192 GB）放不下。"),
        ("于是：", "切到多卡 → 每卡只剩局部信息 → 集合通信 + 高速网络（第 4、5 页）成为刚需。"),
        ("推论：", "推理考察这套栈的效率，训练考察它的规模上限——规模一上去，机房、网络、电力都是基础设施问题。"),
    ], size=11.5, bullet_color=PURPLE, space_after=10)
    add_rect(s, 0.55, 6.18, 12.23, 0.80, fill_color=NAVY)
    add_text(s, 0.80, 6.24, 11.7, 0.68, "推理考察这套技术栈的效率，训练考察它的规模上限——从训练第一天起，基础设施团队就是刚需。", size=11.2, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "【第14页 · 1.5分钟】顺手把训练讲清（一页即可）：16 字节/参数 → 7B 要 112 GB → 必须多卡 → 必须通信。呼应第 4、5 页：网络和集合通信的刚需来自训练，推理侧在超大模型上同样成立。")

    # ---------------- 15 总结 + 一键部署（深蓝收尾）
    s = prs.slides.add_slide(blank); set_bg(s, NAVY)
    add_header(s, "11 · 总结", "总结：八层各一句话", 15, dark=True)
    add_rect(s, 0.55, 1.42, 6.45, 5.56, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_bullets(s, 0.78, 1.58, 6.0, 5.3, [
        ("硬件：", "算力 × 带宽决定一切上限（内存墙）"),
        ("网络：", "NVLink / RDMA / IB——显存的延伸"),
        ("集合通信：", "NCCL / gloo——把 N 张卡装成一张"),
        ("算子库：", "矩阵乘占九成，手工微内核榨硬件"),
        ("编译器：", "LLVM / Triton / TVM——数学变指令"),
        ("框架：", "PyTorch / transformers——负责写出来"),
        ("引擎：", "vLLM / SGLang——负责算得便宜"),
        ("应用：", "AI Native——把模型当组件、栈当基础设施"),
    ], size=11.5, color=WHITE, bullet_color=TEAL, body_color=LIGHT, space_after=9)
    add_rect(s, 7.20, 1.42, 5.58, 2.30, fill_color=NAVY_MID, border_color=BLUE, border_pt=1.5)
    add_text(s, 7.45, 1.54, 5.1, 0.36, "一键部署：带回家自己跑", size=14, color=SKY, bold=True)
    add_mono(s, 7.45, 1.96, 5.10, 1.06, [
        "bash deploy.sh [目录]",
        "  → 装 CPU 版 PyTorch + transformers",
        "  → 跑通最小推理 demo（首次下 1 GB 模型）",
    ], size=9.5, color=PALE, fill_color=RGBColor(0x0B, 0x12, 0x20), border_color=RGBColor(0x33, 0x41, 0x55))
    add_rect(s, 7.20, 3.86, 5.58, 1.30, fill_color=NAVY_MID, border_color=BLUE, border_pt=1.2)
    add_text(s, 7.45, 3.96, 5.1, 0.36, "脚本与资料", size=13, color=SKY, bold=True)
    add_text(s, 7.45, 4.32, 5.1, 0.74, "托管地址：[ 链接待补充 ]\n已在全新云主机（Ubuntu 24.04 · 4 核 15 GB）端到端验证。", size=10.5, color=LIGHT, line_spacing=1.25)
    add_rect(s, 7.20, 5.30, 5.58, 1.68, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_bullets(s, 7.45, 5.44, 5.1, 1.4, [
        ("一句话总结：", "懂全栈不是为了造轮子，而是为了在每一层做对选择。"),
        ("Q&A：", "谢谢，欢迎提问。"),
    ], size=11.5, color=WHITE, bullet_color=TEAL, body_color=LIGHT, space_after=8)
    add_notes(s, "【第15页 · 1.5分钟 + Q&A】收束：八层各一句话，回扣第 2 页的全栈架构图。一键部署脚本带回家，任何 x86_64 Linux 一条命令跑通（已在全新云主机验证）。谢谢，欢迎提问。")

    cp = prs.core_properties
    cp.title = "AI Native 时代：拆开 AI 应用的黑盒"
    cp.subject = "AI 基础设施全栈 30 分钟分享：硬件、网络、集合通信、算子库、编译器、框架、引擎，以纯 CPU 推理实验收尾"
    cp.author = "eaglell"
    cp.last_modified_by = "eaglell"
    cp.keywords = "AI Native, AI 基础设施, GPU, NVLink, RDMA, NCCL, gloo, LLVM, Triton, vLLM, SGLang, ONNX"
    cp.comments = "收尾实测数据来自云服务器纯 CPU 真实运行"
    from datetime import datetime
    now = datetime.now().replace(microsecond=0)
    cp.created, cp.modified, cp.revision = now, now, 1
    prs.save(OUT_PPTX)
    print(f"OK {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    import importlib
    spec = importlib.util.spec_from_file_location("build_ppt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_ppt.py"))
    cpu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cpu)
    cpu.make_charts()
    build()
