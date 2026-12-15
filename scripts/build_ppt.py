#!/usr/bin/env python3
"""Build the share deck from real cloud benchmark data (results.json + results_more.json).

12 pages（沿一次推理的过程组织，沿用旧版视觉模板）:
  1  AI 全栈地图（本实验用到哪几层）
  2  实验总览（环境 / 输入输出 / 结果 / 六步流程）
  3  过程① 分词          6  过程③下 MLP 与 24 层
  4  过程② Embedding      7  过程④ LM Head
  5  过程③上 注意力/KV    8  过程⑤ Softmax
                          9  过程⑥ 采样与自回归循环
 10 为什么慢（时间构成 + 字节账）
 11 延伸：训练内存与集合通信
 12 复现与一键部署
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.expanduser("~/cpu-llm-demo")
D1 = json.load(open(os.path.join(BASE, "results.json")))
D2 = json.load(open(os.path.join(BASE, "results_more.json")))
CHART_DIR = os.path.join(BASE, "charts")
IMG_DIR = os.path.join(BASE, "shots", "terminal_imgs")   # 真实运行日志渲染的终端样式截图
OUT_PPTX = os.path.join(BASE, "LLM_CPU_Inference_30min_Share.pptx")
os.makedirs(CHART_DIR, exist_ok=True)
TOTAL = 12

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(FONT_PATH)
ZH = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["font.sans-serif"] = [ZH, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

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


def style_ax(ax, title):
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=10.4, fontweight="bold", color="#0F172A", pad=9)
    ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.4)
    ax.xaxis.label.set_size(8.6); ax.yaxis.label.set_size(8.6)


def make_charts():
    fs = D1["forward_and_softmax"]
    # 1. layer L2 evolution
    layers = [s["layer"] for s in fs["layer_stats"]]
    l2s = [s["last_token_l2"] for s in fs["layer_stats"]]
    emb_l2 = D1["embedding"]["samples"][-1]["l2_norm"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, "Qwen2.5-0.5B 24 层前向传播：末位 Token 激活范数演化 (实测)")
    xs, ys = [-1] + layers, [emb_l2] + l2s
    ax.plot(xs, ys, color="#2563EB", marker="o", linewidth=2.3, markersize=4.2)
    ax.fill_between(xs, ys, color="#2563EB", alpha=0.10)
    ax.annotate(f"Embedding: {emb_l2:.2f}", xy=(-1, emb_l2), xytext=(1.5, 12), fontsize=8.5, color="#0D9488", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.0))
    ax.annotate(f"第 22 层峰值: {max(l2s):.1f}", xy=(22, l2s[22]), xytext=(10.0, 70), fontsize=8.5, color="#EA580C", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.0))
    ax.set_xlabel("网络深度 (-1 = Embedding, 0~23 = Transformer 层)"); ax.set_ylabel("隐藏状态 L2 范数")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "layer_l2.png"), dpi=220); plt.close()

    # 2. KV cache on/off
    kv, nokv = D1["benchmarks"]["kv_step_times_ms"], D1["benchmarks"]["nokv_step_times_ms"][1:]
    steps = list(range(1, len(kv) + 1))
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, "逐 Token 生成延迟：开启 vs 关闭 KV Cache (云端 4 核 CPU 实测)")
    ax.plot(steps, nokv, color="#EA580C", marker="s", linewidth=2.0, markersize=4.2, label=f"关闭 KV Cache (均值 {D1['benchmarks']['avg_nokv_ms']:.1f} ms/Token)")
    ax.plot(steps, kv, color="#0D9488", marker="o", linewidth=2.3, markersize=4.2, label=f"开启 KV Cache (均值 {D1['benchmarks']['avg_kv_ms']:.1f} ms/Token)")
    ax.fill_between(steps, kv, nokv, color="#EA580C", alpha=0.09)
    ax.set_xlabel("Decode 步数 (新生成第 N 个 Token)"); ax.set_ylabel("单步延迟 (ms)"); ax.set_ylim(0, max(nokv) * 1.18)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "kv_cache.png"), dpi=220); plt.close()

    # 3. top-10 logits / softmax
    top10 = fs["top10"]
    labels = [r["token"] for r in top10]; p10 = [r["prob_t10"] for r in top10]; logits = [r["logit"] for r in top10]
    fig, ax1 = plt.subplots(figsize=(6.3, 3.85), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(labels))
    bars = ax1.bar(x, p10, width=0.58, color="#2563EB", alpha=0.9, label="Softmax 概率 (T=1.0)")
    ax1.set_facecolor("#FFFFFF")
    ax1.set_ylabel("Softmax 概率 (%)", fontsize=8.6, color="#1D4ED8"); ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(p10) * 1.32); ax1.tick_params(labelsize=8.4)
    for b, val in zip(bars, p10):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.4, color="#1E3A8A", fontweight="bold")
    ax2 = ax1.twinx()
    ax2.plot(x, logits, color="#EA580C", marker="D", linewidth=1.9, markersize=4.2, label="原始 Logit")
    ax2.set_ylabel("Logit 原始分数", fontsize=8.6, color="#C2410C"); ax2.set_ylim(13.8, 16.4); ax2.tick_params(labelsize=8.4)
    for s in ("top",):
        ax1.spines[s].set_visible(False); ax2.spines[s].set_visible(False)
    ax1.set_title("输入「大模型推理的本质是」→ 预测下一个 Token 的 Top-10 分布 (实测)", fontsize=10.4, fontweight="bold", color="#0F172A", pad=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    l1, b1 = ax1.get_legend_handles_labels(); l2, b2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, b1 + b2, loc="upper right", fontsize=8, frameon=True, facecolor="white")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "top10.png"), dpi=220); plt.close()

    # 4. temperature
    top6 = top10[:6]
    lbl6 = [r["token"] for r in top6]
    ent = fs["entropy_bits"]
    fig, ax = plt.subplots(figsize=(6.3, 3.85), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, "Temperature 温度对 Softmax 概率分布与信息熵的影响 (实测)")
    x = np.arange(len(lbl6)); w = 0.25
    ax.bar(x - w, [r["prob_t03"] for r in top6], width=w, color="#0D9488", label=f"T=0.3 (熵 {ent['T0.3']} bits)")
    ax.bar(x, [r["prob_t10"] for r in top6], width=w, color="#2563EB", label=f"T=1.0 (熵 {ent['T1.0']} bits)")
    ax.bar(x + w, [r["prob_t15"] for r in top6], width=w, color="#EA580C", label=f"T=1.5 (熵 {ent['T1.5']} bits)")
    for xi, r in zip(x - w, top6):
        if r["prob_t03"] >= 3.0:
            ax.text(xi, r["prob_t03"] + 0.8, f"{r['prob_t03']:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#0F766E", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbl6, fontsize=9.5, fontweight="bold"); ax.set_ylabel("采样概率 (%)"); ax.set_ylim(0, 60)
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "temp.png"), dpi=220); plt.close()

    # 5. inference memory (prefill transient + KV growth)
    pf = D2["mem2"]["infer_prefill"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 3.35), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")
    ss = [p["S"] for p in pf]
    lg = [p["logits_mb"] for p in pf]; kvc = [p["kv_cache_mb"] for p in pf]
    oth = [round(p["transient_peak_mb"] - p["logits_mb"] - p["kv_cache_mb"], 1) for p in pf]
    style_ax(a1, "前向传播的瞬时激活峰值：Prefill 随序列长度增长 (实测 RSS)")
    xx = np.arange(len(ss))
    a1.bar(xx, lg, width=0.5, color="#2563EB", label="输出 Logits [S × 151936 × 4B]")
    a1.bar(xx, kvc, width=0.5, bottom=lg, color="#0D9488", label="KV Cache (保留)")
    a1.bar(xx, oth, width=0.5, bottom=[a + b for a, b in zip(lg, kvc)], color="#F59E0B", label="其他中间张量")
    for i, p in enumerate(pf):
        a1.text(i, p["transient_peak_mb"] + 28, f"峰值 {p['transient_peak_mb']:.0f} MB", ha="center", fontsize=8.6, fontweight="bold", color="#0F172A")
        a1.text(i, lg[i] / 2, f"{lg[i]:.0f} MB", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    a1.set_xticks(xx); a1.set_xticklabels([f"S = {s}" for s in ss], fontweight="bold"); a1.set_ylabel("相对空闲时的内存增量 (MB)"); a1.set_ylim(0, 1520)
    a1.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")
    ctx = [1, 4, 8, 16, 32]
    style_ax(a2, "KV Cache 随上下文长度线性增长 (Qwen2.5-0.5B, GQA)")
    a2.plot(ctx, [c * 24 for c in ctx], color="#2563EB", marker="o", linewidth=2.3, markersize=5, label="FP32：实测 24 KB / Token")
    a2.plot(ctx, [c * 12 for c in ctx], color="#7C3AED", marker="s", linewidth=2.0, markersize=4.5, linestyle="--", label="BF16：12 KB / Token")
    a2.set_xscale("log", base=2); a2.set_xticks(ctx); a2.set_xticklabels([f"{c}K" for c in ctx])
    a2.set_xlabel("上下文长度 (Token 数)"); a2.set_ylabel("单请求 KV Cache (MB)"); a2.set_ylim(0, 880)
    for c, v in zip(ctx, [c * 24 for c in ctx]):
        a2.annotate(f"{v}", (c, v), textcoords="offset points", xytext=(4, 6), fontsize=8.0, color="#1D4ED8", fontweight="bold")
    a2.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "mem_infer.png"), dpi=220); plt.close()

    # 6. training memory stacked bars
    tr, m2 = D2["training"], D2["mem2"]
    W = tr["weight_tensor_mb"]; G = tr["grad_tensor_mb"]; A = tr["adam_state_tensor_mb"]
    base_inf = m2["infer_rss_baseline_mb"]; rt = round(base_inf - W)
    peak_tr = tr["iter2"]["peak_fwd_bwd_mb"]
    act = round(peak_tr - W - G - A - rt)
    fig, ax = plt.subplots(figsize=(7.0, 3.35), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    rows = [("推理 (FP32, no_grad)", [("运行时库", rt, "#94A3B8"), ("权重 W", W, "#2563EB")]),
            ("训练 (FP32 + AdamW, S=128)", [("运行时库", rt, "#94A3B8"), ("权重 W", W, "#2563EB"), ("梯度 ∂L/∂W", G, "#EA580C"),
                                           ("Adam 状态 m, v", A, "#7C3AED"), ("激活值 + 反向临时量", act, "#0D9488")])]
    for i, (name, segs) in enumerate(rows):
        left = 0
        for lab, val, col in segs:
            ax.barh(i, val, left=left, height=0.52, color=col, alpha=0.92, label=lab)
            if val / peak_tr * 100 > 7:
                ax.text(left + val / 2, i, f"{val/1000:.2f}", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
            left += val
        ax.text(left + 120, i, f"{left/1000:.2f} GB", va="center", fontsize=9.6, fontweight="bold", color="#0F172A")
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows], fontsize=9.2, fontweight="bold")
    ax.invert_yaxis(); ax.set_xlim(0, 11000); ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000]); ax.set_xticklabels(["0", "2", "4", "6", "8", "10 GB"])
    style_ax(ax, "同一模型：推理 vs 训练的进程内存 (云端实测峰值 RSS, 单位 GB)")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1"); ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels()
    seen = dict(zip(l, h)); ax.legend(seen.values(), seen.keys(), fontsize=7.6, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "mem_train.png"), dpi=220); plt.close()
    json.dump({"runtime_mb": rt, "act_tmp_mb": act, "peak_train_mb": peak_tr, "base_inf_mb": base_inf}, open(os.path.join(CHART_DIR, "mem_train_nums.json"), "w"))

    # 7. decode time vs weight bytes
    dc = D2["decode"]
    fig, ax = plt.subplots(figsize=(6.5, 3.95), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, "Decode 耗时 ≈ 权重字节数 ÷ 有效带宽 (4 线程, 交错测量中位数)")
    names = ["FP32\n1.88 GB", "BF16\n0.94 GB", "INT8 动态量化\n0.47 GB"]
    ms = [dc["fp32_t4"]["median_ms"], dc["bf16_t4"]["median_ms"], dc["int8_dyn_t4"]["median_ms"]]
    by = [1.885, 0.942, 0.471]
    cols = ["#2563EB", "#3B82F6", "#0D9488"]
    bars = ax.bar(names, ms, width=0.5, color=cols, alpha=0.92)
    for b, m, y in zip(bars, ms, by):
        ax.text(b.get_x() + b.get_width() / 2, m + 4, f"{m:.1f} ms  ({1000/m:.1f} tok/s)\n有效带宽 {y/(m/1000):.1f} GB/s",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.axhline(1885 / 23.5, color="#EA580C", linestyle="--", linewidth=1.3)
    ax.text(2.42, 1885 / 23.5 - 7, "GEMV 微基准上限 23.5 GB/s", ha="right", va="top", fontsize=8.0, color="#C2410C", fontweight="bold")
    ax.set_ylabel("单步 Decode 延迟 (ms)"); ax.set_ylim(0, 205)
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "decode_bytes.png"), dpi=220); plt.close()

    # 8. module-level attribution
    items = D2["module_attribution"]["items"]
    items = [it for it in items if it["pct"] >= 0.5][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, "Decode 单步耗时按模块归属 (Hook 实测, FP32, 4 线程)")
    short = {"MLP 投影 (gate/up/down)": "MLP 投影 gate/up/down", "LM Head 词表投影": "LM Head 词表投影", "注意力 Q/K/V/O 投影": "注意力 Q/K/V/O 投影",
             "注意力核心 (QKᵀ/Softmax/×V + 缓存读写)": "注意力核心 (打分/Softmax/加权)", "RMSNorm ×2/层": "RMSNorm ×2/层",
             "其他 (层调度/残差相加/KV 拼接等)": "其他 (调度/残差/KV 拼接)", "MLP 逐元素 (SiLU 门控/相乘)": "MLP 逐元素 (SiLU 门控)"}
    cols8 = ["#2563EB", "#3B82F6", "#60A5FA", "#0D9488", "#F59E0B", "#94A3B8", "#7C3AED"]
    y = np.arange(len(items))
    bars = ax.barh(y, [it["pct"] for it in items], height=0.6, color=cols8[:len(items)], alpha=0.92)
    ax.set_yticks(y); ax.set_yticklabels([short.get(it["name"], it["name"]) for it in items], fontsize=8.6)
    ax.set_xlabel("占单步 Decode 耗时比例 (%)"); ax.set_xlim(0, 66)
    for b, it in zip(bars, items):
        ax.text(it["pct"] + 0.8, b.get_y() + b.get_height() / 2, f"{it['pct']:.1f}%  ({it['ms']:.1f} ms)", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1"); ax.grid(axis="y", visible=False)
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "module_attr.png"), dpi=220); plt.close()

    # 9. collective communication primitives
    fig, axes = plt.subplots(2, 2, figsize=(5.2, 5.4), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    def draw(ax, title, before, after, note):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10.6); ax.axis("off")
        ax.set_title(title, fontsize=11.4, fontweight="bold", color="#0F172A", pad=4)
        ax.text(0.05, 9.5, note, fontsize=8.5, color="#475569", va="center")
        for row, (vals, y, fill) in enumerate(((before, 6.3, "#DBEAFE"), (after, 2.0, "#A7F3D0"))):
            for i, v in enumerate(vals):
                x = 1.08 + i * 2.12
                ax.add_patch(plt.Rectangle((x, y), 1.8, 1.75, facecolor=fill, edgecolor="#334155", lw=0.9))
                ax.text(x + 0.9, y + 0.875, v, ha="center", va="center", fontsize=9.4, color="#0F172A", fontweight="bold")
            ax.text(0.05, y + 0.875, ["输入", "输出"][row], ha="left", va="center", fontsize=8.4, color="#64748B")
        for i in range(4):
            ax.annotate("", xy=(1.98 + i * 2.12, 3.95), xytext=(1.98 + i * 2.12, 6.1), arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2))
    draw(axes[0][0], "All-Reduce 全规约", ["$a_1$", "$a_2$", "$a_3$", "$a_4$"], ["Σ", "Σ", "Σ", "Σ"], "每张卡都得到总和 Σ = a1+a2+a3+a4")
    draw(axes[0][1], "All-Gather 全收集", ["$a_1$", "$a_2$", "$a_3$", "$a_4$"], ["$a_1a_2$\n$a_3a_4$"] * 4, "每张卡都拿到所有分片，拼成完整数据")
    draw(axes[1][0], "Reduce-Scatter 规约分发", ["$p_1$", "$p_2$", "$p_3$", "$p_4$"], ["$\\Sigma a_1$", "$\\Sigma a_2$", "$\\Sigma a_3$", "$\\Sigma a_4$"], "求和后每张卡只保留属于自己的分片")
    draw(axes[1][1], "All-to-All 全交换", ["$A_i$ $B_i$\n$C_i$ $D_i$"] * 4, ["$A_1A_2$\n$A_3A_4$", "$B_1B_2$\n$B_3B_4$", "$C_1C_2$\n$C_3C_4$", "$D_1D_2$\n$D_3D_4$"], "每张卡发给每张卡一份不同数据 (MoE)")
    plt.tight_layout(h_pad=1.2); plt.savefig(os.path.join(CHART_DIR, "primitives.png"), dpi=220); plt.close()

    # 10. all-reduce time across interconnects
    vol = 2 * 7 / 8 * 14.0
    nets = [("NVLink 4\n~300 GB/s 可用", 300, "#0D9488"), ("200Gb InfiniBand\n25 GB/s", 25, "#2563EB"), ("25Gb 以太网\n3 GB/s", 3, "#F59E0B"), ("10Gb 以太网\n1.25 GB/s", 1.25, "#EA580C")]
    fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, f"同一次梯度 All-Reduce（每卡收发 {vol:.1f} GB）在不同互联上的耗时")
    vals = [vol / b for _, b, _ in nets]
    bars = ax.bar(range(len(nets)), vals, width=0.52, color=[c for _, _, c in nets], alpha=0.92)
    ax.set_yscale("log"); ax.set_ylim(0.03, 80)
    labels = ["0.08 秒", "约 1 秒", "约 8 秒", "约 20 秒"]
    for b, v, lab in zip(bars, vals, labels):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, lab, ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#0F172A")
    ax.set_xticks(range(len(nets))); ax.set_xticklabels([n for n, _, _ in nets], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("耗时 (秒, 对数坐标)")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "comm_time.png"), dpi=220); plt.close()


# ---------------------------------------------------------------- helpers（旧版视觉模板）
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

def add_mono(slide, x, y, w, h, lines, size=10.5, color=TEXT_DARK, fill_color=BG_LIGHT, border_color=BORDER, spacing=1.28):
    """终端风格代码块：ASCII 行用等宽字体，中文行用黑体。"""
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

def add_header(slide, tag, title, page, dark=False):
    add_rect(slide, 0, 0, 13.333, 0.08, fill_color=BLUE, radius=False)
    add_rect(slide, 0.55, 0.28, 2.75, 0.32, fill_color=(RGBColor(0x1E, 0x3A, 0x8A) if dark else BLUE_SOFT))
    add_text(slide, 0.55, 0.28, 2.75, 0.32, tag, size=10.5, color=(SKY if dark else BLUE), bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 0.55, 0.65, 12.0, 0.55, title, size=22, color=(WHITE if dark else TEXT_DARK), bold=True)
    add_rect(slide, 0.55, 1.24, 12.23, 0.02, fill_color=(RGBColor(0x33, 0x41, 0x55) if dark else BORDER), radius=False)
    ft = SLATE if dark else TEXT_MUTED
    add_text(slide, 0.55, 7.08, 9.5, 0.3, "大模型 CPU 推理全链路剖析 · Qwen2.5-0.5B 云端实测（30 分钟技术分享）", size=9.5, color=ft)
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
    P, dc, sy, m2, tr = D2["params"], D2["decode"], D2["system"], D2["mem2"], D2["training"]
    tok, emb, fs, b1 = D1["tokenization"], D1["embedding"], D1["forward_and_softmax"], D1["benchmarks"]
    C = lambda n: os.path.join(CHART_DIR, n)
    TERM = lambda n: os.path.join(IMG_DIR, n)

    fp32_ms = dc["fp32_t4"]["median_ms"]; fp32_tps = dc["fp32_t4"]["tok_s"]
    bf16_ms = dc["bf16_t4"]["median_ms"]; bf16_tps = dc["bf16_t4"]["tok_s"]
    int8_ms = dc["int8_dyn_t4"]["median_ms"]; int8_tps = dc["int8_dyn_t4"]["tok_s"]
    ttft = dc["fp32_t4"]["ttft_median_ms"]
    pf2048 = [p for p in D2["mem_inference"]["prefill"] if p["S"] == 2048][0]
    prefill_gflops = 2 * P["total"] * 2048 / pf2048["time_s"] / 1e9
    prefill_ms_tok = round(pf2048["ms_per_token"], 1)
    decode_gflops = 2 * P["total"] / (fp32_ms / 1000) / 1e9
    ridge = sy["peak_fp32_gemm_t4_gflops"] / sy["gemv256MB_t4_gbps"]

    # ---------------- 1 AI 全栈地图
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "01 · AI 全栈", "AI 全栈地图：这次实验站在哪一层", 1)
    add_text(s, 0.55, 1.32, 12.2, 0.32,
             "大模型系统是分层的：每层都有专门的工程。本实验刻意只用一台普通 CPU 云主机 + PyTorch，把各层逐个对号入座。", size=11.5, color=TEXT_MUTED)
    stack = [
        ("应用", "对话 / Agent / RAG / 代码助手", True, "本篇：终端里跑的对话脚本", BLUE),
        ("推理引擎", "vLLM · SGLang · llama.cpp（Continuous Batching · PagedAttention）", False, "未用，PyTorch 原生推理", TEAL),
        ("框架", "PyTorch · transformers", True, "eager 模式 + model.generate()", ORANGE),
        ("编译器", "torch.compile · Triton · TVM · XLA", False, "未用，算子逐个解释执行", PURPLE),
        ("算子库", "oneDNN · cuBLAS · FlashAttention · CUTLASS", True, "aten::mm 走 oneDNN GEMM", BLUE),
        ("集合通信", "NCCL / HCCL：All-Reduce · All-Gather · All-to-All", False, "单机，无通信", TEAL),
        ("网络", "RDMA（InfiniBand / RoCE）· NVLink", False, "单机，不涉及网络", ORANGE),
        ("硬件", "GPU + HBM · NPU · CPU + DDR", True, "4 vCPU EPYC + DDR，实测约 12 GB/s", PURPLE),
    ]
    y = 1.68
    for name, techs, used, mark, accent in stack:
        add_rect(s, 0.55, y, 12.23, 0.545, fill_color=(BLUE_SOFT if used else WHITE), border_color=BORDER)
        add_rect(s, 0.55, y, 0.07, 0.545, fill_color=accent, radius=False)
        add_text(s, 0.78, y + 0.03, 1.55, 0.48, name, size=12, color=TEXT_DARK, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, 2.42, y + 0.03, 6.7, 0.48, techs, size=11.5, color=TEXT_DARK, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, 9.25, y + 0.03, 3.4, 0.48, mark, size=10.5, color=(BLUE if used else TEXT_MUTED), bold=used, valign=MSO_ANCHOR.MIDDLE)
        y += 0.62
    add_rect(s, 0.55, 6.62, 12.23, 0.40, fill_color=NAVY)
    add_text(s, 0.80, 6.66, 11.7, 0.32,
             "回看这张图：单步 Decode 91% 的 CPU 时间花在「算子库」一层的矩阵乘上；没用到的那几层，正是后面每个优化方向所在的位置。",
             size=11, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "【第1页 · 2分钟】先给一张地图，后面所有内容都能挂上去。本实验只用最底层的 CPU+DDR、算子库里的 oneDNN、PyTorch/transformers 框架和最上层的脚本；推理引擎、编译器、集合通信、RDMA 全部缺席——这不是缺陷，而是刻意把变量减到最少，看清一个 Token 到底怎么算出来的。")

    # ---------------- 2 实验总览
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "02 · 实验总览", "环境、输入输出，与从输入到输出的六步", 2)
    add_kpi(s, 0.55, 1.42, 2.9, 1.16, "测试模型", "Qwen2.5-0.5B", "4.94 亿参数 · 24 层 · hidden 896", BLUE)
    add_kpi(s, 3.65, 1.42, 2.9, 1.16, "云主机环境", "4 核 EPYC", "15 GB DDR · AVX2/FMA · eager", TEAL)
    add_kpi(s, 6.75, 1.42, 2.9, 1.16, "FP32 实测速度", f"{fp32_tps} tok/s", f"每 Token {fp32_ms:.0f} ms · 首 Token {ttft:.0f} ms", PURPLE)
    add_kpi(s, 9.85, 1.42, 2.9, 1.16, "内存与算子", "常驻 2.3 GB", "权重 1.88 GB · 单步 91% 是矩阵乘", ORANGE)
    add_rect(s, 0.55, 2.78, 6.60, 2.62, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 2.90, 6.1, 0.32, "背景、环境与模型", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 0.78, 3.30, 6.15, 2.0, [
        ("背景：", "不看公式推导。把生成一个词的全过程拆开，每一步测出真实耗时和内存。"),
        ("环境：", "AMD EPYC 7K62 · 4 vCPU（AVX2/FMA）· 15 GB DDR · Ubuntu 24.04 · PyTorch 2.15.0+cpu（eager，4 线程）"),
        ("模型：", "Qwen2.5-0.5B-Instruct：GQA（14 Query / 2 KV 头）· SwiGLU 中间维 4864 · 词表 151,936"),
    ], size=11.5, space_after=8)
    add_rect(s, 7.35, 2.78, 5.43, 2.62, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(TERM("01-terminal-trace.png"), Inches(8.18), Inches(2.86), width=Inches(3.78))
    add_text(s, 7.50, 5.06, 5.15, 0.28, "真实运行日志（按日志渲染的终端样式截图）", size=8.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
    add_rect(s, 0.55, 5.52, 12.23, 1.50, fill_color=NAVY)
    add_text(s, 0.80, 5.60, 11.7, 0.28,
             f"输入「大模型推理的本质是」→ 5 个 Token；输出 {b1['n_gen']} 个 Token（贪心解码）· 首 Token {ttft:.0f} ms · 之后每 Token {fp32_ms:.0f} ms",
             size=10.5, color=SKY, bold=True)
    steps = [("① 分词", "9 个字 → 5 个 Token", BLUE), ("② Embedding", "[1,5] → [1,5,896]", TEAL), ("③ 24 层前向", "注意力 + MLP", BLUE),
             ("④ LM Head", "[1,896] → [1,151936]", PURPLE), ("⑤ Softmax", "15 万个分数 → 概率", ORANGE), ("⑥ 采样·循环", "选词，拼回输入", TEAL)]
    bx = 0.78
    for i, (t1, t2, col) in enumerate(steps):
        add_rect(s, bx, 5.94, 1.72, 0.98, fill_color=col)
        add_text(s, bx + 0.06, 6.02, 1.60, 0.34, t1, size=11.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, bx + 0.06, 6.40, 1.60, 0.44, t2, size=9, color=PALE, align=PP_ALIGN.CENTER, line_spacing=1.1)
        if i < len(steps) - 1:
            add_text(s, bx + 1.72, 6.20, 0.26, 0.4, "→", size=15, color=SKY, bold=True, align=PP_ALIGN.CENTER)
        bx += 1.98
    add_notes(s, f"【第2页 · 2分钟】交代三件事：在哪跑（4 核 CPU、15 GB、PyTorch eager）、进出是什么（5 个 Token 进，24 个 Token 出，{fp32_tps:.1f} tok/s）、以及六步流程图——这就是后面每页的目录。右上是真实运行日志。生成 24 个词 = 1 次 Prefill + 23 步 Decode 的循环，第 3 页起逐步展开。")

    # ---------------- 3 过程① 分词
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "03 · 过程 ①", "分词：文本怎么变成整数 ID", 3)
    add_rect(s, 0.55, 1.45, 7.10, 5.42, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.80, 1.62, 6.6, 0.40, f"真实 BPE 分词：「{tok['prompt']}」→ {tok['seq_len']} 个 Token", size=13.5, color=TEXT_DARK, bold=True)
    tcols = [BLUE, TEAL, PURPLE, ORANGE, BLUE]
    for i, (tstr, tid) in enumerate(zip(tok["tokens"], tok["token_ids"])):
        tx = 0.85 + i * 1.33
        add_rect(s, tx, 2.15, 1.20, 1.30, fill_color=BG_LIGHT, border_color=tcols[i], border_pt=1.8)
        add_text(s, tx, 2.22, 1.20, 0.25, f"pos = {i}", size=9.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
        add_text(s, tx, 2.48, 1.20, 0.42, f"「{tstr}」", size=15, color=tcols[i], bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_rect(s, tx + 0.10, 2.97, 1.00, 0.32, fill_color=tcols[i])
        add_text(s, tx + 0.10, 2.97, 1.00, 0.32, str(tid), size=10.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s, 0.85, 3.68, 6.50, 0.72, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_text(s, 1.00, 3.75, 6.2, 0.60, "送入模型的 Tensor：[1, 5]，int64（离散编号，本身没有语义距离含义）\n这一步只是字符串处理和查表，相对前向传播耗时可以忽略", size=11.5, color=NAVY, line_spacing=1.3)
    add_bullets(s, 0.85, 4.60, 6.5, 2.1, [
        ("Byte-level BPE：", "高频组合并成整 Token（「的本质」是一个）；生僻字按 UTF-8 字节兜底，不会出现未知词。"),
        ("ID 没有语义：", "26288 和 104949 的大小关系不代表词义远近，ID 只是查表的页码——所以下一步必须做 Embedding。"),
        ("词表大小的权衡：", "151,936 个 Token 覆盖中英与代码，压缩率高，但 Embedding / LM Head 也跟着变大（第 4、7 页可见代价）。"),
    ], size=12, space_after=9)
    add_rect(s, 7.90, 1.45, 4.88, 5.42, fill_color=WHITE, border_color=BORDER)
    add_rect(s, 7.90, 1.45, 4.88, 0.50, fill_color=NAVY, radius=False)
    add_text(s, 8.10, 1.51, 4.5, 0.38, "对话模板：Instruct 模型真正吃进的输入", size=13.5, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_mono(s, 8.12, 2.12, 4.45, 1.05, [
        "<|im_start|>user",
        "用一句话解释什么是大模型推理<|im_end|>",
        "<|im_start|>assistant",
    ], size=10.5, color=NAVY, fill_color=BG_LIGHT, border_color=BORDER)
    add_bullets(s, 8.12, 3.35, 4.45, 3.4, [
        ("模板的代价：", "1 句话从裸文本变成 36 个输入 Token（实测）；角色标记、结束符都算 Token。"),
        ("不套模板会怎样：", "模型按纯文本续写，输出像网页语料拼接——Instruct 模型必须配模板用。"),
        ("Token 是计量单位：", "API 计费、32K 上下文上限都按 Token 数算，不按字数。"),
    ], size=12, space_after=10)
    add_notes(s, "【第3页 · 1.5分钟】分词是把字符串变成模型能处理的整数序列。重点两件事：BPE 的合并规则（「的本质」一个 Token）和对话模板——同一个模型，套不套模板输出风格完全不同，Instruct 模型必须套模板。")

    # ---------------- 4 过程② Embedding
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "04 · 过程 ②", "Embedding：从 ID 到 896 维语义向量", 4)
    add_rect(s, 0.55, 1.42, 12.23, 1.02, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=1.2)
    add_text(s, 0.80, 1.50, 11.7, 0.88,
             "按 ID 从查表矩阵 W_emb ∈ R^(151,936 × 896) 里取出对应的一行：[1, 5] → [1, 5, 896]，没有任何乘法。\n"
             f"这张表 {emb['weight_mb_fp32']:.0f} MB（FP32）、{P['embedding']/1e8:.2f} 亿参数，占整个 0.5B 模型 {P['embedding_pct']:.1f}% —— 小模型里词表才是大户。",
             size=12.5, color=NAVY, line_spacing=1.32)
    rows = [[f"pos {e['pos']}", f"「{e['token']}」", str(e["token_id"]), "[" + ", ".join(f"{v:+.4f}" for v in e["first6"]) + ", …]", f"‖v‖₂={e['l2_norm']:.4f}"] for e in emb["samples"]]
    t = s.shapes.add_table(6, 5, Inches(0.55), Inches(2.62), Inches(12.23), Inches(2.35)).table
    style_table(t, [0.95, 1.35, 1.35, 6.20, 2.35], ["位置", "Token", "Token ID", "查表得到的 896 维向量：前 6 维实测值", "L2 范数"], rows, font_size=11)
    cards = [("为什么不用 One-Hot？", "15 万维稀疏向量任意两词正交、无法表达相似度；稠密 896 维向量让「推理」和「逻辑」在空间中距离更近。", BLUE),
             ("和 LM Head 是同一张表", "tie_word_embeddings=True，实测两张矩阵 data_ptr 相同——省下 519 MB，输出层复用输入层的表。", TEAL),
             ("位置信息不在这里加", "GPT-2 在入口加位置向量；Qwen2.5 / Llama 用 RoPE 在每层注意力里旋转注入（第 5 页）。", PURPLE)]
    for i, (ct, cd, cc) in enumerate(cards):
        cx = 0.55 + i * 4.13
        add_rect(s, cx, 5.16, 3.94, 1.70, fill_color=WHITE, border_color=BORDER)
        add_rect(s, cx, 5.16, 3.94, 0.07, fill_color=cc, radius=False)
        add_text(s, cx + 0.16, 5.30, 3.62, 0.30, ct, size=12, color=cc, bold=True)
        add_text(s, cx + 0.16, 5.64, 3.62, 1.12, cd, size=11, color=TEXT_MUTED, line_spacing=1.24)
    add_notes(s, "【第4页 · 1.5分钟】Embedding 就是查表：ID 是行号，取出来的 896 维向量才是模型的「词义」。表格里是云服务器上真实打印出来的权重数值。顺带说清两件事：和 LM Head 权重共享（省一份 519 MB）、位置信息不在这一步加。")

    # ---------------- 5 过程③上 注意力
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "05 · 过程 ③ 上", "注意力：回头看不重要，重要的是只准看过去", 5)
    add_rect(s, 0.55, 1.42, 6.60, 4.10, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("kv_cache.png"), Inches(0.63), Inches(1.50), width=Inches(6.44))
    add_rect(s, 0.55, 5.64, 6.60, 1.24, fill_color=ORNG_SOFT, border_color=ORANGE, border_pt=1.0)
    add_text(s, 0.76, 5.71, 6.2, 1.12,
             f"云端实测（生成 24 个 Token）：\n• 关闭 KV Cache：每步重算整段序列，单步从 193 ms 涨到 370 ms，共 {b1['total_nokv_s']} s\n• 开启 KV Cache：单步稳定在约 {b1['avg_kv_ms']:.0f} ms，共 {b1['total_kv_s']} s，快 {b1['kv_speedup']}×；序列越长差距越大",
             size=10.4, color=NAVY, line_spacing=1.26)
    add_rect(s, 7.35, 1.42, 5.43, 5.46, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.58, 1.56, 5.0, 0.32, "这一步的三个关键词", size=13.5, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.58, 2.02, 5.0, 4.8, [
        ("每层结构（×24）：", "RMSNorm → Q/K/V 投影 + RoPE → 注意力 → 残差 → RMSNorm → MLP → 残差。"),
        ("GQA 分组查询：", "14 个 Query 头共享 2 个 KV 头，KV Cache 体积和读取量直接缩小 7 倍——Qwen2.5 能塞进小内存的关键设计。"),
        ("RoPE 旋转位置编码：", "把 Q、K 每两维按位置旋转，打分只依赖相对距离；因果掩码保证位置 t 只能看 ≤ t 的词。"),
        ("KV Cache 实测：", "每 Token 2×24 层×2 头×64 维×4 B = 24 KB；32K 上下文单请求 768 MB——长文本和并发的内存大头。"),
        ("这一步不贵：", "注意力核心（打分/Softmax/加权）只占单步 7.1%，四个投影 9.8%——大头在投影（第 10 页拆账）。"),
    ], size=11.5, bullet_color=TEAL, space_after=10)
    add_notes(s, "【第5页 · 2.5分钟】注意力机制的三个关键词：GQA（省 KV）、RoPE（相对位置）、因果掩码（只看过去）。左图是 KV Cache 开关的实测对比——「用内存换计算」最直白的证据，24 KB/Token 这个数后面还要反复用到。")

    # ---------------- 6 过程③下 MLP 与 24 层
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "06 · 过程 ③ 下", "MLP：参数和耗时的真正大头", 6)
    add_rect(s, 0.55, 1.42, 6.60, 4.10, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("layer_l2.png"), Inches(0.63), Inches(1.50), width=Inches(6.44))
    add_rect(s, 0.55, 5.64, 6.60, 1.24, fill_color=PURP_SOFT, border_color=PURPLE, border_pt=1.0)
    add_text(s, 0.76, 5.71, 6.2, 1.12,
             "SwiGLU：down( SiLU(gate(x)) ⊙ up(x) )，896 → 4864 → 896\n残差流一路膨胀：末位 Token 的范数 0.40 → 79.3（第 22 层）——每层入口的 RMSNorm 把它拉回稳定尺度",
             size=10.6, color=NAVY, line_spacing=1.28)
    add_rect(s, 7.35, 1.42, 5.43, 5.46, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.58, 1.56, 5.0, 0.32, "参数与耗时的归属", size=13.5, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.58, 2.02, 5.0, 4.8, [
        ("参数在哪：", "注意力一层只有 184 万参数，MLP 有 1307 万（占单层 87.7%）。24 层 MLP 合计 3.1 亿参数——知识主要存在 MLP 里。"),
        ("耗时也在哪：", "MLP 三个投影占单步 Decode 54.2%（85.9 / 158.5 ms），是注意力投影的 5.5 倍。"),
        ("Prefill vs Decode：", "同样算一个 Token：批量 Prefill 每个只要 8.8 ms，逐个 Decode 要 152 ms，差 17 倍。前者是矩阵×矩阵（GEMM），后者是向量×矩阵（GEMV）。"),
        ("Prefill 吃满算力：", f"S=2048 的 Prompt 一次算完 18 s，折合 {prefill_gflops:.0f} GFLOP/s，达到实测峰值（{sy['peak_fp32_gemm_t4_gflops']:.0f}）的 84%——CPU 并不弱，是 Decode 用不上它。"),
    ], size=11.5, bullet_color=PURPLE, space_after=12)
    add_notes(s, "【第6页 · 2分钟】MLP 是参数大户也是耗时大户。左图的范数演化解释了为什么每层前要 RMSNorm。右下两个数字（8.8 ms vs 152 ms）是全书最关键的伏笔：同样的数学，批量算和逐个算差 17 倍，后面所有优化讨论都从这里出发。")

    # ---------------- 7 过程④ LM Head
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "07 · 过程 ④", "LM Head：896 维向量对 15 万个词打分", 7)
    add_rect(s, 0.55, 1.42, 6.55, 4.10, fill_color=WHITE, border_color=BORDER)
    add_rect(s, 0.78, 1.62, 6.10, 0.72, fill_color=PURP_SOFT, border_color=PURPLE, border_pt=1.0)
    add_text(s, 0.92, 1.68, 5.85, 0.60, "z = RMSNorm(h₂₃) · W_vocabᵀ　　[1, 896] × [896, 151,936] → Logits\n对词表里每个词打一个分，共 151,936 个", size=10.8, color=NAVY, bold=True, line_spacing=1.3)
    add_bullets(s, 0.78, 2.55, 6.1, 2.9, [
        ("和输入 Embedding 是同一张表：", "输入时查行、输出时乘转置——一张 519 MB 的矩阵用两次。"),
        ("它不便宜：", "一次投影 = 1.36 亿次乘加、完整读一遍 519 MB 权重。实测 35.5 ms，占单步 Decode 的 22.4%，仅次于 MLP。"),
        ("输出还不是概率：", "Logits 可正可负、不归一（范围 [-11.78, 15.81]），要变成「每个词的可能性」得经过 Softmax（下一页）。"),
    ], size=12, bullet_color=PURPLE, space_after=10)
    add_text(s, 0.78, 5.72, 6.1, 1.1,
             "词表大小直接决定这一步的成本：151,936 × 896 × 4 B = 519 MB，每生成一个词都要完整读一遍。\n工程上可以只对候选子集打分或对词表量化（本实验未做，PyTorch 原生实现对全词表计算）。",
             size=10.5, color=TEXT_MUTED, line_spacing=1.24)
    add_rect(s, 7.35, 1.42, 5.43, 5.46, fill_color=WHITE, border_color=BORDER)
    add_rect(s, 7.35, 1.42, 5.43, 0.50, fill_color=NAVY, radius=False)
    add_text(s, 7.55, 1.48, 5.0, 0.38, "这一步的真实输出（Top-5 Logits）", size=13.5, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    top5 = fs["top10"][:5]
    add_mono(s, 7.58, 2.10, 4.97, 1.95,
             ["Logits 范围 [-11.78, 15.81]"] + [f"#{r['rank']}  {r['token']!s:<6} {r['logit']:.3f}" for r in top5] + ["…（共 151,936 个分数）"],
             size=11, color=NAVY, fill_color=BG_LIGHT, border_color=BORDER)
    add_bullets(s, 7.58, 4.25, 4.97, 2.5, [
        ("前两名只差 0.21：", "「基于」15.806 vs「将」15.593——模型对下一个词远谈不上确定。"),
        ("为什么要 15 万个都算：", "不知道下一个词是谁之前，每个词都可能入选；采样策略（第 9 页）就是在这个全量分布上做截断。"),
    ], size=12, space_after=10)
    add_notes(s, "【第7页 · 1.5分钟】LM Head 常被忽略，但它占单步 22%。强调两点：它和输入 Embedding 是同一张矩阵；它的输出是 15 万个原始分数，不是概率。前两名分差只有 0.21，为下一页「为什么需要采样策略」做铺垫。")

    # ---------------- 8 过程⑤ Softmax
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "08 · 过程 ⑤", "Softmax：把分数变成概率分布", 8)
    add_rect(s, 0.55, 1.42, 6.55, 4.10, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("top10.png"), Inches(0.63), Inches(1.50), width=Inches(6.39))
    add_rect(s, 0.55, 5.64, 6.55, 1.24, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_text(s, 0.76, 5.71, 6.15, 1.10,
             "实测解读：Top-1「基于」只有 6.69%，Top-2「将」5.41%，前 10 名合计 32.78%。\n剩下约 67% 的概率散在长尾里——模型并没有「确定」下一个词，所以需要采样策略。",
             size=10.6, color=NAVY, line_spacing=1.26)
    add_rect(s, 7.35, 1.42, 5.43, 2.44, fill_color=WHITE, border_color=BORDER)
    add_bullets(s, 7.58, 1.58, 5.0, 2.2, [
        ("数值稳定版：", "先减最大值再 exp——Logit 超过 11 就会溢出成 inf；减 z_max 后结果数学上完全等价。"),
        ("Softmax 做两件事：", "① 保序且总和为 1，变成合法概率；② 指数放大差距，让高分候选快速拉开。"),
        ("温度 T：", "用 z / T 缩放再 Softmax：T=0.3 时「基于」从 6.69% 涨到 50.51%，熵从 8.30 降到 2.20 bits。"),
    ], size=11.5, bullet_color=BLUE, space_after=8)
    add_rect(s, 7.35, 3.98, 5.43, 2.90, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("temp.png"), Inches(7.83), Inches(4.10), width=Inches(4.50))
    add_text(s, 7.50, 6.62, 5.15, 0.26, "温度只改变分布的「尖锐程度」，不改变排名", size=9, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
    add_notes(s, "【第8页 · 2分钟】Softmax 把 15 万个分数变成概率分布。左图重点：Top-1 才 6.69%，模型远不「确定」——所以才有下一页的采样策略。右图温度的作用：T 越低分布越尖，T→0 就退化成贪心。减最大值是工程细节但必讲，FP16 下 z>11 就溢出。")

    # ---------------- 9 过程⑥ 采样与循环
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "09 · 过程 ⑥", "采样与自回归循环：选一个词，再从头来过", 9)
    add_rect(s, 0.55, 1.40, 12.23, 0.60, fill_color=NAVY)
    add_text(s, 0.75, 1.46, 11.8, 0.48, "HuggingFace 的真实执行顺序：Logits → 重复惩罚 → ÷ 温度 → Top-K 截断 → Top-P 截断 → Softmax → 按概率抽样",
             size=11.3, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s, 0.55, 2.14, 6.55, 4.74, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 2.24, 6.1, 0.30, "同一提示词、五组超参数的真实输出（每组只采 1 次，看趋势不下结论）", size=11, color=TEXT_MUTED)
    hp_labels = {
        "Greedy (贪心解码)": "Greedy（贪心）",
        "低温采样 (T=0.2, top_p=0.9)": "低温 T=0.2 · top_p=0.9",
        "均衡采样 (T=0.8, top_k=50, top_p=0.9)": "均衡 T=0.8 · top_k=50",
        "高温发散 (T=1.5, top_k=50)": "高温 T=1.5 · top_k=50",
        "重复惩罚 (T=0.8, rep_penalty=1.3)": "重复惩罚 1.3",
    }
    hp_y = 2.62
    for i, item in enumerate(D1["hyperparameters"]):
        ry = hp_y
        add_rect(s, 0.72, ry, 6.20, 0.70, fill_color=(ROW_ALT if i % 2 == 1 else WHITE), radius=False)
        add_text(s, 0.84, ry + 0.04, 2.6, 0.30, hp_labels.get(item["name"], item["name"]), size=10, color=NAVY, bold=True)
        out = item["output"].replace("大模型推理的本质是", "")
        add_text(s, 0.84, ry + 0.34, 6.0, 0.32, out[:34] + ("…" if len(out) > 34 else ""), size=9.5, color=TEXT_MUTED)
        hp_y += 0.74
    add_text(s, 0.78, 6.42, 6.1, 0.40, "温度越高越发散（T=1.5 开始跑偏）；重复惩罚能治复读；代码 / 数学建议低温。", size=10, color=TEXT_MUTED)
    add_rect(s, 7.32, 2.14, 5.46, 4.74, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.55, 2.26, 5.0, 0.32, "自回归循环：每吐一个词，都要走完前面五步", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.55, 2.70, 5.0, 4.1, [
        ("循环：", "选出「基于」，拼回输入末尾，回到第 ① 步再算。生成 24 个词 = 1 次 Prefill + 23 步 Decode。"),
        ("两种负载：", "Prefill 一次算完整段 Prompt（GEMM，吃算力，84% 峰值利用率）；Decode 每步只算 1 个词（GEMV，吃内存带宽）。"),
        ("KV Cache 的作用：", "让 Decode 每步稳定在 152 ms，不随上下文变长而变慢（第 5 页实测 1.85×）。"),
        ("采样的自由度：", "6.69% 的 Top-1 意味着同一句话每次生成可能不同——温度、Top-K、Top-P 就是在这个分布上调节「发散 vs 稳定」。"),
    ], size=11.5, bullet_color=ORANGE, space_after=11)
    add_notes(s, "【第9页 · 2分钟】采样策略本身不贵，贵的是它前面的五步——所以引擎要靠批处理摊成本。左边五组输出说明超参数的真实影响；右边点出主旨：Decode 是逐词循环，每步只算一个词，这个「逐个」就是慢的根源。")

    # ---------------- 10 为什么慢
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "10 · 性能", "为什么慢：一步 Decode 的时间与字节账", 10)
    add_rect(s, 0.55, 1.42, 6.45, 4.20, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("module_attr.png"), Inches(0.62), Inches(1.50), width=Inches(6.31))
    add_rect(s, 7.20, 1.42, 5.58, 4.20, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("decode_bytes.png"), Inches(7.28), Inches(1.50), width=Inches(5.42))
    add_rect(s, 0.55, 5.74, 6.45, 1.24, fill_color=NAVY)
    add_text(s, 0.74, 5.80, 6.07, 1.12,
             f"两个实测证据：\n① 换精度只减字节：FP32→BF16→INT8 权重减半再减半，耗时 {fp32_ms:.0f}→{bf16_ms:.0f}→{int8_ms:.0f} ms 几乎等比（{fp32_tps:.1f}→{bf16_tps:.1f}→{int8_tps:.1f} tok/s）\n② 加线程没用：FP32 1/2/4 线程 = {dc['fp32_t1']['median_ms']:.0f}/{dc['fp32_t2']['median_ms']:.0f}/{fp32_ms:.0f} ms；GEMV 带宽 {sy['gemv256MB_t1_gbps']}/{sy['gemv256MB_t2_gbps']}/{sy['gemv256MB_t4_gbps']} GB/s 同样持平",
             size=9.8, color=PALE, line_spacing=1.2)
    add_rect(s, 7.20, 5.74, 5.58, 1.24, fill_color=WHITE, border_color=ORANGE, border_pt=1.2)
    add_text(s, 7.38, 5.80, 5.22, 1.12,
             f"③ 算力大量闲置：Decode 只跑出 {decode_gflops:.1f} GFLOP/s，是实测峰值 {sy['peak_fp32_gemm_t4_gflops']:.0f} 的 {decode_gflops/sy['peak_fp32_gemm_t4_gflops']*100:.1f}%\nRoofline：算术强度 0.5 FLOP/B ≪ 平衡点 {ridge:.1f} → 访存受限\n一句话：Decode 耗时 ≈ 权重字节数 ÷ 12 GB/s",
             size=9.8, color=NAVY, line_spacing=1.2)
    add_notes(s, f"【第10页 · 2.5分钟】把前面六步合起来算总账：单步 {D2['module_attribution']['total_ms_per_step']:.0f} ms 里 91% 是矩阵乘，矩阵乘的耗时又几乎等于读权重的时间。三条证据指向同一个结论：Decode 是带宽瓶颈。第 1 页地图上没用到的层——量化好的引擎内核、批处理、专用指令集——全部对应这里的空间。")

    # ---------------- 11 延伸：训练内存与集合通信
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "11 · 延伸", "训练要多 4 倍内存，多卡必须通信", 11)
    add_rect(s, 0.55, 1.40, 12.23, 1.14, fill_color=ORNG_SOFT, border_color=ORANGE, border_pt=1.2)
    add_text(s, 0.74, 1.46, 11.85, 1.04,
             "推理只放权重；训练还要同时放梯度 + Adam 一阶/二阶矩：模型状态 = 16 字节/参数，0.5B ≈ 7.9 GB、7B = 112 GB、70B = 1.12 TB —— 单卡放不下，只能切到多卡。\n每张卡只剩「局部信息」，必须靠集合通信把模型拼回来。切法与通信一一对应：数据并行 → All-Reduce · 张量并行 → 层内 All-Reduce · 流水并行 → P2P · ZeRO/FSDP → All-Gather + Reduce-Scatter · 专家并行 → All-to-All",
             size=10.8, color=NAVY, line_spacing=1.26)
    add_rect(s, 0.55, 2.66, 6.60, 3.30, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("mem_train.png"), Inches(0.62), Inches(2.74), width=Inches(6.46))
    add_rect(s, 0.55, 6.08, 6.60, 0.90, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=1.0)
    add_text(s, 0.74, 6.14, 6.25, 0.80,
             f"同一台机器实测：推理常驻 2.3 GB，训练一步峰值 {tr['iter2']['peak_fwd_bwd_mb']/1000:.2f} GB；梯度检查点：S=512 前向临时内存 1997 → 752 MB（-62%），反向多算 27%",
             size=10, color=NAVY, line_spacing=1.22)
    add_rect(s, 7.35, 2.66, 5.43, 3.30, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("comm_time.png"), Inches(7.43), Inches(2.74), width=Inches(5.28))
    add_rect(s, 7.35, 6.08, 5.43, 0.90, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.52, 6.14, 5.10, 0.80,
             "7B 梯度同步（BF16 14 GB，8 卡 Ring All-Reduce）：NVLink 0.08 s / 200G IB 约 1 s / 25G 以太网约 8 s（理论下限）",
             size=10, color=TEXT_MUTED, line_spacing=1.22)
    add_notes(s, "【第11页 · 2分钟】一页收束两件事：为什么训练比推理吃内存（16 字节/参数，本机实测 2.3 → 9.35 GB），以及放不下之后为什么需要集合通信（每卡只剩局部信息）。通信量的账：7B 模型一次梯度同步在普通以太网上要 8 秒，比算一步还久——这就是 NVLink / IB / NCCL 存在的理由。")

    # ---------------- 12 复现与一键部署（深色收尾页）
    s = prs.slides.add_slide(blank); set_bg(s, NAVY)
    add_header(s, "12 · 复现与部署", "自己跑一遍：环境、脚本与一键部署", 12, dark=True)
    add_rect(s, 0.55, 1.42, 6.45, 2.06, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_text(s, 0.78, 1.52, 6.0, 0.30, "环境准备（任何 x86_64 Linux，4 核 / 15 GB 内存即可）", size=12, color=SKY, bold=True)
    add_mono(s, 0.78, 1.88, 6.0, 1.48, [
        "python3 -m venv venv && source venv/bin/activate",
        "pip install torch --index-url https://download.pytorch.org/whl/cpu",
        "pip install transformers",
        "export HF_ENDPOINT=https://hf-mirror.com   # 模型约 1 GB，可选",
        "python scripts/trace_cpu_inference.py      # 第 3~9 页的全部数据",
    ], size=10, color=PALE, fill_color=RGBColor(0x0B, 0x12, 0x20), border_color=RGBColor(0x33, 0x41, 0x55))
    add_rect(s, 0.55, 3.62, 6.45, 3.34, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_text(s, 0.78, 3.72, 6.0, 0.30, "脚本与产物（按顺序运行）", size=12, color=SKY, bold=True)
    add_bullets(s, 0.78, 4.10, 6.0, 2.8, [
        ("trace_cpu_inference.py：", "results.json —— 分词、Top-10、KV Cache、超参数、算子画像"),
        ("bench_more.py：", "线程 / 精度 / INT8、模块级耗时、推理内存、带宽与峰值算力"),
        ("bench_training.py · bench_mem2.py：", "训练内存、激活值统计、梯度检查点对比"),
        ("build_ppt.py：", "charts/ 全部图表 + 本 PPT"),
        ("data/*.json：", "所有原始测量数据，文中数字 100% 可追溯"),
    ], size=11, color=WHITE, bullet_color=TEAL, body_color=LIGHT, space_after=8)
    add_rect(s, 7.20, 1.42, 5.58, 1.90, fill_color=NAVY_MID, border_color=BLUE, border_pt=1.5)
    add_text(s, 7.45, 1.56, 5.1, 0.45, "一键部署", size=17, color=SKY, bold=True)
    add_text(s, 7.45, 2.10, 5.1, 0.45, "[ 链接待补充 ]", size=15, color=WHITE, bold=True)
    add_text(s, 7.45, 2.62, 5.1, 0.60, "脚本已就绪（scripts/ 五个脚本按顺序运行），公开托管后把真实地址替换到这里。", size=10, color=SLATE, line_spacing=1.2)
    add_rect(s, 7.20, 3.46, 5.58, 3.50, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_bullets(s, 7.45, 3.62, 5.1, 3.2, [
        ("一台机器够吗：", "够了。本篇全部数据来自一台 4 vCPU / 15 GB 的普通云主机，没有 GPU。"),
        ("测量方法：", "多种配置交错轮换取中位数；进程内存读 /proc/self/status；激活值用 saved_tensors_hooks 精确统计。"),
        ("完整解读：", "README.md 按同样顺序展开，每个数字都能追溯到 data/ 里的字段。谢谢，欢迎提问。"),
    ], size=11.5, color=WHITE, bullet_color=TEAL, body_color=LIGHT, space_after=11)
    add_notes(s, "【第12页 · 1分钟】收尾：所有内容都可复现。五个脚本按顺序跑，data/ 里是原始 JSON，README 有完整解读。一键部署地址公开托管后补上。谢谢，欢迎提问。")

    cp = prs.core_properties
    cp.title = "纯 CPU 跑大模型：一个 Token 的诞生"
    cp.subject = "Qwen2.5-0.5B 在云服务器纯 CPU 上的推理过程实测，延伸到性能、训练内存与集合通信"
    cp.author = "eaglell"
    cp.last_modified_by = "eaglell"
    cp.keywords = "LLM, CPU 推理, 分词, Embedding, KV Cache, Softmax, 采样, 内存带宽"
    cp.comments = "所有数据来自云服务器上的真实运行"
    from datetime import datetime
    now = datetime.now().replace(microsecond=0)
    cp.created, cp.modified, cp.revision = now, now, 1
    prs.save(OUT_PPTX)
    print(f"OK {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    make_charts()
    build()
