#!/usr/bin/env python3
"""Build the 18-slide deck from real cloud benchmark data (results.json + results_more.json)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE = os.path.expanduser("~/cpu-llm-demo")
D1 = json.load(open(os.path.join(BASE, "results.json")))
D2 = json.load(open(os.path.join(BASE, "results_more.json")))
CHART_DIR = os.path.join(BASE, "charts")
OUT_PPTX = os.path.join(BASE, "LLM_CPU_Inference_30min_Share.pptx")
os.makedirs(CHART_DIR, exist_ok=True)
TOTAL = 18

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
PPT_FONT = "Noto Sans CJK SC"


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
    b1 = a1.bar(xx, lg, width=0.5, color="#2563EB", label="输出 Logits [S × 151936 × 4B]")
    b2 = a1.bar(xx, kvc, width=0.5, bottom=lg, color="#0D9488", label="KV Cache (保留)")
    b3 = a1.bar(xx, oth, width=0.5, bottom=[a + b for a, b in zip(lg, kvc)], color="#F59E0B", label="其他中间张量")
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


# ------------------------------------------------------------------ helpers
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
    P = D2["params"]; dc = D2["decode"]; m2 = D2["mem2"]; tr = D2["training"]; b1 = D1["benchmarks"]
    tok, emb, fs, m = D1["tokenization"], D1["embedding"], D1["forward_and_softmax"], D1["model"]
    mtn = json.load(open(os.path.join(CHART_DIR, "mem_train_nums.json")))
    C = lambda n: os.path.join(CHART_DIR, n)

    # ---------------- 1 cover
    s = prs.slides.add_slide(blank); set_bg(s, NAVY)
    add_rect(s, 0, 0, 13.333, 0.12, fill_color=BLUE, radius=False)
    add_rect(s, 8.85, 0.85, 3.95, 5.8, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
    add_text(s, 9.12, 1.12, 3.4, 0.4, "本次云端实测配置与结论", size=14, color=SKY, bold=True)
    add_bullets(s, 9.12, 1.62, 3.45, 4.85, [
        ("算力环境：", "云服务器纯 CPU\nAMD EPYC 7K62 · 4 vCPU · 无 GPU"),
        ("测试模型：", "Qwen2.5-0.5B-Instruct\n4.94 亿参数 · 24 层 Decoder"),
        ("推理实测：", "FP32 6.6 tok/s → BF16 12.4\n→ INT8 动态量化 26.8 tok/s"),
        ("内存实测：", "推理常驻 2.3 GB\n训练峰值 9.4 GB（4.0×）"),
        ("核心结论：", "Decode 耗时 ≈ 权重字节 ÷ 带宽\n训练 16 字节/参数 → 必须多卡通信"),
    ], size=11.5, color=WHITE, bullet_color=TEAL, space_after=11)
    add_rect(s, 0.75, 1.35, 2.95, 0.38, fill_color=RGBColor(0x1E, 0x3A, 0x8A))
    add_text(s, 0.75, 1.35, 2.95, 0.38, "AI 系统与推理工程 · 30 分钟分享", size=11, color=SKY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.75, 2.0, 7.9, 1.8, "从零拆解大模型 CPU 推理\n一个 Token 的诞生之旅", size=37, color=WHITE, bold=True, line_spacing=1.2)
    add_text(s, 0.75, 4.15, 7.8, 1.2, "基于云服务器纯 CPU 真实推理案例，完整走通\nEmbedding · 前向传播 · Softmax · 采样超参数 · 底层算子\n并延伸到推理/训练内存占用、集合通信与 AI 基础设施", size=15, color=LIGHT, line_spacing=1.35)
    add_rect(s, 0.75, 5.55, 2.2, 0.05, fill_color=TEAL, radius=False)
    add_text(s, 0.75, 5.82, 7.6, 0.5, "实验环境：Ubuntu 24.04 x86_64 · PyTorch 2.15 CPU · Qwen2.5-0.5B-Instruct", size=12, color=SLATE)
    add_notes(s, "【第1页 · 0.5分钟】开场：不用 GPU，在一台普通 4 核云服务器上把大模型生成每一个 Token 的全过程拆开。今天所有数字都来自这台机器上的真实运行，最后延伸到训练为什么吃内存、为什么要多卡通信。")

    # ---------------- 2 agenda
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "AGENDA · 30 MIN", "分享大纲与时间节奏（18 页）", 2)
    agenda = [
        ("01", "0 – 3 min", "云端 CPU 推理全景", "真实环境、模型参数与自回归生成闭环", BLUE),
        ("02", "3 – 6 min", "分词与 Embedding 查表", "BPE 编码、词表矩阵与 896 维语义空间", TEAL),
        ("03", "6 – 13 min", "Transformer 前向传播", "RMSNorm / GQA / RoPE / SwiGLU 与 KV Cache", BLUE),
        ("04", "13 – 16 min", "推理内存账本", "前向传播时内存去哪了：权重 / KV Cache / 激活", ORANGE),
        ("05", "16 – 21 min", "Softmax 与采样超参数", "温度、Top-K/P、重复惩罚原理与实测对比", PURPLE),
        ("06", "21 – 25 min", "算子与 CPU 性能瓶颈", "算子画像、Roofline、量化与加速抓手", ORANGE),
        ("07", "25 – 29 min", "训练内存与集合通信", "反向传播内存占用、多卡切分与集合通信", NAVY),
        ("08", "29 – 30 min", "AI 基础设施全景", "从单机 CPU 到 GPU 集群与现代推理引擎", TEAL),
    ]
    for i, (num, tm, head, desc, col) in enumerate(agenda):
        x = 0.65 + (i % 2) * 6.2; y = 1.45 + (i // 2) * 1.36
        add_rect(s, x, y, 5.85, 1.18, fill_color=WHITE, border_color=BORDER)
        add_rect(s, x + 0.17, y + 0.16, 0.80, 0.86, fill_color=col)
        add_text(s, x + 0.17, y + 0.16, 0.80, 0.86, num, size=22, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 1.12, y + 0.11, 2.2, 0.27, tm, size=10.5, color=col, bold=True)
        add_text(s, x + 1.12, y + 0.38, 4.5, 0.34, head, size=15, color=TEXT_DARK, bold=True)
        add_text(s, x + 1.12, y + 0.74, 4.55, 0.36, desc, size=11, color=TEXT_MUTED)
    add_notes(s, "【第2页 · 0.5分钟】时间节奏。内容较满，若时间不够可略过第 7 页（三大模块深入）和第 12 页（超参数速查表），把它们留作课后阅读。")

    # ---------------- 3 overview
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "01 · 实战全景", "云服务器纯 CPU 推理实战案例与全链路总览", 3)
    add_kpi(s, 0.55, 1.42, 2.9, 1.16, "测试模型", "Qwen2.5-0.5B", "4.94 亿参数 · 24 层 · H=896", BLUE)
    add_kpi(s, 3.65, 1.42, 2.9, 1.16, "云服务器 CPU", "4 核 EPYC", "15 GB 内存 · AVX2/FMA · 无 GPU", TEAL)
    add_kpi(s, 6.75, 1.42, 2.9, 1.16, "FP32 实测速度", f"{dc['fp32_t4']['tok_s']} tok/s", f"Decode {dc['fp32_t4']['median_ms']:.0f} ms · TTFT {dc['fp32_t4']['ttft_median_ms']:.0f} ms", PURPLE)
    add_kpi(s, 9.85, 1.42, 2.9, 1.16, "INT8 动态量化", f"{dc['int8_dyn_t4']['tok_s']} tok/s", f"Decode {dc['int8_dyn_t4']['median_ms']:.0f} ms · 提速 {dc['int8_dyn_t4']['tok_s']/dc['fp32_t4']['tok_s']:.1f}×", ORANGE)
    add_rect(s, 0.55, 2.80, 12.2, 2.10, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 2.92, 9.0, 0.35, "自回归生成闭环：每生成一个新 Token 都要完整走一遍神经网络", size=13.5, color=TEXT_DARK, bold=True)
    steps = [("1. Tokenizer", "文本 → ID 序列\n[1, 5]", BLUE), ("2. Embedding", "查表映射向量\n[1, 5, 896]", TEAL), ("3. 24×Block", "Attention + MLP\n[1, 5, 896]", BLUE),
             ("4. LM Head", "词表线性投影\n[1, 151936]", PURPLE), ("5. Softmax", "Logits → 概率\n超参数调控", ORANGE), ("6. 采样输出", "选出新 Token\n拼回输入循环", TEAL)]
    for idx, (t1, t2, col) in enumerate(steps):
        bx = 0.78 + idx * 1.98
        add_rect(s, bx, 3.44, 1.72, 1.15, fill_color=col)
        add_text(s, bx + 0.06, 3.52, 1.60, 0.35, t1, size=11.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, bx + 0.06, 3.90, 1.60, 0.60, t2, size=10, color=RGBColor(0xF1, 0xF5, 0xF9), align=PP_ALIGN.CENTER)
        if idx < len(steps) - 1:
            add_text(s, bx + 1.72, 3.76, 0.26, 0.4, "→", size=16, color=TEXT_MUTED, bold=True, align=PP_ALIGN.CENTER)
    add_rect(s, 0.55, 5.12, 12.2, 1.74, fill_color=NAVY)
    add_text(s, 0.80, 5.24, 11.7, 0.30, "云服务器实测输出（Prompt: 「大模型推理的本质是」 · 贪心解码 24 Tokens · 单位：Token）", size=11, color=SKY, bold=True)
    add_text(s, 0.80, 5.60, 11.7, 1.15,
             f"$ python ~/cpu-llm-demo/trace_cpu_inference.py\n输入 Tokens (5): {tok['tokens']}  →  IDs: {tok['token_ids']}\n生成: {b1['greedy_text']}",
             size=11.2, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.35)
    add_notes(s, "【第3页 · 2分钟】实验床：4 核云主机 + Qwen2.5-0.5B。强调 6 步闭环：大模型不是一次想好整段话，而是每次只预测下一个词，拼回末尾再算一遍。右侧两个数字是今天的基线：FP32 每秒 6.6 个词，INT8 量化后 26.8 个词。")

    # ---------------- 4 tokenizer
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "02 · 分词与输入", "Step 1：Tokenizer 分词 — 文本如何变成整数 ID？", 4)
    add_rect(s, 0.55, 1.45, 7.1, 5.42, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.80, 1.62, 6.6, 0.40, f"真实 BPE 分词：「{tok['prompt']}」→ 5 个 Token", size=13.5, color=TEXT_DARK, bold=True)
    tcols = [BLUE, TEAL, PURPLE, ORANGE, BLUE]
    for i, (tstr, tid) in enumerate(zip(tok["tokens"], tok["token_ids"])):
        tx = 0.85 + i * 1.33
        add_rect(s, tx, 2.15, 1.20, 1.30, fill_color=BG_LIGHT, border_color=tcols[i], border_pt=1.8)
        add_text(s, tx, 2.22, 1.20, 0.25, f"pos = {i}", size=9.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
        add_text(s, tx, 2.48, 1.20, 0.42, f"「{tstr}」", size=15, color=tcols[i], bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_rect(s, tx + 0.10, 2.97, 1.00, 0.32, fill_color=tcols[i])
        add_text(s, tx + 0.10, 2.97, 1.00, 0.32, str(tid), size=10.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s, 0.85, 3.68, 6.50, 0.72, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_text(s, 1.00, 3.75, 6.2, 0.60, "送入模型的 Tensor：[1, 5]，int64（离散编号，本身没有语义距离含义）\n这一步只是哈希查表，耗时微秒级，不是推理瓶颈", size=11.5, color=NAVY, line_spacing=1.3)
    add_bullets(s, 0.85, 4.60, 6.5, 2.1, [
        ("为什么「的本质」是一个 Token？", " 高频词组经 Byte-level BPE 合并，序列更短，直接省下注意力矩阵的平方级计算。"),
        ("词表大小的权衡：", " 词表 V = 151,936（覆盖中英与代码），越大压缩率越高，但 Embedding / LM Head 也越大。"),
        ("工程细节：", " Chat 模型会套对话模板（<|im_start|>…），并靠 <|im_end|> 判定何时停止生成。"),
    ], size=12, space_after=9)
    add_rect(s, 7.90, 1.45, 4.88, 5.42, fill_color=WHITE, border_color=BORDER)
    add_rect(s, 7.90, 1.45, 4.88, 0.50, fill_color=NAVY, radius=False)
    add_text(s, 8.10, 1.51, 4.5, 0.38, "一张图看懂：文本 → Token → ID", size=13.5, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_bullets(s, 8.12, 2.12, 4.45, 4.6, [
        ("文本：", "「大模型推理的本质是」（9 个字符）"),
        ("切分：", "大 / 模型 / 推理 / 的本质 / 是（5 个 Token）"),
        ("编号：", "26288 / 104949 / 113272 / 110907 / 20412"),
        ("为什么要切词而不是切字？", "常见词整体成词可缩短序列、降低歧义；生僻字再按 UTF-8 字节兜底，不会出现未知词。"),
        ("Token 是计量单位：", "API 计费、32K 上下文上限都按 Token 数计算，而不是按字数。"),
    ], size=12, space_after=10)
    add_notes(s, "【第4页 · 1.5分钟】9 个汉字被切成 5 个 Token，「的本质」是一个整体。强调 ID 只是字典页码，26288 和 104949 的大小关系没有语义含义，所以下一步必须做 Embedding。")

    # ---------------- 5 embedding
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "02 · 向量映射", "Step 2：Token Embedding — 从离散 ID 到 896 维语义空间", 5)
    add_rect(s, 0.55, 1.42, 12.2, 1.02, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=1.2)
    add_text(s, 0.80, 1.50, 11.7, 0.88,
             f"Embedding 就是一张查表矩阵 W_emb ∈ R^(151,936 × 896)：按 ID 取出对应的那一行（Gather 操作），[1, 5] → [1, 5, 896]，没有矩阵乘法。\n"
             f"这张表共 {P['embedding']/1e6:.1f}M 参数（FP32 约 519 MB），占整个 0.5B 模型 {P['embedding_pct']:.1f}% 的参数 —— 小模型里词表才是大户。",
             size=12.5, color=NAVY, line_spacing=1.32)
    rows = [[f"pos {e['pos']}", f"「{e['token']}」", str(e["token_id"]), "[" + ", ".join(f"{v:+.4f}" for v in e["first6"]) + ", …]", f"‖v‖₂={e['l2_norm']:.4f}   σ={e['std']:.4f}"] for e in emb["samples"]]
    t = s.shapes.add_table(6, 5, Inches(0.55), Inches(2.62), Inches(12.2), Inches(2.35)).table
    style_table(t, [0.95, 1.35, 1.35, 6.20, 2.35], ["位置", "Token", "Token ID", "查表得到的 896 维向量：前 6 维实测值", "L2 范数 / 标准差"], rows, font_size=11)
    cards = [("为什么不用 One-Hot？", "15 万维稀疏向量任意两词正交、无法表达相似度；稠密 896 维向量让“推理”和“逻辑”在空间中距离更近。", BLUE),
             ("位置信息在哪加？", "GPT-2 在这里加位置向量；Qwen2.5 / Llama 改在每层注意力里用 RoPE 旋转注入位置。", TEAL),
             ("权重共享（Tie Weights）", "实测确认：输入 Embedding 与输出 LM Head 是同一张矩阵（tie_word_embeddings=True），省下 519 MB。", PURPLE)]
    for i, (ct, cd, cc) in enumerate(cards):
        cx = 0.55 + i * 4.13
        add_rect(s, cx, 5.16, 3.94, 1.70, fill_color=WHITE, border_color=BORDER)
        add_rect(s, cx, 5.16, 3.94, 0.07, fill_color=cc, radius=False)
        add_text(s, cx + 0.16, 5.30, 3.62, 0.30, ct, size=12, color=cc, bold=True)
        add_text(s, cx + 0.16, 5.64, 3.62, 1.12, cd, size=11, color=TEXT_MUTED, line_spacing=1.24)
    add_notes(s, "【第5页 · 1.5分钟】表格里是云服务器上真实打印出来的权重向量。一个冷知识：Qwen2.5-0.5B 共 4.94 亿参数，光 Embedding 一张表就占 27.6%；它和最后的 LM Head 共享同一张矩阵。")

    # ---------------- 6 forward overview
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "03 · 前向传播总览", "Step 3：单个 Decoder Layer 的数据流与 24 层激活演化", 6)
    add_rect(s, 0.55, 1.42, 5.75, 5.45, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.75, 1.52, 5.35, 0.34, "Qwen2.5 单个 Decoder Layer 内部流向（堆叠 24 次）", size=13, color=TEXT_DARK, bold=True)
    blocks = [("输入隐藏状态 X", "[B, S, 896]", ROW_ALT, TEXT_DARK), ("1. Pre-RMSNorm", "均方根归一化（无减均值）", BLUE_SOFT, BLUE),
              ("2. Q/K/V 线性投影 + RoPE", "Q:14×64 · K,V:2×64", BLUE, WHITE), ("3. Scaled Dot-Product Attention", "Softmax(QKᵀ/√64 + Mask)·V → O_proj", TEAL, WHITE),
              ("4. 残差相加", "X₁ = X + Attn(X)", ROW_ALT, TEXT_DARK), ("5. Post-RMSNorm", "均方根归一化", PURP_SOFT, PURPLE),
              ("6. SwiGLU 前馈网络", "Down(SiLU(Gate(x)) ⊙ Up(x))  896→4864→896", PURPLE, WHITE), ("7. 残差相加 → 下一层", "X₂ = X₁ + MLP(X₁)", ROW_ALT, TEXT_DARK)]
    for idx, (bt, bs, bg, fg) in enumerate(blocks):
        by = 1.96 + idx * 0.60
        add_rect(s, 0.80, by, 5.25, 0.47, fill_color=bg, border_color=(BORDER if bg == ROW_ALT else None))
        add_text(s, 0.94, by + 0.04, 2.75, 0.39, bt, size=10.3, color=fg, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, 3.62, by + 0.04, 2.33, 0.39, bs, size=9.3, color=(TEXT_MUTED if bg in (ROW_ALT, BLUE_SOFT, PURP_SOFT) else fg), align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s, 6.55, 1.42, 6.23, 4.10, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("layer_l2.png"), Inches(6.62), Inches(1.50), width=Inches(6.09))
    add_rect(s, 6.55, 5.66, 6.23, 1.21, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_bullets(s, 6.72, 5.74, 5.90, 1.06, [
        ("实测现象：", "残差不断累加，末位 Token 的隐藏状态范数从 0.40（Embedding）一路涨到 79.3（第 22 层）。"),
        ("为什么每层前要 RMSNorm：", "把不断膨胀的残差流拉回稳定尺度，再送入注意力 / MLP；层越深一般越偏向全局与任务相关的语义。"),
    ], size=10.8, space_after=4)
    add_notes(s, "【第6页 · 2分钟】左边是一个 Decoder Block 的 7 步，整个模型就是把它堆 24 次。右边是用 PyTorch Hook 实测的每层输出范数：残差一路累加，从 0.4 涨到 79，这就是每层子模块前必须做 Pre-RMSNorm 的原因。")

    # ---------------- 7 three engines
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "03 · 核心模块深入", "前向传播三大引擎：GQA 注意力 · RoPE · SwiGLU", 7)
    cols7 = [(0.55, "1. GQA 分组查询注意力", BLUE, "Attn(Q,K,V) = Softmax(QKᵀ/√64 + M)·V", [
        ("作用：", "让当前 Token 决定“回头看”历史上哪些词更重要。"), ("因果掩码 M：", "上三角填 -∞，位置 t 只能看 ≤ t 的词，不会偷看未来。"),
        ("Qwen2.5 的 GQA：", "14 个 Query 头共享 2 个 Key/Value 头（每 7 个 Q 复用 1 组 KV）。"), ("工程收益：", "KV Cache 体积与读取量直接缩小 7 倍。")]),
             (4.72, "2. RoPE 与 RMSNorm", TEAL, "RMSNorm(x) = x / √(mean(x²)+ε) · γ", [
        ("RoPE 旋转位置编码：", "把 Q、K 每两维看成复数，按位置 m 旋转角度 m·θᵢ。"), ("巧妙之处：", "点积只依赖相对距离 (m−n)，外推长文本能力更强。"),
        ("RMSNorm 替代 LayerNorm：", "去掉减均值，少一次全向量遍历，速度更快精度不降。"), ("Pre-Norm 架构：", "放在子层入口，残差通路干净，深层更稳定。")]),
             (8.88, "3. SwiGLU 前馈网络", PURPLE, "MLP(x) = W_down(SiLU(W_gate·x) ⊙ W_up·x)", [
        ("分工：", "注意力负责“搬运、关联信息”，MLP 负责非线性变换与存储知识。"), ("门控结构：", "896 维升到 4864 维（5.4×），SiLU 门控筛选后再降回 896。"),
        ("参数大户：", f"单层 MLP 3×896×4864 ≈ 1307 万参数，实测占单层的 {P['mlp_share_of_layer_pct']:.1f}%。"), ("算力大户：", "后面实测：MLP 三个投影占 Decode 耗时的 54%。")])]
    for (x, title, col, formula, items) in cols7:
        add_rect(s, x, 1.42, 3.92, 5.45, fill_color=WHITE, border_color=BORDER)
        add_rect(s, x, 1.42, 3.92, 0.50, fill_color=col, radius=False)
        add_text(s, x + 0.17, 1.48, 3.6, 0.38, title, size=14, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_rect(s, x + 0.18, 2.08, 3.56, 0.58, fill_color=BG_LIGHT, border_color=BORDER)
        add_text(s, x + 0.22, 2.13, 3.48, 0.48, formula, size=10.2, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_bullets(s, x + 0.18, 2.88, 3.58, 3.9, items, size=12.3, bullet_color=col, space_after=15)
    add_notes(s, "【第7页 · 2.5分钟，时间紧可略过】三个现代大模型标配：GQA（14 个 Q 只配 2 个 KV 头，KV Cache 省 7 倍）、RoPE（旋转注入相对位置）、SwiGLU（占单层 87.7% 参数，也是后面 CPU 耗时主力）。")

    # ---------------- 8 prefill vs decode + KV cache
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "03 · 两阶段推理与缓存", "推理加速的灵魂：Prefill vs Decode 与 KV Cache 实测", 8)
    add_rect(s, 0.55, 1.42, 6.60, 4.10, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("kv_cache.png"), Inches(0.63), Inches(1.50), width=Inches(6.44))
    add_rect(s, 0.55, 5.64, 6.60, 1.24, fill_color=ORNG_SOFT, border_color=ORANGE, border_pt=1.0)
    add_text(s, 0.76, 5.71, 6.2, 1.12,
             f"云端实测（生成 24 个 Token）：\n• 关闭 KV Cache：每步重算整段序列，单步从 193 ms 涨到 370 ms，共 {b1['total_nokv_s']} s\n• 开启 KV Cache：单步稳定在约 152 ms，共 {b1['total_kv_s']} s，快 {b1['kv_speedup']}×；序列越长差距越大\n• 同样算一个 Token：Prefill 批量计算仅 8.8 ms，Decode 逐个要 152 ms（差 17 倍）",
             size=10.4, color=NAVY, line_spacing=1.26)
    t = s.shapes.add_table(6, 3, Inches(7.35), Inches(1.42), Inches(5.43), Inches(3.05)).table
    style_table(t, [1.30, 2.06, 2.07], ["对比维度", "Prefill（预填充）", "Decode（逐个生成）"], [
        ["输入形状", "[1, S] 并行处理整段 Prompt", "[1, 1] 每步只进 1 个新词"], ["核心指标", f"TTFT 首 Token 延迟\n实测 {dc['fp32_t4']['ttft_median_ms']:.0f} ms (5 Token)", f"每 Token 延迟\n实测 {dc['fp32_t4']['median_ms']:.0f} ms ({dc['fp32_t4']['tok_s']} tok/s)"],
        ["计算形态", "GEMM 矩阵 × 矩阵", "GEMV 向量 × 矩阵"], ["瓶颈", "算力受限 Compute-Bound", "访存受限 Memory-Bound"],
        ["KV Cache", "写入全部输入词的 K、V", "读取历史 K、V 并追加 1 行"]], font_size=10.0)
    add_rect(s, 7.35, 4.64, 5.43, 2.24, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.55, 4.74, 5.05, 0.32, "KV Cache 内存账本（本模型，GQA）", size=12, color=TEAL, bold=True)
    add_bullets(s, 7.55, 5.10, 5.05, 1.72, [
        ("每个 Token：", "2(K,V) × 24 层 × 2 个 KV 头 × 64 维 × 4B(FP32) = 24 KB（实测 24,576 B；BF16 为 12 KB）。"),
        ("为什么能这么小：", "GQA 只有 2 个 KV 头；若是 14 头 MHA 要再乘 7。"),
        ("大模型长文本：", "70B 模型 128K 上下文（BF16, GQA）单请求约 40 GB，这才是长文本的内存大头。"),
    ], size=10.5, bullet_color=TEAL, space_after=5)
    add_notes(s, "【第8页 · 2.5分钟】核心工程概念。左图：不开 KV Cache 每多吐一个字就更慢；开了几乎一条水平线。右表建立直觉：Prefill 是算力瓶颈、Decode 是带宽瓶颈（为后面 AI Infra 的 PD 分离埋伏笔）。最后一条很关键：批量算一个 Token 只要 8.8 ms，逐个算要 152 ms，这是推理引擎做 Continuous Batching 的根本原因。")

    # ---------------- 9 inference memory
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "04 · 推理内存账本", "前向传播时，内存都被谁占了？", 9)
    add_rect(s, 0.55, 1.40, 12.23, 3.72, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("mem_infer.png"), Inches(0.62), Inches(1.46), width=Inches(12.09))
    pf = {p["S"]: p for p in m2["infer_prefill"]}
    cards9 = [("① 权重（常驻）", "FP32 1.88 GB → BF16 0.94 GB → INT8 0.47 GB。与精度成正比，也是 Decode 速度的决定因素。实测进程常驻约 2.3 GB（含 0.4 GB 运行时库）。", BLUE),
              ("② KV Cache（随上下文 × 并发增长）", f"实测 24 KB/Token。单请求 32K 上下文 = 768 MB；32 并发 × 8K ≈ 6 GB —— 这就是 vLLM PagedAttention 要解决的问题。", TEAL),
              ("③ 激活值（瞬时，算完即释放）", f"推理用 no_grad，不留中间结果：Decode 每步峰值仅 {m2['infer_decode']['transient_peak_mb']:.0f} MB；Prefill 峰值随 S 线性增长，且 67%~91% 是 Logits [S×151936×4B]。", ORANGE),
              ("④ 前向传播中的张量形状", "每层流动的是 [B, S, 896] 隐藏状态；MLP 中间放大到 [B, S, 4864]；注意力的 [B, 14, S, S] 分数矩阵由 FlashAttention 分块计算、不整体落地。", PURPLE)]
    for i, (ct, cd, cc) in enumerate(cards9):
        cx = 0.55 + i * 3.10
        add_rect(s, cx, 5.26, 2.93, 1.60, fill_color=WHITE, border_color=BORDER)
        add_rect(s, cx, 5.26, 2.93, 0.07, fill_color=cc, radius=False)
        add_text(s, cx + 0.13, 5.38, 2.67, 0.46, ct, size=11.2, color=cc, bold=True)
        add_text(s, cx + 0.13, 5.84, 2.67, 0.98, cd, size=9.9, color=TEXT_MUTED, line_spacing=1.2)
    add_notes(s, "【第9页 · 3分钟】推理内存 = 权重（常数）+ KV Cache（随上下文和并发线性涨）+ 瞬时激活 + 运行时。左图是实测：Prefill 的临时内存基本就是那个 [S × 词表 151936] 的 Logits 大矩阵，S=2048 时 1.3 GB，算完就释放；Decode 每步只有 4 MB。右图：KV Cache 每个 Token 24 KB，32K 上下文 768 MB，乘上并发数就上 GB 了。")

    # ---------------- 10 lm head + softmax
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "05 · 概率化输出", "Step 4：LM Head 与 Softmax — 从隐藏向量到词表概率", 10)
    add_rect(s, 0.55, 1.42, 6.55, 4.10, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("top10.png"), Inches(0.63), Inches(1.50), width=Inches(6.39))
    add_rect(s, 0.55, 5.64, 6.55, 1.24, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.76, 5.72, 6.15, 1.10,
             f"实测解读（词表共 {m['vocab_size']:,} 个候选）：\n• Logit 范围 [{fs['logits_min']}, {fs['logits_max']}]；Top-1「基于」15.806，Top-2「将」15.593，差距很小\n• Softmax (T=1.0) 后 Top-1 仅 6.69%，前 10 名累计 32.78%，其余约 67% 分散在长尾词上",
             size=10.6, color=TEXT_DARK, line_spacing=1.26)
    add_rect(s, 7.35, 1.42, 5.43, 5.46, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.58, 1.56, 5.0, 0.35, "从最后一层输出到下一个 Token 的数学链路", size=13.5, color=TEXT_DARK, bold=True)
    add_rect(s, 7.58, 2.02, 4.97, 0.72, fill_color=PURP_SOFT, border_color=PURPLE, border_pt=1.0)
    add_text(s, 7.72, 2.07, 4.70, 0.62, "① LM Head 线性投影：z = RMSNorm(h₂₃) · W_vocabᵀ\n[1, 896] × [896, 151,936] → Logits z（每个词一个分数）", size=10.8, color=NAVY, bold=True, line_spacing=1.3)
    add_rect(s, 7.58, 2.90, 4.97, 0.98, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_text(s, 7.72, 2.96, 4.70, 0.88, "② 数值稳定版 Softmax：\nP(yᵢ) = exp((zᵢ − z_max) / T) / Σⱼ exp((zⱼ − z_max) / T)\n先减最大值：保证指数 ≤ 1，避免大 Logit 溢出成 inf / NaN", size=10.8, color=NAVY, bold=True, line_spacing=1.3)
    add_bullets(s, 7.58, 4.06, 4.97, 2.7, [
        ("为什么要减 z_max：", "exp 是指数增长，FP16 下 z > 11 就溢出；减去最大值后结果数学上完全等价。"),
        ("Softmax 做了两件事：", "① 单调保序且总和为 1；② 指数放大差距，高分候选快速拉开。"),
        ("LM Head 不便宜：", "[1,896]×[896,151936] 一次就是 1.36 亿次乘加、读 519 MB 权重，实测占 Decode 耗时 22%。"),
    ], size=11.2, bullet_color=BLUE, space_after=9)
    add_notes(s, "【第10页 · 2分钟】真实数据：15 万个词里得分最高的是「基于」和「将」。注意 Top-1 概率只有 6.69%，说明模型并没有“确定”下一个词——所以需要下一页的采样策略。Safe Softmax 的要点：减最大值防溢出（FP16 下 z>11 就会溢出）。")

    # ---------------- 11 sampling pipeline
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "05 · 超参数原理", "解码采样流水线：Temperature · Top-K · Top-P 实测", 11)
    add_rect(s, 0.55, 1.40, 12.23, 0.60, fill_color=NAVY)
    add_text(s, 0.75, 1.46, 11.8, 0.48, "真实执行顺序（HuggingFace 实现）：Logits → ① 重复惩罚 → ② ÷ Temperature → ③ Top-K → ④ Top-P → ⑤ Softmax → ⑥ 按概率抽样",
             size=11.3, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s, 0.55, 2.14, 6.55, 4.74, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("temp.png"), Inches(0.63), Inches(2.22), width=Inches(6.39))
    hp = [("Temperature（温度 T）", "用 z / T 缩放 Logits：\n• T 越低越确定：T=0.3 时 Top-1「基于」从 6.7% 升到 50.5%（T→0 即贪心）\n• T=1.0 保持原分布；T 越高分布越平、熵越大，更发散但更易跑偏", TEAL),
          ("Top-K 截断（固定个数）", "只保留分数最高的 K 个词，其余置 −∞。\n• 优点：简单，砍掉 15 万词里的荒谬长尾\n• 缺点：K 固定，候选个数不会随场景自适应", BLUE),
          ("Top-P 核采样（动态概率和）", "按概率从高到低累加，取累计 ≥ p 的最小集合。\n• 确定时只留 2~3 个词，开放时自动放宽\n• 实践：Temperature + Top-P 组合最常用", PURPLE)]
    for i, (ht, hd, hc) in enumerate(hp):
        hy = 2.14 + i * 1.62
        add_rect(s, 7.32, hy, 5.46, 1.50, fill_color=WHITE, border_color=BORDER)
        add_rect(s, 7.32, hy, 0.09, 1.50, fill_color=hc, radius=False)
        add_text(s, 7.54, hy + 0.09, 5.08, 0.30, ht, size=12, color=hc, bold=True)
        add_text(s, 7.54, hy + 0.40, 5.08, 1.04, hd, size=10.2, color=TEXT_DARK, line_spacing=1.22)
    add_notes(s, "【第11页 · 2分钟】顶部顺序按 HuggingFace 的真实实现。左图：同一个词「基于」，温度从 1.5 降到 0.3，概率从 1.58% 涨到 50.51%，分布熵从 11.77 bits 降到 2.20 bits。注意表里的概率是在完整词表上算的，没有叠加 Top-K/P。")

    # ---------------- 12 hyperparameters table + outputs
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "05 · 超参数实战清单", "可调超参数速查表与云端 5 组真实生成对比", 12)
    t = s.shapes.add_table(7, 4, Inches(0.55), Inches(1.40), Inches(12.23), Inches(2.45)).table
    style_table(t, [2.25, 1.75, 4.43, 3.80], ["超参数", "常见范围", "作用机制", "调参建议"], [
        ["do_sample / num_beams", "True/False · 1~5", "贪心解码 / 随机采样 / 束搜索", "抽取、翻译可用束搜索；对话用采样"],
        ["temperature", "0 ~ 2.0", "缩放 Logits，控制分布尖锐度", "代码、数学 0.1~0.3；通用 0.7~0.8"],
        ["top_k / top_p / min_p", "k: 20~50 · p: 0.9~0.95", "截断低概率长尾词；min_p 按 Top-1 比例裁切", "常配 top_p=0.9 + top_k=50"],
        ["repetition_penalty", "1.0 ~ 1.3", "压低已出现过的 Token 的分数", "防复读 1.05~1.2；过大破坏语法"],
        ["max_new_tokens / stop", "如 512 ~ 4096", "限制生成长度，遇到停止符即结束", "直接决定单次请求的延迟与成本"],
        ["seed / use_cache", "整数 / True", "固定随机种子可复现；开关 KV Cache", "评测回归务必固定 seed"]], font_size=9.8)
    add_rect(s, 0.55, 4.02, 12.23, 2.88, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.78, 4.10, 11.8, 0.32, "云端实测：同一 Prompt 在 5 组超参数下的输出（seed=42，裸续写、未套对话模板，max_new_tokens=28）", size=11.6, color=BLUE, bold=True)
    for i, item in enumerate(D1["hyperparameters"]):
        ry = 4.48 + i * 0.47
        add_rect(s, 0.72, ry, 11.90, 0.41, fill_color=(ROW_ALT if i % 2 == 1 else WHITE), radius=False)
        add_text(s, 0.80, ry + 0.04, 3.10, 0.33, item["name"], size=9.8, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE)
        out = item["output"]
        add_text(s, 3.95, ry + 0.04, 8.58, 0.33, out[:59] + ("…" if len(out) > 59 else ""), size=9.8, color=TEXT_MUTED, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "【第12页 · 1.5分钟，时间紧可略过】上半是调参速查表；下半是云主机真实跑出的 5 条输出。说明两点：① 为了观察采样分布，这里直接用裸 Prompt 续写（没有套 Instruct 对话模板），所以读起来像网页文本续写；② 每组只采样了一次，只能看趋势不能下统计结论——温度高后开始跑偏，加重复惩罚后这一条没有再出现「大量…」的复读。")

    # ---------------- 13 operators
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "06 · 底层算子解剖", "算子级透视：生成一个 Token 的时间花在哪？", 13)
    add_rect(s, 0.55, 1.42, 6.45, 4.20, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("module_attr.png"), Inches(0.62), Inches(1.50), width=Inches(6.31))
    add_rect(s, 0.55, 5.74, 6.45, 1.14, fill_color=BLUE_SOFT, border_color=BLUE, border_pt=1.0)
    add_text(s, 0.76, 5.80, 6.05, 1.02,
             f"PyTorch Profiler 同口径（5 步 Decode，共 {D1['operator_profile']['total_self_ms']:.1f} ms Self CPU）：\n• aten::mm 85.70% + aten::addmm 5.47% = 91.17%，全是矩阵乘（GEMV）\n• 按输入形状：mm[1,896]×[896,4864] 是 gate/up 投影，mm[1,896]×[896,151936] 是 LM Head，带偏置的 q/k/v 走 addmm",
             size=10.2, color=NAVY, line_spacing=1.24)
    t = s.shapes.add_table(6, 3, Inches(7.20), Inches(1.42), Inches(5.58), Inches(5.46)).table
    style_table(t, [1.30, 2.08, 2.20], ["算子大类", "代表算子（PyTorch / ATen）", "出现位置与特点"], [
        ["矩阵乘\n（绝对主力）", "aten::mm / addmm\n底层 oneDNN GEMV/GEMM", "Q/K/V/O 与 MLP 投影、LM Head；占 91% 耗时"],
        ["注意力\n融合算子", "scaled_dot_product_attention\n(flash_attention_for_cpu)", "融合 QKᵀ、缩放、掩码、Softmax、×V；省中间矩阵"],
        ["归一化与\n位置编码", "pow / mean / rsqrt / mul\nsin / cos", "每层 2 次 RMSNorm + 1 次 RoPE；逐元素访存型"],
        ["激活、残差\n与拼接", "aten::mul / add / cat\nSiLU", "SwiGLU 门控、残差相加、KV Cache 追加"],
        ["查表与\n采样重排", "aten::embedding\ntopk / softmax / view", "输入查表、词表打分、多头 reshape"]], font_size=9.8)
    add_notes(s, "【第13页 · 1.5分钟】用 PyTorch 自己的计时钩子把一步 Decode（约 158 ms）拆到模块：MLP 三个投影 54%，LM Head 22%，注意力的四个投影 10%，真正做注意力计算的内核只有 7%。一句话：大模型推理在 CPU 上就是一连串“向量 × 矩阵”。")

    # ---------------- 14 CPU bottleneck
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "06 · CPU 性能瓶颈", "为什么 CPU 推理慢？内存带宽墙与优化抓手", 14)
    add_rect(s, 0.55, 1.42, 6.45, 4.00, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("decode_bytes.png"), Inches(0.62), Inches(1.50), width=Inches(6.31))
    sy = D2["system"]; f1, f4 = dc["fp32_t1"]["median_ms"], dc["fp32_t4"]["median_ms"]
    add_rect(s, 0.55, 5.54, 6.45, 1.34, fill_color=NAVY)
    add_text(s, 0.74, 5.60, 6.07, 1.22,
             "三个实测证据说明 Decode 卡在“读权重”上：\n"
             f"① 换精度只减字节：FP32→BF16→INT8 权重减半再减半，耗时 152→81→37 ms 几乎等比\n"
             f"② 加线程没用：FP32 1/2/4 线程 = {f1:.0f}/{dc['fp32_t2']['median_ms']:.0f}/{f4:.0f} ms；纯 GEMV 微基准 {sy['gemv256MB_t1_gbps']}/{sy['gemv256MB_t2_gbps']}/{sy['gemv256MB_t4_gbps']} GB/s 同样持平\n"
             f"③ 算力大量闲置：Decode 只跑出 6.5 GFLOP/s ≈ 实测峰值 {sy['peak_fp32_gemm_t4_gflops']:.0f} GFLOP/s 的 4.8%",
             size=10.0, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.2)
    add_rect(s, 7.20, 1.42, 5.58, 1.56, fill_color=WHITE, border_color=ORANGE, border_pt=1.2)
    add_text(s, 7.38, 1.50, 5.22, 1.42,
             "Roofline 视角（Batch = 1 的 Decode）\n"
             f"• 算术强度 = 2 FLOP / 4 Byte = 0.5 FLOP/B，远低于本机平衡点 {sy['peak_fp32_gemm_t4_gflops']:.0f} ÷ {sy['gemv256MB_t4_gbps']:.1f} ≈ {sy['peak_fp32_gemm_t4_gflops']/sy['gemv256MB_t4_gbps']:.1f} FLOP/B → 访存受限\n"
             f"• 对比 Prefill：2048 Token 用时 18 s，折合 113 GFLOP/s，达到峰值的 84% → 算力受限",
             size=10.2, color=NAVY, line_spacing=1.22)
    add_rect(s, 7.20, 3.12, 5.58, 3.76, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.40, 3.22, 5.18, 0.32, "四个优化抓手（前两个有实测数据）", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.40, 3.62, 5.18, 3.16, [
        ("① 量化（最直接）：", f"INT8 动态量化后 26.8 tok/s，是 FP32 的 {dc['int8_dyn_t4']['tok_s']/dc['fp32_t4']['tok_s']:.1f}×；BF16 为 1.9×。本质就是少读字节。"),
        ("② 批处理：", "批量 GEMM 每个 Token 只要 8.8 ms，是逐个 Decode 的 1/17 → 推理引擎的 Continuous Batching。"),
        ("③ 专用引擎与算子融合：", "llama.cpp / OpenVINO / ONNX Runtime 用手写 AVX2/AVX-512 微内核、融合 RMSNorm、RoPE 等小算子，减少访存与调度开销（本页均为 PyTorch 原生算子）。"),
        ("④ 投机解码：", "小模型先猜几个词，大模型一次并行验证，把 GEMV 变回高算术强度的 GEMM。"),
    ], size=10.8, bullet_color=ORANGE, space_after=8)
    add_notes(s, "【第14页 · 2.5分钟】全场最“系统”的一页。三句话：1）Decode 每吐一个词都要把 1.88 GB 权重从内存读一遍，耗时 ≈ 字节数 ÷ 12 GB/s，所以权重减半速度就翻倍（BF16 1.9×，INT8 4.0×，均为本机实测）；2）加线程没用，说明瓶颈不是算力而是内存通道；3）算力只用出 4.8%，而 Prefill 能用到 84%，所以要靠 batching 把 Decode 攒成批量计算。")

    # ---------------- 15 training memory
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "07 · 训练内存账本", "反向传播为什么要多占 4 倍内存？", 15)
    add_rect(s, 0.55, 1.42, 6.60, 3.42, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("mem_train.png"), Inches(0.62), Inches(1.46), width=Inches(6.46))
    t128, t512, ck512 = m2["train_no_ckpt_S128"], m2["train_no_ckpt_S512"], m2["train_ckpt_S512"]
    wb = P["total"] * 4 / 1048576
    add_rect(s, 0.55, 4.96, 6.60, 1.92, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=1.0)
    add_text(s, 0.74, 5.02, 6.22, 1.80,
             "激活值：为反向传播保留的“现场”\n"
             f"• 前向每层的输入输出都要留到反向用完才能释放，与 层数×Batch×Seq×Hidden 成正比\n"
             f"• 实测每个 Token 保留约 {t128['saved_mb_per_token'] - wb/128:.2f} MB（已扣除 {wb:.0f} MB 权重）：S=128 → {t128['saved_for_backward_mb']-wb:.0f} MB；S=512 → {t512['saved_for_backward_mb']-wb:.0f} MB\n"
             f"• 其中约 1.6 MB 来自词表 Logits 链路、约 1.4 MB 来自 24 层中间结果；对比推理 Decode 每步只需 4 MB",
             size=10.2, color=NAVY, line_spacing=1.22)
    add_rect(s, 7.35, 1.42, 5.43, 2.22, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.55, 1.52, 5.05, 0.32, "① 模型状态：每个参数 16 字节", size=13, color=PURPLE, bold=True)
    add_text(s, 7.55, 1.86, 5.05, 1.00,
             "推理只要权重；训练还要同时放：梯度 + Adam 一阶矩 m + 二阶矩 v。\n"
             f"本模型实测：W {tr['weight_tensor_mb']/1000:.2f} + 梯度 {tr['grad_tensor_mb']/1000:.2f} + Adam {tr['adam_state_tensor_mb']/1000:.2f} = {(tr['weight_tensor_mb']+tr['grad_tensor_mb']+tr['adam_state_tensor_mb'])/1000:.2f} GB",
             size=10.4, color=TEXT_DARK, line_spacing=1.22)
    t = s.shapes.add_table(2, 5, Inches(7.55), Inches(2.86), Inches(5.03), Inches(0.70)).table
    style_table(t, [1.03, 1.0, 1.0, 1.0, 1.0], ["0.5B", "7B", "70B", "405B", "单卡 HBM"], [["7.9 GB", "112 GB", "1.12 TB", "6.5 TB", "80~192 GB"]], font_size=9.6)
    add_rect(s, 7.35, 3.78, 5.43, 1.54, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.55, 3.86, 5.05, 0.32, "② 推理 vs 训练的本质区别", size=13, color=BLUE, bold=True)
    add_text(s, 7.55, 4.20, 5.05, 1.06,
             "推理在 no_grad 下“算完即弃”，所以只需要权重 + KV Cache。\n训练要求所有中间结果驻留到反向结束，并且梯度和优化器状态与权重同尺寸 —— 内存从“2 GB 级”跳到“权重 × 4 以上”。",
             size=10.6, color=TEXT_DARK, line_spacing=1.24)
    add_rect(s, 7.35, 5.46, 5.43, 1.42, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.55, 5.54, 5.05, 0.32, "③ 省内存手段（梯度检查点实测）", size=13, color=TEAL, bold=True)
    add_text(s, 7.55, 5.88, 5.05, 0.94,
             f"只保存每层输入、反向时重算层内结果：S=512 时前向临时内存 {t512['fwd_transient_mb']} → {ck512['fwd_transient_mb']} MB（降 {(1-ck512['fwd_transient_mb']/t512['fwd_transient_mb'])*100:.0f}%），代价是反向多算约 {(tr['ckpt_S512']['t_bwd_s']/tr['no_ckpt_S512']['t_bwd_s']-1)*100:.0f}%。其它：FlashAttention、ZeRO 分片、优化器 CPU Offload。",
             size=10.4, color=TEXT_DARK, line_spacing=1.22)
    add_notes(s, "【第15页 · 2.5分钟】在同一台机器上真的做了一步训练（FP32 + AdamW，序列长 128）。左图：推理常驻 2.3 GB，训练峰值 9.4 GB，多出来的就是梯度 1.9 GB、Adam 的 m 和 v 3.8 GB、以及为反向保留的激活值。通用规律是每个参数 16 字节，所以 7B 模型光模型状态就要 112 GB，单张 80 GB 的卡根本放不下。梯度检查点是用 27% 的重算换回 62% 的前向临时内存。")

    # ---------------- 16 sharding & collectives
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "07 · 从单卡到多卡", "单卡放不下：五种切分方式与各自需要的集合通信", 16)
    add_rect(s, 0.55, 1.40, 7.95, 1.00, fill_color=ORNG_SOFT, border_color=ORANGE, border_pt=1.2)
    add_text(s, 0.74, 1.45, 7.57, 0.92,
             "训练状态约 16 字节/参数：7B = 112 GB、70B = 1.12 TB，远超单卡显存（80~192 GB）→ 只能把模型切到多张卡。\n可切的对象：Batch / 权重矩阵 / 层 / 优化器状态 / 专家。切完每张卡只剩“局部信息”，\n必须靠通信同步，才能在数学上等价于一张巨型 GPU —— 这就是集合通信。",
             size=11.0, color=NAVY, line_spacing=1.24)
    t = s.shapes.add_table(6, 4, Inches(0.55), Inches(2.52), Inches(7.95), Inches(3.12)).table
    style_table(t, [1.42, 2.18, 2.22, 2.13], ["切分方式", "切的是什么", "需要的集合通信", "通信量（N 卡、数据量 D）"], [
        ["数据并行 DP", "Batch：每卡一份完整模型，各算各的", "反向后梯度 All-Reduce 求平均", "每卡收发 2(N−1)/N·D"],
        ["张量并行 TP", "单层权重矩阵按列 / 行拆开", "每层前向 2 次 + 反向 2 次 All-Reduce 激活", "量小、次数多，延迟敏感"],
        ["流水并行 PP", "按层切成多个阶段，分到各卡", "P2P Send / Recv 交接激活值", "每个 micro-batch 传一次"],
        ["ZeRO / FSDP", "优化器状态、梯度、权重再分片", "用前 All-Gather 权重，反向后 Reduce-Scatter 梯度", "约为 DP 的 1.5 倍，换 N 倍省内存"],
        ["专家并行 EP", "MoE 的专家分到不同卡", "All-to-All 分发与回收 Token", "每个 MoE 层 2 次 All-to-All"]], font_size=9.6)
    add_rect(s, 8.70, 1.40, 4.08, 5.48, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("primitives.png"), Inches(8.78), Inches(1.52), width=Inches(3.92))
    add_text(s, 8.80, 5.74, 3.88, 1.05, "四种核心集合通信原语（每一格 = 一张 GPU）\n集合 = 全员同步参与：只要有一张卡慢，其余的卡都得等。",
             size=10.6, color=TEXT_DARK, line_spacing=1.24)
    add_rect(s, 0.55, 5.74, 7.95, 1.14, fill_color=NAVY)
    add_text(s, 0.74, 5.80, 7.57, 1.02,
             "一句话：切分解决“放得下”，集合通信解决“算得对”——\n梯度要平均（All-Reduce）、权重要拼全（All-Gather）、结果要归并分发（Reduce-Scatter）、Token 要按专家互换（All-to-All）。",
             size=11.2, color=WHITE, bold=True, line_spacing=1.26, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "【第16页 · 2分钟】承上页：16 字节/参数导致单卡放不下，于是有了五种切分。关键点：无论怎么切，每张卡都只剩局部信息——DP 只有局部梯度、TP 只有局部输出、ZeRO 只有局部权重——必须靠集合通信把它们拼回“一张巨型 GPU”的数学等价。右边四个原语认清楚：All-Reduce 求和后每卡一份总和；All-Gather 每卡拿到全部；Reduce-Scatter 求和后每卡只留一片；All-to-All 互换。")

    # ---------------- 17 communication volume
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "07 · 通信量账本", "为什么需要 NVLink / InfiniBand，以及计算通信重叠", 17)
    add_rect(s, 0.55, 1.42, 6.45, 4.12, fill_color=WHITE, border_color=BORDER)
    s.shapes.add_picture(C("comm_time.png"), Inches(0.63), Inches(1.50), width=Inches(6.31))
    add_rect(s, 0.55, 5.66, 6.45, 1.22, fill_color=WHITE, border_color=BORDER)
    add_text(s, 0.74, 5.72, 6.07, 1.10,
             "算一笔账（理论下限，未计协议与拥塞开销）：\n• 7B 模型数据并行，BF16 梯度 D = 14 GB，N = 8 张卡\n• Ring All-Reduce 每卡收发 2(N−1)/N·D ≈ 24.5 GB\n• 换到 70B 模型直接乘 10：约 245 GB / 步",
             size=10.4, color=TEXT_DARK, line_spacing=1.24)
    add_rect(s, 7.20, 1.42, 5.58, 3.52, fill_color=WHITE, border_color=BORDER)
    add_text(s, 7.40, 1.52, 5.18, 0.32, "三条工程原则", size=13, color=TEXT_DARK, bold=True)
    add_bullets(s, 7.40, 1.92, 5.18, 2.94, [
        ("能不通信就不通信：", "梯度累积——本地连算 N 个 micro-batch 再做一次 All-Reduce，通信频率降为 1/N。"),
        ("必须通信就少通信、就近通信：", "TP / EP 放在同一台机器走 NVLink，DP / PP 跨机器走 InfiniBand / RoCE；梯度用 BF16 / FP8 传。"),
        ("通信与计算重叠：", "DP 边反向边 All-Reduce 梯度桶；PP 用大量 micro-batch 填满流水；FSDP 提前预取下一层参数。"),
    ], size=11.2, bullet_color=ORANGE, space_after=10)
    add_rect(s, 7.20, 5.08, 5.58, 1.80, fill_color=NAVY)
    add_text(s, 7.40, 5.16, 5.18, 1.64,
             "推理侧同理：大模型 TP 推理每生成一个 Token 都要做 All-Reduce；Prefill / Decode 分离部署要在机器之间搬运 KV Cache。\n\n结论：AI 集群 = 算力 × 显存带宽 × 互联带宽 的乘积，任何一块短板都会让昂贵的 GPU 空转等待。",
             size=10.8, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.26)
    add_notes(s, "【第17页 · 1.5分钟】同一次梯度同步：走 NVLink 不到 0.1 秒，走 200G IB 约 1 秒，走普通 25G 网线要 8 秒——比算一步还久，GPU 全在等。所以要做三件事：少通信、就近通信、通信和计算重叠。这就是 NCCL/HCCL 这些通信库和 NVLink、IB 网络存在的理由。")

    # ---------------- 18 AI infra
    s = prs.slides.add_slide(blank); set_bg(s, NAVY)
    add_header(s, "08 · AI 基础设施全景", "从一台 4 核 CPU 到现代 AI 基础设施", 18, dark=True)
    layers = [("L4 · 调度与可观测", "Kubernetes · GPU 池化与切分 · 弹性扩缩容 · 指标监控（TTFT / 每 Token 延迟 / 吞吐 / 成本）· KV Cache 多级卸载（HBM → 内存 → SSD）", PURPLE),
              ("L3 · 推理引擎与服务", "vLLM（PagedAttention + Continuous Batching）· SGLang（RadixAttention 前缀复用）· TensorRT-LLM · llama.cpp · Prefill / Decode 分离部署", TEAL),
              ("L2 · 并行、通信与算子库", "数据 / 张量 / 流水 / 专家并行 · ZeRO / FSDP 分片 · NCCL / HCCL / RCCL 集合通信 · FlashAttention · Triton / TVM 算子编译", BLUE),
              ("L1 · 异构算力与网络硬件", "GPU / NPU / TPU 与高带宽显存 HBM（数 TB/s，约为今天这台云主机实测带宽的 100 倍）· NVLink / NVSwitch · InfiniBand / RoCE 高速网络 · 端侧 CPU + NPU", ORANGE)]
    for i, (lt, ld, lc) in enumerate(layers):
        ly = 1.42 + i * 1.20
        add_rect(s, 0.55, ly, 12.23, 1.04, fill_color=NAVY_MID, border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2)
        add_rect(s, 0.55, ly, 2.85, 1.04, fill_color=lc, radius=False)
        add_text(s, 0.65, ly + 0.10, 2.65, 0.84, lt, size=13, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, 3.60, ly + 0.12, 9.00, 0.80, ld, size=11.5, color=RGBColor(0xE2, 0xE8, 0xF0), valign=MSO_ANCHOR.MIDDLE, line_spacing=1.26)
    add_rect(s, 0.55, 6.28, 12.23, 0.70, fill_color=RGBColor(0x1E, 0x3A, 0x8A), border_color=BLUE, border_pt=1.2)
    add_text(s, 0.80, 6.32, 11.72, 0.62,
             "回扣今天的实测：矩阵乘占 91%（→ 专用算力与张量并行）· Decode 卡在内存带宽（→ HBM、PagedAttention、Continuous Batching）· 训练 16 字节/参数（→ ZeRO / FSDP 分片 → 集合通信与高速互联）。谢谢，欢迎提问。",
             size=11.4, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.24)
    add_notes(s, "【第18页 · 1分钟 + Q&A】收尾：把今天在 CPU 上看到的三个现象对应到 AI Infra——矩阵乘占 91%，所以要专用算力；Decode 是带宽瓶颈，所以 GPU 配 HBM、引擎做 PagedAttention 和 Continuous Batching；训练 16 字节/参数放不下，所以有 ZeRO/FSDP 分片，进而需要集合通信和 NVLink/IB。")

    cp = prs.core_properties
    cp.title = "从零拆解大模型 CPU 推理：一个 Token 的诞生之旅"
    cp.subject = "Qwen2.5-0.5B 在云服务器纯 CPU 上的推理 / 内存实测，延伸到训练内存与集合通信"
    cp.author = "eaglell"
    cp.last_modified_by = "eaglell"
    cp.keywords = "LLM, CPU 推理, Embedding, KV Cache, Softmax, 内存带宽, 训练内存, 集合通信"
    cp.comments = "所有数据来自云服务器上的真实运行"
    from datetime import datetime
    now = datetime.now().replace(microsecond=0)
    cp.created, cp.modified, cp.revision = now, now, 1
    prs.save(OUT_PPTX)
    print(f"OK {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    make_charts()
    build()
