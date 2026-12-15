#!/usr/bin/env python3
"""Build the share deck from real cloud benchmark data (results.json + results_more.json).

12 pages, process-first:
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

# ---- restrained palette: near-black ink, one blue accent, hairlines ----
INK      = RGBColor(0x21, 0x25, 0x2B)
MUTED    = RGBColor(0x5B, 0x64, 0x70)
LINE     = RGBColor(0xD8, 0xDD, 0xE3)
BLUE     = RGBColor(0x25, 0x63, 0xEB)
BLUE_TNT = RGBColor(0xEE, 0xF3, 0xFE)
GRAY_TNT = RGBColor(0xF6, 0xF7, 0xF9)
ORANGE   = RGBColor(0xC2, 0x41, 0x0C)
WHITE    = RGBColor(0xFF, 0xFF, 0xFF)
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
    style_ax(ax, "24 层前向传播：末位 Token 激活范数演化 (实测)")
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
    ax1.set_title("「大模型推理的本质是」→ 下一个 Token 的 Top-10 分布 (实测)", fontsize=10.4, fontweight="bold", color="#0F172A", pad=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    l1, b1 = ax1.get_legend_handles_labels(); l2, b2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, b1 + b2, loc="upper right", fontsize=8, frameon=True, facecolor="white")
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, "top10.png"), dpi=220); plt.close()

    # 4. temperature
    top6 = top10[:6]
    lbl6 = [r["token"] for r in top6]
    ent = fs["entropy_bits"]
    fig, ax = plt.subplots(figsize=(6.3, 3.85), dpi=220); fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax, "温度对 Softmax 概率分布与信息熵的影响 (实测)")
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


# ---------------------------------------------------------------- slide helpers
def set_bg(slide, color=WHITE):
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = color

def rect(slide, x, y, w, h, fill=None, border=None, border_pt=1.0):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if border is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = border; s.line.width = Pt(border_pt)
    s.shadow.inherit = False
    return s

def text(slide, x, y, w, h, body, size=12, color=INK, bold=False, align=PP_ALIGN.LEFT,
         valign=MSO_ANCHOR.TOP, spacing=1.28, font=None, space_after=0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = valign
    for attr in ("margin_left", "margin_right"):
        setattr(tf, attr, Inches(0.02))
    tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
    for idx, line in enumerate(str(body).split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing
        if space_after:
            p.space_after = Pt(space_after)
        r = p.add_run(); r.text = line
        r.font.name = font or PPT_FONT; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return tb

def kv_lines(slide, x, y, w, h, items, size=11.5, gap=8, lead_color=INK, body_color=MUTED, spacing=1.30):
    """(lead, body) paragraphs: lead bold ink, body muted, no bullet glyphs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0.02); tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = spacing; p.space_after = Pt(gap)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run(); r1.text = lead
            r1.font.name = PPT_FONT; r1.font.size = Pt(size); r1.font.bold = True; r1.font.color.rgb = lead_color
            r2 = p.add_run(); r2.text = body
            r2.font.name = PPT_FONT; r2.font.size = Pt(size); r2.font.color.rgb = body_color
        else:
            r = p.add_run(); r.text = item
            r.font.name = PPT_FONT; r.font.size = Pt(size); r.font.color.rgb = body_color
    return tb

def is_ascii(s):
    return all(ord(c) < 128 for c in s)

def code_block(slide, x, y, w, lines, size=10.5, spacing=1.30, fill=GRAY_TNT, border=LINE):
    """Terminal-style block. ASCII lines use the mono font; CJK lines use Noto CJK."""
    h = 0.30 + 0.245 * len(lines)
    rect(slide, x, y, w, h, fill=fill, border=border, border_pt=0.75)
    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.10), Inches(w - 0.3), Inches(h - 0.18))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0); tf.margin_right = Inches(0); tf.margin_top = Inches(0); tf.margin_bottom = Inches(0)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = spacing
        r = p.add_run(); r.text = line
        r.font.name = MONO_FONT if is_ascii(line) else PPT_FONT
        r.font.size = Pt(size); r.font.color.rgb = INK
    return h

def picture(slide, path, x, y, w, frame=True):
    iw, ih = Image.open(path).size
    h = w * ih / iw
    if frame:
        rect(slide, x - 0.07, y - 0.07, w + 0.14, h + 0.14, fill=WHITE, border=LINE, border_pt=0.75)
    slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    return h

def caption(slide, x, y, w, txt, size=10, align=PP_ALIGN.LEFT):
    text(slide, x, y, w, 0.34, txt, size=size, color=MUTED, align=align, spacing=1.15)

def header(slide, page, kicker, title):
    text(slide, 0.6, 0.26, 11.0, 0.30, kicker, size=10.5, color=MUTED)
    text(slide, 0.6, 0.50, 12.1, 0.55, title, size=20, color=INK, bold=True)
    rect(slide, 0.6, 1.10, 12.13, 0.014, fill=LINE)
    text(slide, 11.85, 7.10, 0.9, 0.3, f"{page:02d} / {TOTAL}", size=10, color=MUTED, align=PP_ALIGN.RIGHT)

def notes(slide, txt):
    slide.notes_slide.notes_text_frame.text = txt

def style_table(table, col_widths, headers, rows, font_size=10.5, header_fill=GRAY_TNT, bold_first_col=True):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for c, h in enumerate(headers):
        cell = table.cell(0, c); cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = h; r.font.name = PPT_FONT; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = INK
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.cell(ri + 1, ci); cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT; p.line_spacing = 1.12
            r = p.add_run(); r.text = str(val); r.font.name = PPT_FONT; r.font.size = Pt(font_size - 0.5)
            r.font.bold = bold_first_col and ci == 0; r.font.color.rgb = INK if ci == 0 else MUTED


def build():
    prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    P, dc, sy, m2, tr = D2["params"], D2["decode"], D2["system"], D2["mem2"], D2["training"]
    tok, emb, fs, b1 = D1["tokenization"], D1["embedding"], D1["forward_and_softmax"], D1["benchmarks"]
    ma = {it["name"]: it for it in D2["module_attribution"]["items"]}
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

    # ============ 1. AI 全栈地图 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 1, "AI 全栈 · 从硬件到应用", "AI 全栈地图：这次实验站在哪一层")
    text(s, 0.6, 1.24, 12.1, 0.32,
         "大模型系统是分层的：每层都有专门的工程。本实验刻意只用一台普通 CPU 云主机 + PyTorch，把各层逐个对号入座。",
         size=11.5, color=MUTED)
    stack = [
        ("应用", "对话 / Agent / RAG / 代码助手", True, "本篇：终端里跑的对话脚本"),
        ("推理引擎", "vLLM · SGLang · llama.cpp（Continuous Batching · PagedAttention）", False, "未用，PyTorch 原生推理"),
        ("框架", "PyTorch · transformers", True, "eager 模式 + model.generate()"),
        ("编译器", "torch.compile · Triton · TVM · XLA", False, "未用，算子逐个解释执行"),
        ("算子库", "oneDNN · cuBLAS · FlashAttention · CUTLASS", True, "aten::mm 走 oneDNN GEMM"),
        ("集合通信", "NCCL / HCCL：All-Reduce · All-Gather · All-to-All", False, "单机，无通信"),
        ("网络", "RDMA（InfiniBand / RoCE）· NVLink", False, "单机，不涉及网络"),
        ("硬件", "GPU + HBM · NPU · CPU + DDR", True, "4 vCPU EPYC + DDR，实测约 12 GB/s"),
    ]
    y = 1.66
    for name, techs, used, mark in stack:
        rect(s, 0.6, y, 12.13, 0.60, fill=(BLUE_TNT if used else GRAY_TNT))
        text(s, 0.82, y + 0.06, 1.7, 0.48, name, size=12.5, color=INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
        text(s, 2.62, y + 0.06, 6.5, 0.48, techs, size=11.5, color=INK, valign=MSO_ANCHOR.MIDDLE)
        text(s, 9.3, y + 0.06, 3.3, 0.48, mark, size=11, color=(BLUE if used else MUTED), bold=used, valign=MSO_ANCHOR.MIDDLE)
        y += 0.66
    text(s, 0.6, y + 0.06, 12.1, 0.36,
         "回看这张图：单步 Decode 91% 的 CPU 时间花在「算子库」一层的矩阵乘上；没用到的那几层，正是后面每个优化方向所在的位置。",
         size=11.5, color=INK)
    notes(s, "【第1页 · 2分钟】先给一张地图，后面所有内容都能挂上去。本实验只用最底层的 CPU+DDR、算子库里的 oneDNN、PyTorch/transformers 框架和最上层的脚本；推理引擎、编译器、集合通信、RDMA 全部缺席——这不是缺陷，而是刻意把变量减到最少，看清一个 Token 到底怎么算出来的。")

    # ============ 2. 实验总览 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 2, "实验总览", "环境、输入输出，与从输入到输出的六步")
    kv_lines(s, 0.6, 1.32, 5.9, 3.4, [
        ("背景：", "不看公式推导。在一台没有 GPU 的云主机上，把生成一个词的全过程拆开，每一步测出真实耗时和内存。"),
        ("环境：", "AMD EPYC 7K62 · 4 vCPU（AVX2/FMA）· 15 GB DDR · Ubuntu 24.04 · PyTorch 2.15.0+cpu（eager，4 线程）"),
        ("模型：", "Qwen2.5-0.5B-Instruct：4.94 亿参数 · 24 层 · hidden 896 · GQA（14 Query / 2 KV 头）· SwiGLU 中间维 4864 · 词表 151,936"),
    ], size=11.5, gap=10)
    h_img = picture(s, TERM("01-terminal-trace.png"), 7.35, 1.34, 5.2)
    caption(s, 7.35, 1.40 + h_img, 5.2, "真实运行日志（按日志渲染的终端样式截图）", size=9.5)
    text(s, 0.6, 5.16, 12.1, 0.34,
         f"结果：首 Token {ttft:.0f} ms · 之后每 Token {fp32_ms:.0f} ms（{fp32_tps:.1f} tok/s）· 进程常驻约 2.3 GB · 单步 91% 的 CPU 时间是矩阵乘",
         size=12, color=INK, bold=True)
    steps = [("① 分词", "9 个字 → 5 个 Token"), ("② Embedding", "[1,5] → [1,5,896]"), ("③ 24 层前向", "注意力 + MLP"),
             ("④ LM Head", "[1,896] → [1,151936]"), ("⑤ Softmax", "15 万个分数 → 概率"), ("⑥ 采样·循环", "选词，拼回输入")]
    bx = 0.6
    for i, (t1, t2) in enumerate(steps):
        rect(s, bx, 5.56, 1.78, 1.02, fill=WHITE, border=LINE, border_pt=1.0)
        text(s, bx + 0.06, 5.68, 1.66, 0.34, t1, size=12, color=INK, bold=True, align=PP_ALIGN.CENTER)
        text(s, bx + 0.06, 6.05, 1.66, 0.44, t2, size=9.5, color=MUTED, align=PP_ALIGN.CENTER, spacing=1.1)
        if i < len(steps) - 1:
            text(s, bx + 1.78, 5.84, 0.27, 0.45, "→", size=15, color=MUTED, align=PP_ALIGN.CENTER)
        bx += 2.05
    text(s, 0.6, 6.76, 12.1, 0.3, "生成 24 个词 = 1 次 Prefill + 23 步 Decode 的循环。第 3 页起逐步展开。",
         size=10.5, color=MUTED)
    notes(s, f"【第2页 · 2分钟】交代三件事：在哪跑（4 核 CPU、15 GB、PyTorch eager）、进出是什么（5 个 Token 进，24 个 Token 出，{fp32_tps:.1f} tok/s）、以及六步流程图——这就是后面每页的目录。右边是真实运行日志。")

    # ============ 3. 过程① 分词 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 3, "过程 ① / 六", "分词：文本怎么变成整数 ID")
    kv_lines(s, 0.6, 1.32, 6.3, 1.9, [
        ("这一步：", f"「{tok['prompt']}」9 个汉字切成 {tok['seq_len']} 个 Token，查表得到整数 ID，张量形状 [1, {tok['seq_len']}]（int64）。"),
        ("纯字符串处理：", "不进神经网络，耗时相对前向传播可以忽略；但它决定了后面所有步骤的工作量。"),
    ], size=11.5, gap=8)
    cx = 0.6
    for i, (tstr, tid) in enumerate(zip(tok["tokens"], tok["token_ids"])):
        rect(s, cx, 3.0, 1.12, 0.98, fill=WHITE, border=LINE, border_pt=1.0)
        text(s, cx, 3.10, 1.12, 0.40, f"「{tstr}」", size=14, color=INK, bold=True, align=PP_ALIGN.CENTER)
        text(s, cx, 3.56, 1.12, 0.32, str(tid), size=10, color=MUTED, align=PP_ALIGN.CENTER)
        cx += 1.22
    kv_lines(s, 0.6, 4.28, 6.3, 2.7, [
        ("Byte-level BPE：", "高频组合并成整 Token（「的本质」是一个）；生僻字按 UTF-8 字节兜底，不会出现未知词。"),
        ("ID 没有语义：", "26288 和 104949 的大小关系不代表词义远近，ID 只是查表的页码——所以下一步必须做 Embedding。"),
    ], size=11.5, gap=8)
    text(s, 7.3, 1.32, 5.4, 0.3, "对话模板：Instruct 模型真正吃进的输入", size=12, color=INK, bold=True)
    code_block(s, 7.3, 1.72, 5.4, [
        "<|im_start|>user",
        "用一句话解释什么是大模型推理<|im_end|>",
        "<|im_start|>assistant",
    ], size=10.5)
    kv_lines(s, 7.3, 3.15, 5.4, 3.8, [
        ("模板的代价：", "1 句话从裸文本变成 36 个输入 Token（实测）；角色标记、结束符都算 Token。"),
        ("不套模板会怎样：", "模型按纯文本续写，输出像网页语料拼接，完全不是对话——Instruct 模型必须配模板用。"),
        ("词表大小的权衡：", "151,936 个 Token 覆盖中英与代码，压缩率高，但 Embedding / LM Head 也跟着变大（第 4、7 页可见代价）。"),
        ("Token 是计量单位：", "API 计费、32K 上下文上限都按 Token 数算，不按字数。"),
    ], size=11.5, gap=9)
    notes(s, "【第3页 · 1.5分钟】分词是把字符串变成模型能处理的整数序列。重点两件事：BPE 的合并规则（「的本质」一个 Token）和对话模板——同一个模型，套不套模板输出风格完全不同，Instruct 模型必须套模板。")

    # ============ 4. 过程② Embedding ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 4, "过程 ② / 六", "Embedding：从 ID 到 896 维语义向量")
    kv_lines(s, 0.6, 1.32, 6.4, 1.75, [
        ("这一步：", "按 ID 从查表矩阵 W_emb ∈ R^(151,936 × 896) 里取出对应的一行：[1, 5] → [1, 5, 896]，没有任何乘法。"),
        ("量级：", f"这张表 {emb['weight_mb_fp32']:.0f} MB（FP32）、{P['embedding']/1e8:.2f} 亿参数，占全模型的 {P['embedding_pct']:.1f}%。"),
    ], size=11.5, gap=8)
    rows = [[f"pos {e['pos']}", f"「{e['token']}」", str(e["token_id"]),
             "[" + ", ".join(f"{v:+.4f}" for v in e["first6"][:4]) + ", …]", f"{e['l2_norm']:.3f}"] for e in emb["samples"]]
    t = s.shapes.add_table(6, 5, Inches(0.6), Inches(3.1), Inches(6.4), Inches(2.5)).table
    style_table(t, [0.72, 1.05, 1.0, 2.6, 0.85], ["位置", "Token", "ID", "向量前 4 维（实测值）", "‖v‖₂"], rows, font_size=10)
    caption(s, 0.6, 5.72, 6.4, "「大」的向量：前 4 维 [-0.0081, +0.0041, +0.0260, +0.0012]，模长 0.494 —— 稠密、幅度很小")
    kv_lines(s, 7.3, 1.32, 5.4, 5.4, [
        ("为什么不用 One-Hot：", "15 万维稀疏向量彼此正交，表达不了「推理」和「逻辑」更相近；896 维稠密向量把语义装进向量距离里。"),
        ("和 LM Head 共享：", "tie_word_embeddings=True，实测两张矩阵 data_ptr 相同——省下 519 MB，输出层复用输入层的表。"),
        ("位置信息不在这里加：", "GPT-2 在入口加位置向量；Qwen2.5 / Llama 改用 RoPE，在每层注意力里旋转注入（第 5 页）。"),
        ("小模型的参数结构：", "0.5B 模型光词表就占 27.6%；模型越大这个比例越低——小模型的钱都花在字典上。"),
    ], size=11.5, gap=10)
    notes(s, "【第4页 · 1.5分钟】Embedding 就是查表：ID 是行号，取出来的 896 维向量才是模型的「词义」。左边表格是真实权重数值。顺带说清两件事：和 LM Head 权重共享（省一份 519 MB）、位置信息不在这一步加。")

    # ============ 5. 过程③上 注意力 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 5, "过程 ③ / 六 · 前向传播（上）", "注意力：回头看不重要，重要的是只准看过去")
    h1 = picture(s, C("kv_cache.png"), 0.67, 1.40, 6.2)
    caption(s, 0.6, 1.47 + h1, 6.4, "关闭 KV Cache：每多生成一个词，重算整段序列；开启后单步稳定")
    text(s, 0.6, 5.62, 6.4, 1.4,
         "每层的结构：RMSNorm → Q/K/V 投影 + RoPE → 注意力 → 残差相加 → RMSNorm → MLP → 残差相加，同样的块堆 24 次。\n注意力里真正做打分/加权的内核只占单步 7.1%——大头在投影（第 10 页拆账）。",
         size=11, color=MUTED, spacing=1.3)
    kv_lines(s, 7.3, 1.32, 5.4, 5.6, [
        ("GQA 分组查询：", "14 个 Query 头共享 2 个 KV 头。KV Cache 体积和读取量直接缩小 7 倍——这是 Qwen2.5 能塞进小内存的关键设计。"),
        ("RoPE 旋转位置编码：", "把 Q、K 每两维按位置旋转，打分只依赖相对距离；因果掩码保证位置 t 只能看 ≤ t 的词，不会偷看未来。"),
        ("KV Cache 实测：", "每个 Token 缓存 2 × 24 层 × 2 头 × 64 维 × 4 B = 24 KB。关掉它，单步延迟从 193 ms 涨到 370 ms；开着稳定在 152 ms。24 个 Token 总耗时 6.84 s → 3.71 s（1.85×）。"),
        ("长上下文的代价：", "KV Cache 随上下文线性增长：32K 上下文单请求就是 768 MB——长文本和并发场景的内存大头。"),
    ], size=11.5, gap=10)
    notes(s, "【第5页 · 2.5分钟】注意力机制的三个关键词：GQA（省 KV）、RoPE（相对位置）、因果掩码（只看过去）。左图是 KV Cache 开关的实测对比——它是「用内存换计算」的最直白证据，24 KB/Token 这个数后面内存页还要用。")

    # ============ 6. 过程③下 MLP 与 24 层 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 6, "过程 ③ / 六 · 前向传播（下）", "MLP：参数和耗时的真正大头")
    h1 = picture(s, C("layer_l2.png"), 0.67, 1.40, 6.2)
    caption(s, 0.6, 1.47 + h1, 6.4, "残差流一路膨胀：末位 Token 的隐藏状态范数 0.40 → 79.3（第 22 层）")
    text(s, 0.6, 5.62, 6.4, 1.4,
         "SwiGLU：down( SiLU(gate(x)) ⊙ up(x) )，896 → 4864 → 896。单层 MLP 1307 万参数，占单层的 87.7%。\n每层入口的 RMSNorm 把膨胀的残差流拉回稳定尺度——没有它，24 层早就数值失控了。",
         size=11, color=MUTED, spacing=1.3)
    kv_lines(s, 7.3, 1.32, 5.4, 5.6, [
        ("参数在哪：", "注意力一层只有 184 万参数，MLP 有 1307 万。24 层 MLP 合计 3.1 亿参数——知识主要存在 MLP 里。"),
        ("耗时也在哪：", "MLP 三个投影占单步 Decode 54.2%（85.9 / 158.5 ms），是注意力投影的 5.5 倍——第 10 页专门拆这笔账。"),
        ("Prefill vs Decode：", "同样算一个 Token：批量 Prefill 每个只要 8.8 ms，逐个 Decode 要 152 ms，差 17 倍。前者是矩阵×矩阵（GEMM），后者是向量×矩阵（GEMV）。"),
        ("Prefill 吃满算力：", "S=2048 的 Prompt 一次算完 18 s，折合 113 GFLOP/s，达到这台机器实测峰值（134）的 84%——CPU 并不弱，是 Decode 用不上它。"),
    ], size=11.5, gap=10)
    notes(s, "【第6页 · 2分钟】MLP 是参数大户也是耗时大户。左图的范数演化解释了为什么每层前要 RMSNorm。右下两个数字（8.8 ms vs 152 ms）先埋下伏笔：同样的数学，批量算和逐个算差 17 倍，这是后面所有优化讨论的根。")

    # ============ 7. 过程④ LM Head ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 7, "过程 ④ / 六", "LM Head：896 维向量对 15 万个词打分")
    kv_lines(s, 0.6, 1.32, 6.3, 3.4, [
        ("这一步：", "最终 RMSNorm 后的隐藏向量 [1, 896]，乘上词表矩阵的转置 W_vocabᵀ（896 × 151,936），得到 15 万个分数（Logits）。"),
        ("它不便宜：", "一次投影 = 1.36 亿次乘加、完整读一遍 519 MB 权重。实测 35.5 ms，占单步 Decode 的 22.4%，仅次于 MLP。"),
        ("和 Embedding 同一张表：", "输入时查行、输出时乘转置——一张 519 MB 的矩阵用两次。"),
    ], size=11.5, gap=10)
    text(s, 0.6, 4.62, 6.3, 1.8,
         "词表大小直接决定这一步的成本：151,936 × 896 × 4 B = 519 MB，每生成一个词都要从内存完整读一遍。\n工程上可以只对候选子集打分或对词表量化来省这一步（本实验未做，PyTorch 原生实现对全词表计算）。",
         size=11, color=MUTED, spacing=1.3)
    text(s, 7.3, 1.32, 5.4, 0.3, "这一步的真实输出（Top-5 Logits）", size=12, color=INK, bold=True)
    top5 = fs["top10"][:5]
    code_block(s, 7.3, 1.70, 5.4, ["Logits 范围 [-11.78, 15.81]"] + [
        f"#{r['rank']}  {r['token']!s:<6} {r['logit']:.3f}" for r in top5
    ] + ["…（共 151,936 个分数）"], size=11)
    text(s, 7.3, 3.85, 5.4, 2.8,
         "前两名「基于」和「将」只差 0.21——模型对下一个词远谈不上确定。\n\n这 15 万个分数不是概率（可正可负、不归一），要变成「每个词的可能性」，得经过下一步的 Softmax。",
         size=11.5, color=MUTED, spacing=1.32)
    notes(s, "【第7页 · 1.5分钟】LM Head 常被忽略，但它占单步 22%。强调两点：它和输入 Embedding 是同一张矩阵；它的输出是 15 万个原始分数，不是概率。前两名分差只有 0.21，为下一页「为什么需要采样策略」做铺垫。")

    # ============ 8. 过程⑤ Softmax ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 8, "过程 ⑤ / 六", "Softmax：把分数变成概率分布")
    h1 = picture(s, C("top10.png"), 0.67, 1.40, 6.2)
    caption(s, 0.6, 1.47 + h1, 6.4, "Top-1 只有 6.69%，前 10 名合计 32.78%——剩下 67% 的概率散在长尾里")
    kv_lines(s, 0.6, 5.62, 6.4, 1.5, [
        ("为什么要减最大值：", "exp 增长太快，Logit 超过 11 就会溢出成 inf；先减 z_max 再 exp，结果数学上完全等价，数值上安全。"),
    ], size=11.5, gap=6)
    kv_lines(s, 7.3, 1.32, 5.4, 2.2, [
        ("Softmax 做两件事：", "① 保序且总和为 1，变成合法概率；② 指数放大差距，让高分候选快速拉开。"),
        ("温度 T：", "用 z / T 缩放再 Softmax。同一组 Logits，T 从 1.5 降到 0.3：「基于」从 1.58% 涨到 50.51%，分布熵从 11.77 降到 2.20 bits。"),
    ], size=11.5, gap=10)
    h2 = picture(s, C("temp.png"), 7.37, 3.30, 5.3)
    caption(s, 7.3, 3.37 + h2, 5.4, "温度只改变分布的「尖锐程度」，不改变排名")
    notes(s, "【第8页 · 2分钟】Softmax 把 15 万个分数变成概率分布。左图重点：Top-1 才 6.69%，模型远不「确定」——所以才有下一页的采样策略。右图温度的作用：T 越低分布越尖，T→0 就退化成贪心。减最大值是工程细节但必讲，FP16 下 z>11 就溢出。")

    # ============ 9. 过程⑥ 采样与循环 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 9, "过程 ⑥ / 六", "采样与自回归循环：选一个词，再从头来过")
    rect(s, 0.6, 1.30, 12.13, 0.52, fill=GRAY_TNT)
    text(s, 0.78, 1.36, 11.8, 0.4, "HuggingFace 的真实执行顺序：Logits → 重复惩罚 → ÷ 温度 → Top-K 截断 → Top-P 截断 → Softmax → 按概率抽样",
         size=11.5, color=INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 2.02, 6.4, 0.3, "同一提示词、五组超参数的真实输出（每组只采 1 次，看趋势不下结论）", size=11, color=MUTED)
    hp_labels = {
        "Greedy (贪心解码)": "Greedy（贪心）",
        "低温采样 (T=0.2, top_p=0.9)": "低温 T=0.2 · top_p=0.9",
        "均衡采样 (T=0.8, top_k=50, top_p=0.9)": "均衡 T=0.8 · top_k=50",
        "高温发散 (T=1.5, top_k=50)": "高温 T=1.5 · top_k=50",
        "重复惩罚 (T=0.8, rep_penalty=1.3)": "重复惩罚 1.3",
    }
    hp_y = 2.42
    for i, item in enumerate(D1["hyperparameters"]):
        rect(s, 0.6, hp_y, 6.4, 0.72, fill=(GRAY_TNT if i % 2 else WHITE))
        text(s, 0.72, hp_y + 0.05, 2.7, 0.30, hp_labels.get(item["name"], item["name"]), size=10, color=INK, bold=True)
        out = item["output"].replace("大模型推理的本质是", "")
        text(s, 0.72, hp_y + 0.36, 6.2, 0.32, out[:34] + ("…" if len(out) > 34 else ""), size=9.5, color=MUTED)
        hp_y += 0.76
    kv_lines(s, 7.3, 2.10, 5.4, 4.9, [
        ("自回归循环：", "选出「基于」，拼回输入末尾，回到第 ① 步再算。生成 24 个词 = 1 次 Prefill + 23 步 Decode，每步都要过完这六步。"),
        ("两种负载：", "Prefill 一次算完整段 Prompt（GEMM，吃算力，84% 峰值利用率）；Decode 每步只算 1 个词（GEMV，吃内存带宽）。"),
        ("超参数怎么选：", "温度越高越发散（T=1.5 开始跑偏）；重复惩罚能治复读；代码/数学建议低温。每组只测 1 次，只能看趋势。"),
        ("采样的自由度：", "6.69% 的 Top-1 意味着同一句话每次生成可能不同——温度、Top-K、Top-P 就是在这个分布上调节「发散 vs 稳定」。"),
    ], size=11.5, gap=10)
    notes(s, "【第9页 · 2分钟】采样策略本身不贵，贵的是它前面的六步——所以引擎要靠批处理摊成本。左边五组输出说明超参数的真实影响；右边点出全书主旨：Decode 是逐词循环，每步只算一个词，这个「逐个」就是慢的根源。")

    # ============ 10. 为什么慢 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 10, "合起来看 · 性能", "为什么慢：一步 Decode 的时间与字节账")
    h1 = picture(s, C("module_attr.png"), 0.67, 1.40, 6.1)
    caption(s, 0.6, 1.47 + h1, 6.3, "MLP 投影 54.2% + LM Head 22.4% + 注意力投影 9.8% —— 全是矩阵乘")
    h2 = picture(s, C("decode_bytes.png"), 7.05, 1.40, 5.6)
    caption(s, 6.98, 1.47 + h2, 5.75, "权重减半，耗时几乎等比下降——Decode 在「读权重」，不在「算数」")
    kv_lines(s, 0.6, 5.60, 12.1, 1.5, [
        ("证据一：", f"换精度只减字节：FP32 → BF16 → INT8 权重 1.88 → 0.94 → 0.47 GB，耗时 {fp32_ms:.0f} → {bf16_ms:.0f} → {int8_ms:.0f} ms 几乎等比（{fp32_tps:.1f} → {bf16_tps:.1f} → {int8_tps:.1f} tok/s）。"),
        ("证据二：", f"加线程没用：FP32 下 1 / 2 / 4 线程 = {dc['fp32_t1']['median_ms']:.0f} / {dc['fp32_t2']['median_ms']:.0f} / {dc['fp32_t4']['median_ms']:.0f} ms；单独测 GEMV 带宽 {sy['gemv256MB_t1_gbps']:.1f} / {sy['gemv256MB_t2_gbps']:.1f} / {sy['gemv256MB_t4_gbps']:.1f} GB/s，同样持平——瓶颈是内存通道，不是算力。"),
        ("证据三：", f"算力大量闲置：Decode 只跑出 {decode_gflops:.1f} GFLOP/s（实测峰值 {sy['peak_fp32_gemm_t4_gflops']:.0f} 的 {decode_gflops/sy['peak_fp32_gemm_t4_gflops']*100:.1f}%）。算术强度 0.5 FLOP/B，远低于本机平衡点 {ridge:.1f} —— 访存受限：Decode 耗时 ≈ 权重字节数 ÷ 12 GB/s。"),
    ], size=11.5, gap=7)
    notes(s, f"【第10页 · 2.5分钟】把前面六步合起来算总账：单步 {D2['module_attribution']['total_ms_per_step']:.0f} ms 里 91% 是矩阵乘，矩阵乘的耗时又几乎等于读权重的时间。三条证据指向同一个结论：Decode 是带宽瓶颈。第 1 页地图上没用到的层——量化好的引擎内核、批处理、专用指令集——全部对应这里的空间。")

    # ============ 11. 延伸：训练内存与集合通信 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 11, "延伸 · 从这台机器到 GPU 集群", "训练要多 4 倍内存，多卡必须通信")
    text(s, 0.6, 1.28, 12.1, 0.62,
         "推理只放权重；训练还要同时放梯度 + Adam 一阶/二阶矩，模型状态 = 16 字节/参数：0.5B ≈ 7.9 GB，7B = 112 GB，70B = 1.12 TB。\n单卡放不下，只能切到多卡；每张卡只剩局部信息，必须靠集合通信把模型「拼回来」。",
         size=11.5, color=INK, spacing=1.32)
    h1 = picture(s, C("mem_train.png"), 0.67, 2.18, 6.3)
    caption(s, 0.6, 2.25 + h1, 6.4, f"同一台机器实测：推理常驻 2.3 GB，训练一步峰值 {tr['iter2']['peak_fwd_bwd_mb']/1000:.2f} GB；梯度检查点：S=512 前向临时内存 1997 → 752 MB（-62%），反向多算 27%")
    h2 = picture(s, C("comm_time.png"), 7.35, 2.18, 5.3)
    caption(s, 7.28, 2.25 + h2, 5.45, "7B 梯度同步（BF16 14 GB，8 卡 Ring）：NVLink 0.08 s / 200G IB 约 1 s / 25G 以太网约 8 s（理论下限）")
    text(s, 0.6, 6.35, 12.1, 0.6,
         "切法与通信一一对应：数据并行 → All-Reduce · 张量并行 → 层内 All-Reduce · 流水并行 → P2P · ZeRO/FSDP → All-Gather + Reduce-Scatter · 专家并行 → All-to-All",
         size=11, color=MUTED, spacing=1.3)
    notes(s, "【第11页 · 2分钟】一页收束两件事：为什么训练比推理吃内存（16 字节/参数，本机实测 2.3 → 9.35 GB），以及放不下之后为什么需要集合通信（每卡只剩局部信息）。通信量的账：7B 模型一次梯度同步在普通以太网上要 8 秒，比算一步还久——这就是 NVLink / IB / NCCL 存在的理由。")

    # ============ 12. 复现与一键部署 ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, 12, "复现", "自己跑一遍：环境、脚本与一键部署")
    text(s, 0.6, 1.30, 6.5, 0.3, "环境准备（任何 x86_64 Linux，4 核 / 15 GB 内存即可）", size=12, color=INK, bold=True)
    code_block(s, 0.6, 1.68, 6.5, [
        "python3 -m venv venv && source venv/bin/activate",
        "pip install torch --index-url https://download.pytorch.org/whl/cpu",
        "pip install transformers",
        "export HF_ENDPOINT=https://hf-mirror.com   # 模型约 1 GB，可选",
        "python scripts/trace_cpu_inference.py      # 第 3~9 页的全部数据",
    ], size=10)
    text(s, 0.6, 3.45, 6.5, 0.3, "脚本与产物（按顺序运行）", size=12, color=INK, bold=True)
    t = s.shapes.add_table(6, 2, Inches(0.6), Inches(3.82), Inches(6.5), Inches(2.9)).table
    style_table(t, [2.6, 3.9], ["脚本", "产出"], [
        ["trace_cpu_inference.py", "results.json：分词、Top-10、KV Cache、超参数、算子画像"],
        ["bench_more.py", "线程 / 精度 / INT8、模块级耗时、推理内存、带宽与峰值算力"],
        ["bench_training.py · bench_mem2.py", "训练内存、激活值统计、梯度检查点对比"],
        ["build_ppt.py", "charts/ 全部图表 + 本 PPT"],
        ["data/*.json", "所有原始测量数据，文中数字 100% 可追溯"],
    ], font_size=10)
    rect(s, 7.6, 1.68, 5.1, 1.7, fill=BLUE_TNT)
    text(s, 7.85, 1.90, 4.6, 0.5, "一键部署", size=17, color=BLUE, bold=True)
    text(s, 7.85, 2.48, 4.6, 0.8, "脚本已就绪，托管地址待补：\n[ 链接待补充 ]", size=12, color=INK, spacing=1.3)
    kv_lines(s, 7.6, 3.70, 5.1, 3.2, [
        ("一台机器够吗：", "够了。本篇全部数据来自一台 4 vCPU / 15 GB 的普通云主机，没有 GPU。"),
        ("测量方法：", "多种配置交错轮换取中位数；进程内存读 /proc/self/status；激活值用 saved_tensors_hooks 精确统计。"),
        ("完整解读：", "README.md 按同样顺序展开，每个数字都能追溯到 data/ 里的字段。"),
    ], size=11.5, gap=10)
    notes(s, "【第12页 · 1分钟】收尾：所有内容都可复现。五个脚本按顺序跑，data/ 里是原始 JSON，README 有完整解读。一键部署地址公开托管后补上。谢谢，欢迎提问。")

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
