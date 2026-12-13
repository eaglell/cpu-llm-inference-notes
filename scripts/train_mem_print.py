#!/usr/bin/env python3
"""One real optimizer step (FP32 + AdamW) on CPU; print process memory at each stage."""
import gc, time, torch
from transformers import AutoModelForCausalLM
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

def rss():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":"); d[k] = int(v.strip().split()[0]) / 1024.0
    return round(d["VmRSS"], 1), round(d["VmHWM"], 1)

def reset_hwm():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")

torch.manual_seed(0)
torch.set_num_threads(4)
gen = torch.Generator().manual_seed(0)
tm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
tm.train(); tm.config.use_cache = False
gc.collect()
wmb = sum(p.numel() * p.element_size() for p in tm.parameters()) / 1048576
base = rss()[0]
print(f"=== 真实训练一步：进程内存 (Qwen2.5-0.5B · FP32 + AdamW · batch=1 · seq=128 · 4 线程) ===")
print(f"{'阶段':<34}{'RSS/峰值 (MB)':>16}   说明")
print(f"{'加载权重后常驻':<32}{base:>12.1f}   其中权重张量 {wmb:.1f} MB，其余为 PyTorch 运行时")
ids = torch.randint(0, 151000, (1, 128), generator=gen)
opt = torch.optim.AdamW(tm.parameters(), lr=1e-4)
rows = []
for it in (1, 2):
    opt.zero_grad(set_to_none=True); gc.collect(); idle, _ = rss(); reset_hwm()
    t0 = time.perf_counter(); out = tm(input_ids=ids, labels=ids); loss = out.loss
    tf = time.perf_counter() - t0; hwm_f = rss()[1]
    t0 = time.perf_counter(); loss.backward(); tb = time.perf_counter() - t0; hwm_b = rss()[1]
    t0 = time.perf_counter(); opt.step(); ts = time.perf_counter() - t0; hwm_s = rss()[1]; after = rss()[0]
    rows.append(dict(it=it, idle=idle, hwm_f=hwm_f, hwm_b=hwm_b, hwm_s=hwm_s, after=after, tf=tf, tb=tb, ts=ts, loss=float(loss)))
    del out, loss
gmb = sum(p.numel() * p.element_size() for p in tm.parameters() if p.grad is not None) / 1048576
omb = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v)) / 1048576
for r in rows:
    tag = "第 1 个 step" if r["it"] == 1 else "第 2 个 step（稳态）"
    print(f"--- {tag} ---")
    print(f"{'  前向传播峰值':<32}{r['hwm_f']:>12.1f}   需为反向保留激活值 (+{r['hwm_f']-r['idle']:.1f} MB)")
    print(f"{'  前向 + 反向传播峰值':<30}{r['hwm_b']:>12.1f}   梯度张量 {gmb:.1f} MB + 反向临时量")
    print(f"{'  optimizer.step() 常驻':<29}{r['after']:>12.1f}   Adam 一阶/二阶矩 {omb:.1f} MB")
    print(f"{'  耗时':<35}{'':>8}   前向 {r['tf']:.2f} s | 反向 {r['tb']:.2f} s | step {r['ts']:.2f} s | loss {r['loss']:.3f}")
peak = max(rows[1]["hwm_b"], rows[1]["hwm_s"])
print(f"稳态训练峰值 RSS {peak:.1f} MB ≈ 只加载权重时 {base:.1f} MB 的 {peak/base:.1f} 倍（模型状态 = 16 字节/参数）")
print("TRAIN_MEM_DONE")
