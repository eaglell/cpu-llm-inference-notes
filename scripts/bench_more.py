#!/usr/bin/env python3
"""Rigorous follow-up benchmarks on the cloud CPU server (all results saved incrementally):
   A. parameter breakdown        B. decode thread/dtype/INT8 scaling (interleaved, medians)
   C. module-level time attribution + op shapes   D. inference memory (weights / KV cache / activations)
   E. memory bandwidth, GEMV, peak GEMM           F. training memory (grads, Adam, activations, checkpointing)
"""
import gc, json, os, statistics, time
import torch, torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = os.path.expanduser("~/cpu-llm-demo/results_more.json")
res = {}
def save():
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)

def rss():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":")
            d[k] = int(v.strip().split()[0]) / 1024.0
    return round(d["VmRSS"], 1), round(d["VmHWM"], 1)

def reset_hwm():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
prompt_ids = tok("大模型推理的本质是", return_tensors="pt")["input_ids"]

# ============================ A. parameters ============================
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
cfg = model.config
l0 = model.model.layers[0]
emb_n = model.model.embed_tokens.weight.numel()
tot = sum(p.numel() for p in model.parameters())
l0d = {n: p.numel() for n, p in l0.named_parameters()}
mlp_n = l0d["mlp.gate_proj.weight"] + l0d["mlp.up_proj.weight"] + l0d["mlp.down_proj.weight"]
attn_n = sum(v for k, v in l0d.items() if k.startswith("self_attn") and k.endswith("weight"))
attn_b = sum(v for k, v in l0d.items() if k.startswith("self_attn") and k.endswith("bias"))
l0t = sum(l0d.values())
res["params"] = {
    "total": tot, "embedding": emb_n, "embedding_pct": round(emb_n / tot * 100, 2),
    "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", None)),
    "lm_head_is_embedding": model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
    "layer0": l0d, "layer0_total": l0t,
    "mlp_per_layer": mlp_n, "attn_weights_per_layer": attn_n, "attn_biases_per_layer": attn_b,
    "mlp_share_of_layer_pct": round(mlp_n / l0t * 100, 2),
    "mlp_share_of_non_embedding_pct": round(mlp_n * 24 / (tot - emb_n) * 100, 2),
    "non_embedding": tot - emb_n,
}
save()
print("A done:", json.dumps(res["params"]))

# ============================ B. decode scaling ============================
def decode_run(mdl, nsteps=8, warm=3):
    with torch.no_grad():
        t0 = time.perf_counter(); out = mdl(input_ids=prompt_ids, use_cache=True)
        ttft = (time.perf_counter() - t0) * 1000
        kv = out.past_key_values
        nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        for _ in range(warm):
            out = mdl(input_ids=nt, past_key_values=kv, use_cache=True); kv = out.past_key_values
            nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ts = []
        for _ in range(nsteps):
            t0 = time.perf_counter()
            out = mdl(input_ids=nt, past_key_values=kv, use_cache=True)
            ts.append((time.perf_counter() - t0) * 1000)
            kv = out.past_key_values
            nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    return ts, ttft

m16 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).eval()
qdyn = getattr(getattr(torch.ao, 'quantization', None) or torch.ao.nn.quantization, 'quantize_dynamic')
q8 = qdyn(model, {nn.Linear}, dtype=torch.qint8).eval()
configs = [("fp32", 1, model), ("fp32", 2, model), ("fp32", 4, model),
           ("bf16", 1, m16), ("bf16", 4, m16), ("int8_dyn", 1, q8), ("int8_dyn", 4, q8)]
acc = {f"{n}_t{t}": [] for n, t, _ in configs}
tacc = {k: [] for k in acc}
for rnd in range(4):
    for name, thr, mdl in configs:
        torch.set_num_threads(thr)
        ts, ttft = decode_run(mdl)
        acc[f"{name}_t{thr}"] += ts
        tacc[f"{name}_t{thr}"].append(ttft)
torch.set_num_threads(4)
res["decode"] = {}
for k in acc:
    med = statistics.median(acc[k])
    res["decode"][k] = {"median_ms": round(med, 2), "p25_ms": round(statistics.quantiles(acc[k], n=4)[0], 2),
                        "p75_ms": round(statistics.quantiles(acc[k], n=4)[2], 2), "min_ms": round(min(acc[k]), 2),
                        "tok_s": round(1000.0 / med, 2), "ttft_median_ms": round(statistics.median(tacc[k]), 1), "n": len(acc[k])}
save()
print("B done:", json.dumps(res["decode"]))

# ============================ C. module attribution + op shapes ============================
targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "self_attn", "mlp",
           "input_layernorm", "post_attention_layernorm", "rotary_emb", "embed_tokens", "lm_head", "model.norm"}
acc_t = {}
starts = {}
def pre_hook(name):
    def h(mod, args):
        starts[name] = time.perf_counter()
    return h
def post_hook(name):
    def h(mod, args, out):
        key = name.rsplit(".", 1)[-1]
        acc_t[key] = acc_t.get(key, 0.0) + (time.perf_counter() - starts.pop(name))
    return h
handles = []
for name, mod in model.named_modules():
    if name.rsplit(".", 1)[-1] in targets:
        handles.append(mod.register_forward_pre_hook(pre_hook(name)))
        handles.append(mod.register_forward_hook(post_hook(name)))
NSTEPS = 12
with torch.no_grad():
    out = model(input_ids=prompt_ids, use_cache=True)
    kv = out.past_key_values
    nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    for _ in range(3):
        out = model(input_ids=nt, past_key_values=kv, use_cache=True); kv = out.past_key_values
        nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    acc_t.clear()
    t_all0 = time.perf_counter()
    for _ in range(NSTEPS):
        out = model(input_ids=nt, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    total_ms = (time.perf_counter() - t_all0) * 1000 / NSTEPS
for h in handles:
    h.remove()
per = {k: v * 1000 / NSTEPS for k, v in acc_t.items()}
attn_proj = per.get("q_proj", 0) + per.get("k_proj", 0) + per.get("v_proj", 0) + per.get("o_proj", 0)
mlp_proj = per.get("gate_proj", 0) + per.get("up_proj", 0) + per.get("down_proj", 0)
core = {
    "MLP 投影 (gate/up/down)": mlp_proj,
    "注意力 Q/K/V/O 投影": attn_proj,
    "注意力核心 (QKᵀ/Softmax/×V + 缓存读写)": per.get("self_attn", 0) - attn_proj - per.get("rotary_emb", 0),
    "RoPE 位置旋转": per.get("rotary_emb", 0),
    "MLP 逐元素 (SiLU 门控/相乘)": per.get("mlp", 0) - mlp_proj,
    "RMSNorm ×2/层": per.get("input_layernorm", 0) + per.get("post_attention_layernorm", 0),
    "Embedding 查表": per.get("embed_tokens", 0),
    "最终 RMSNorm": per.get("model.norm", 0),
    "LM Head 词表投影": per.get("lm_head", 0),
}
core["其他 (层调度/残差相加/KV 拼接等)"] = max(0.0, total_ms - sum(core.values()))
res["module_attribution"] = {"total_ms_per_step": round(total_ms, 2),
                             "items": sorted([{"name": k, "ms": round(v, 2), "pct": round(v / total_ms * 100, 2)} for k, v in core.items()],
                                             key=lambda x: -x["ms"])}
save()
print("C done:", json.dumps(res["module_attribution"], ensure_ascii=False))

from torch.profiler import profile, ProfilerActivity
with torch.no_grad():
    out = model(input_ids=prompt_ids, use_cache=True); kv = out.past_key_values
    nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(3):
            out = model(input_ids=nt, past_key_values=kv, use_cache=True); kv = out.past_key_values
            nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
rows = []
for e in prof.key_averages(group_by_input_shape=True):
    if e.key in ("aten::mm", "aten::addmm", "aten::matmul", "aten::_scaled_dot_product_flash_attention_for_cpu", "aten::bmm", "aten::baddbmm"):
        rows.append({"op": e.key, "shapes": [list(s) for s in (e.input_shapes or [])], "calls": e.count,
                     "self_ms": round(e.self_cpu_time_total / 1000, 2)})
rows.sort(key=lambda r: -r["self_ms"])
res["op_shapes"] = rows[:14]
save()
print("C2 done (op shapes)")

# ============================ D. inference memory ============================
torch.set_num_threads(4)
r_after_import = rss()
b0, _ = rss()
mem = {"rss_after_import_and_two_models": r_after_import}
del m16, q8; gc.collect()
base, _ = rss()
mem["baseline_with_fp32_model_mb"] = base
res["mem_inference"] = mem
save()

# KV cache growth (exact bytes) + RSS growth for 200 decode tokens
with torch.no_grad():
    out = model(input_ids=prompt_ids, use_cache=True); kv = out.past_key_values
    nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    def kv_bytes(cache):
        tot = 0
        layers = getattr(cache, "layers", None)
        if layers is not None:
            for layer in layers:
                for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                    if t is not None:
                        tot += t.numel() * t.element_size()
        else:
            for arr in (cache.key_cache, cache.value_cache):
                for t in arr:
                    if t is not None:
                        tot += t.numel() * t.element_size()
        return tot
    r_start, _ = rss()
    pts = []
    for step in range(1, 201):
        out = model(input_ids=nt, past_key_values=kv, use_cache=True); kv = out.past_key_values
        nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        if step in (1, 50, 100, 200):
            pts.append({"step": step, "kv_mb": round(kv_bytes(kv) / 1048576, 3), "rss_mb": rss()[0]})
    del out, kv; gc.collect()
mem["kv_growth"] = pts
mem["kv_bytes_per_token_fp32"] = round((pts[-1]["kv_mb"] - pts[0]["kv_mb"]) * 1048576 / (pts[-1]["step"] - pts[0]["step"]), 0)
save()

# Prefill activation peaks for several sequence lengths (no_grad), with and without cache
gen = torch.Generator().manual_seed(0)
prefill = []
for S in (128, 512, 2048):
    ids_s = torch.randint(0, 151000, (1, S), generator=gen)
    gc.collect(); idle, _ = rss(); reset_hwm()
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(input_ids=ids_s, use_cache=True)
        dt = time.perf_counter() - t0
    peak = rss()[1]
    logits_mb = out.logits.numel() * out.logits.element_size() / 1048576
    del out; gc.collect()
    prefill.append({"S": S, "idle_rss_mb": idle, "peak_rss_mb": peak, "transient_peak_mb": round(peak - idle, 1),
                    "logits_mb": round(logits_mb, 1), "time_s": round(dt, 3),
                    "ms_per_token": round(dt * 1000 / S, 2)})
res["mem_inference"]["prefill"] = prefill
save()
print("D prefill:", json.dumps(prefill))

# Decode transient
gc.collect(); idle, _ = rss(); reset_hwm()
with torch.no_grad():
    out = model(input_ids=prompt_ids, use_cache=True); kv = out.past_key_values
    nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    reset_hwm(); idle2, _ = rss()
    for _ in range(5):
        out = model(input_ids=nt, past_key_values=kv, use_cache=True); kv = out.past_key_values
        nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    peak = rss()[1]
res["mem_inference"]["decode"] = {"idle_rss_mb": idle2, "peak_rss_mb": peak, "transient_peak_mb": round(peak - idle2, 1)}
del out, kv; gc.collect()

# INT8 / BF16 weight memory footprint
q8b = qdyn(model, {nn.Linear}, dtype=torch.qint8).eval()
gc.collect()
res["mem_inference"]["rss_with_fp32_plus_int8_copy_mb"] = rss()[0]
del q8b; gc.collect()

# ============================ E. system micro-benchmarks ============================
del model; gc.collect()
sysb = {}
x = torch.rand(256 * 1024 * 1024 // 4)
for thr in (1, 2, 4):
    torch.set_num_threads(thr); x.sum(); x.sum()
    ts = []
    for _ in range(9):
        t0 = time.perf_counter(); x.sum(); ts.append(time.perf_counter() - t0)
    t = statistics.median(ts)
    sysb[f"read_bw_t{thr}_gbps"] = round(x.numel() * 4 / t / 1e9, 2)
del x; gc.collect()
W = torch.rand(1024, 65536); v = torch.rand(65536)
for thr in (1, 2, 4):
    torch.set_num_threads(thr); (W @ v); (W @ v)
    ts = []
    for _ in range(9):
        t0 = time.perf_counter(); W @ v; ts.append(time.perf_counter() - t0)
    t = statistics.median(ts)
    sysb[f"gemv256MB_t{thr}_gbps"] = round(W.numel() * 4 / t / 1e9, 2)
del W, v; gc.collect()
N = 2048
A = torch.rand(N, N); B = torch.rand(N, N)
for thr in (1, 4):
    torch.set_num_threads(thr); (A @ B)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); A @ B; ts.append(time.perf_counter() - t0)
    sysb[f"peak_fp32_gemm_t{thr}_gflops"] = round(2 * N**3 / statistics.median(ts) / 1e9, 1)
del A, B; gc.collect()
M = 768
A = torch.rand(M, M).to(torch.bfloat16); B = torch.rand(M, M).to(torch.bfloat16)
torch.set_num_threads(4)
t0 = time.perf_counter(); A @ B; t = time.perf_counter() - t0
sysb["peak_bf16_gemm_t4_gflops"] = round(2 * M**3 / t / 1e9, 2)
del A, B; gc.collect()
res["system"] = sysb
save()
print("E done:", json.dumps(sysb))

# ============================ F. training memory ============================
tm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
tm.train(); tm.config.use_cache = False
gc.collect()
tr = {"rss_after_import_mb": r_after_import[0]}
r_load, _ = rss(); tr["weights_only_rss_mb"] = r_load
S = 128
ids_tr = torch.randint(0, 151000, (1, S), generator=gen)
opt = torch.optim.AdamW(tm.parameters(), lr=1e-4)

def train_iter(tag, do_step):
    opt.zero_grad(set_to_none=True); gc.collect(); idle, _ = rss(); reset_hwm()
    t0 = time.perf_counter()
    out = tm(input_ids=ids_tr, labels=ids_tr)
    loss = out.loss
    t_fwd = time.perf_counter() - t0
    hwm_fwd = rss()[1]
    t0 = time.perf_counter()
    loss.backward()
    t_bwd = time.perf_counter() - t0
    hwm_bwd = rss()[1]
    after_bwd = rss()[0]
    rec = {"idle_before_mb": idle, "peak_during_forward_mb": hwm_fwd, "peak_fwd_bwd_mb": hwm_bwd,
           "after_backward_mb": after_bwd, "t_fwd_s": round(t_fwd, 3), "t_bwd_s": round(t_bwd, 3),
           "loss": round(float(loss), 4)}
    if do_step:
        t0 = time.perf_counter(); opt.step(); t_step = time.perf_counter() - t0
        rec["peak_incl_step_mb"] = rss()[1]; rec["after_step_mb"] = rss()[0]; rec["t_step_s"] = round(t_step, 3)
    del out, loss
    return rec

tr["iter1"] = train_iter("iter1", True)
save()
tr["iter2"] = train_iter("iter2", True)
save()
# steady state after backward+step
grad_bytes = sum(p.numel() * 4 for p in tm.parameters() if p.grad is not None)
opt_bytes = sum(v.numel() * v.element_size() for group in opt.param_groups for p in group["params"] for v in p.state.values() if torch.is_tensor(v))
tr["grad_tensor_mb"] = round(grad_bytes / 1048576, 1)
tr["adam_state_tensor_mb"] = round(opt_bytes / 1048576, 1)
tr["weight_tensor_mb"] = round(sum(p.numel() * 4 for p in tm.parameters()) / 1048576, 1)
save()
# gradient checkpointing comparison (forward+backward only, fresh grads)
opt.zero_grad(set_to_none=True)
for st in list(opt.state.values()):
    pass
# free optimizer state to isolate activation comparison
for group in opt.param_groups:
    for p in group["params"]:
        p.state.clear()
gc.collect()
tr["no_ckpt_fwd_bwd"] = train_iter("nockpt", False)
save()
tm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
gc.collect()
tr["ckpt_fwd_bwd"] = train_iter("ckpt", False)
save()
res["training"] = tr
print("F done:", json.dumps(tr))
save()
print("ALL SAVED to", OUT)
