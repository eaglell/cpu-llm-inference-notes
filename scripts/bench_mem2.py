#!/usr/bin/env python3
"""Precise memory accounting: RSS peaks with malloc_trim + exact 'saved-for-backward' activation bytes."""
import ctypes, gc, json, os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = os.path.expanduser("~/cpu-llm-demo/results_more.json")
res = json.load(open(OUT)); mem = res.setdefault("mem2", {})
def save():
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
libc = ctypes.CDLL("libc.so.6")
def trim():
    gc.collect(); libc.malloc_trim(0)
def rss():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":"); d[k] = int(v.strip().split()[0]) / 1024.0
    return round(d["VmRSS"], 1), round(d["VmHWM"], 1)
def reset_hwm():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
def kv_bytes(cache):
    tot = 0
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            if t is not None:
                tot += t.numel() * t.element_size()
    return tot

torch.set_num_threads(4)
gen = torch.Generator().manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
prompt_ids = tok("大模型推理的本质是", return_tensors="pt")["input_ids"]
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
trim(); base, _ = rss()
mem["infer_rss_baseline_mb"] = base
mem["weights_mb"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1048576, 1)

inf = []
for S in (128, 512, 2048):
    ids = torch.randint(0, 151000, (1, S), generator=gen)
    trim(); idle, _ = rss(); reset_hwm()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    peak = rss()[1]
    inf.append({"S": S, "idle_rss_mb": idle, "peak_rss_mb": peak, "transient_peak_mb": round(peak - idle, 1),
                "logits_mb": round(out.logits.numel() * out.logits.element_size() / 1048576, 1),
                "kv_cache_mb": round(kv_bytes(out.past_key_values) / 1048576, 1)})
    del out; trim()
mem["infer_prefill"] = inf; save()
print("infer prefill:", json.dumps(inf))

with torch.no_grad():
    out = model(input_ids=prompt_ids, use_cache=True); kv = out.past_key_values
    nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    trim(); idle, _ = rss(); reset_hwm()
    for _ in range(6):
        out = model(input_ids=nt, past_key_values=kv, use_cache=True); kv = out.past_key_values
        nt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    peak = rss()[1]
    mem["infer_decode"] = {"idle_rss_mb": idle, "peak_rss_mb": peak, "transient_peak_mb": round(peak - idle, 1)}
    del out, kv, nt
trim(); mem["infer_rss_after_free_mb"] = rss()[0]; save()
print("infer decode:", json.dumps(mem["infer_decode"]), "rss after free:", mem["infer_rss_after_free_mb"])

model.train(); model.config.use_cache = False
def train_fwd_bwd(S, tag):
    ids = torch.randint(0, 151000, (1, S), generator=gen)
    model.zero_grad(set_to_none=True); trim(); idle, _ = rss(); reset_hwm()
    seen = set(); total = [0]
    def pack(t):
        if t.numel() > 0:
            key = (t.data_ptr(), t.numel(), t.dtype)
            if key not in seen:
                seen.add(key); total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(input_ids=ids, labels=ids); loss = out.loss
        hwm_fwd = rss()[1]; after_fwd = rss()[0]
        loss.backward()
    hwm_bwd = rss()[1]; after_bwd = rss()[0]
    saved_mb = total[0] / 1048576
    rec = {"S": S, "idle_rss_mb": idle, "saved_for_backward_mb": round(saved_mb, 1),
           "saved_mb_per_token": round(saved_mb / S, 3),
           "peak_during_forward_rss_mb": hwm_fwd, "fwd_transient_mb": round(hwm_fwd - idle, 1),
           "peak_fwd_bwd_rss_mb": hwm_bwd, "fwd_bwd_transient_mb": round(hwm_bwd - idle, 1),
           "after_backward_delta_mb": round(after_bwd - idle, 1)}
    model.zero_grad(set_to_none=True); del out, loss; trim()
    return rec

mem["train_no_ckpt_S128"] = train_fwd_bwd(128, "nockpt128"); save()
print("train no-ckpt S128:", json.dumps(mem["train_no_ckpt_S128"]))
mem["train_no_ckpt_S512"] = train_fwd_bwd(512, "nockpt512"); save()
print("train no-ckpt S512:", json.dumps(mem["train_no_ckpt_S512"]))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
mem["train_ckpt_S512"] = train_fwd_bwd(512, "ckpt512"); save()
print("train ckpt S512:", json.dumps(mem["train_ckpt_S512"]))
print("MEM2_DONE")
