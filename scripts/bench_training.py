#!/usr/bin/env python3
"""Training memory measurement (real optimizer step on CPU): weights / activations / gradients / Adam states / checkpointing."""
import gc, json, os, time, torch
from transformers import AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = os.path.expanduser("~/cpu-llm-demo/results_more.json")
res = json.load(open(OUT))
def save():
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
def rss():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":"); d[k] = int(v.strip().split()[0]) / 1024.0
    return round(d["VmRSS"], 1), round(d["VmHWM"], 1)
def reset_hwm():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")

torch.set_num_threads(4)
gen = torch.Generator().manual_seed(0)
tm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
tm.train(); tm.config.use_cache = False
gc.collect()
base_import, _ = rss()
tr = {"rss_after_weights_mb": rss()[0], "seq_len": 128, "batch": 1}
ids = torch.randint(0, 151000, (1, 128), generator=gen)
opt = torch.optim.AdamW(tm.parameters(), lr=1e-4)

def train_iter(inp, do_step):
    opt.zero_grad(set_to_none=True); gc.collect(); idle, _ = rss(); reset_hwm()
    t0 = time.perf_counter()
    out = tm(input_ids=inp, labels=inp)
    loss = out.loss
    t_fwd = time.perf_counter() - t0
    hwm_fwd = rss()[1]
    t0 = time.perf_counter()
    loss.backward()
    t_bwd = time.perf_counter() - t0
    hwm_bwd = rss()[1]; after_bwd = rss()[0]
    rec = {"idle_before_mb": idle, "peak_during_forward_mb": hwm_fwd,
           "fwd_transient_mb": round(hwm_fwd - idle, 1),
           "peak_fwd_bwd_mb": hwm_bwd, "fwd_bwd_transient_mb": round(hwm_bwd - idle, 1),
           "after_backward_mb": after_bwd, "after_backward_delta_mb": round(after_bwd - idle, 1),
           "t_fwd_s": round(t_fwd, 3), "t_bwd_s": round(t_bwd, 3), "loss": round(float(loss), 4)}
    if do_step:
        t0 = time.perf_counter(); opt.step(); t_step = time.perf_counter() - t0
        rec["peak_incl_step_mb"] = rss()[1]; rec["after_step_mb"] = rss()[0]
        rec["after_step_delta_mb"] = round(rss()[0] - idle, 1); rec["t_step_s"] = round(t_step, 3)
    del out, loss
    return rec

tr["iter1"] = train_iter(ids, True); res["training"] = tr; save()
tr["iter2"] = train_iter(ids, True); save()
tr["grad_tensor_mb"] = round(sum(p.numel() * 4 for p in tm.parameters() if p.grad is not None) / 1048576, 1)
tr["adam_state_tensor_mb"] = round(sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v)) / 1048576, 1)
tr["weight_tensor_mb"] = round(sum(p.numel() * 4 for p in tm.parameters()) / 1048576, 1)
save()
print("iter1:", json.dumps(tr["iter1"])); print("iter2:", json.dumps(tr["iter2"]))
print("tensors: weights", tr["weight_tensor_mb"], "grads", tr["grad_tensor_mb"], "adam", tr["adam_state_tensor_mb"])

# free optimizer states, compare activation memory with / without gradient checkpointing, and a longer sequence
for st in opt.state.values():
    st.clear()
opt.zero_grad(set_to_none=True); gc.collect()
tr["no_ckpt_S128"] = train_iter(ids, False); save()
ids512 = torch.randint(0, 151000, (1, 512), generator=gen)
tr["no_ckpt_S512"] = train_iter(ids512, False); save()
tm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); gc.collect()
tr["ckpt_S512"] = train_iter(ids512, False); save()
tr["ckpt_S128"] = train_iter(ids, False); save()
res["training"] = tr; save()
print(json.dumps({k: v for k, v in tr.items() if k.startswith(("no_ckpt", "ckpt"))}, indent=1))
print("TRAINING_BENCH_DONE")
