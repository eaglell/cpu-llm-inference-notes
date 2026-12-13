#!/usr/bin/env python3
"""
End-to-end CPU LLM Inference Tracer & Benchmark on Cloud Server (4-core AMD EPYC)
Model: Qwen/Qwen2.5-0.5B-Instruct (FP32 / BF16 CPU)
Outputs structured JSON metrics to ~/cpu-llm-demo/results.json for presentation & live demo.
"""
import json
import math
import os
import platform
import time
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "大模型推理的本质是"
OUT_JSON = os.path.expanduser("~/cpu-llm-demo/results.json")

def main():
    torch.set_num_threads(4)
    print(f"=== Host CPU: {platform.processor() or platform.machine()}, PyTorch {torch.__version__}, threads={torch.get_num_threads()} ===")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    model.eval()
    load_sec = time.perf_counter() - t0
    cfg = model.config
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {MODEL_ID} in {load_sec:.2f}s | params={total_params:,} | layers={cfg.num_hidden_layers} | hidden={cfg.hidden_size}")

    results = {
        "host": {
            "cpu": "AMD EPYC 7K62 (4 vCPU, AVX2/FMA)",
            "ram_gb": 15,
            "os": "Ubuntu 24.04.4 LTS (x86_64)",
            "torch_version": torch.__version__,
            "num_threads": torch.get_num_threads(),
        },
        "model": {
            "id": MODEL_ID,
            "total_params": total_params,
            "total_params_m": round(total_params / 1e6, 1),
            "dtype": "float32",
            "weight_size_mb": round(total_params * 4 / (1024 * 1024), 1),
            "num_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_kv_heads": cfg.num_key_value_heads,
            "head_dim": cfg.hidden_size // cfg.num_attention_heads,
            "intermediate_size": cfg.intermediate_size,
            "vocab_size": cfg.vocab_size,
            "max_position_embeddings": cfg.max_position_embeddings,
            "rms_norm_eps": cfg.rms_norm_eps,
            "rope_theta": getattr(cfg, "rope_theta", (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 1000000.0)),
            "load_time_s": round(load_sec, 2),
        },
    }

    # ------------------------------------------------------------------
    # 1. Tokenization
    # ------------------------------------------------------------------
    enc = tokenizer(PROMPT, return_tensors="pt")
    input_ids = enc["input_ids"]  # [1, S]
    ids_list = input_ids[0].tolist()
    tokens_str = [tokenizer.decode([tid]) for tid in ids_list]
    seq_len = len(ids_list)
    print(f"\n[1. Tokenization] Prompt: {PROMPT!r}")
    for i, (tid, tstr) in enumerate(zip(ids_list, tokens_str)):
        print(f"   pos={i}: id={tid:<7d} -> {tstr!r}")

    results["tokenization"] = {
        "prompt": PROMPT,
        "seq_len": seq_len,
        "token_ids": ids_list,
        "tokens": tokens_str,
    }

    # ------------------------------------------------------------------
    # 2. Embedding Lookup
    # ------------------------------------------------------------------
    with torch.no_grad():
        emb_weight = model.model.embed_tokens.weight  # [151936, 896]
        t_emb0 = time.perf_counter()
        hidden_emb = model.model.embed_tokens(input_ids)  # [1, S, 896]
        t_emb_ms = (time.perf_counter() - t_emb0) * 1000

    emb_samples = []
    for i in range(seq_len):
        vec = hidden_emb[0, i]
        emb_samples.append({
            "pos": i,
            "token": tokens_str[i],
            "token_id": ids_list[i],
            "first6": [round(float(x), 4) for x in vec[:6].tolist()],
            "l2_norm": round(float(vec.norm().item()), 4),
            "mean": round(float(vec.mean().item()), 5),
            "std": round(float(vec.std().item()), 4),
        })
    print(f"\n[2. Embedding] Weight={list(emb_weight.shape)}, Out={list(hidden_emb.shape)}, time={t_emb_ms:.3f} ms")
    results["embedding"] = {
        "weight_shape": list(emb_weight.shape),
        "output_shape": list(hidden_emb.shape),
        "weight_mb_fp32": round(emb_weight.numel() * 4 / (1024 * 1024), 1),
        "lookup_ms": round(t_emb_ms, 3),
        "samples": emb_samples,
    }

    # ------------------------------------------------------------------
    # 3. Single Forward Pass (Prefill) with layer hooks + LM Head + Softmax
    # ------------------------------------------------------------------
    layer_stats = []
    hooks = []
    def make_hook(idx):
        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            last_vec = h[0, -1]
            layer_stats.append({
                "layer": idx,
                "shape": list(h.shape),
                "last_token_l2": round(float(last_vec.norm().item()), 3),
                "last_token_std": round(float(last_vec.std().item()), 4),
                "max_abs": round(float(last_vec.abs().max().item()), 3),
            })
        return fn

    for idx, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(make_hook(idx)))

    with torch.no_grad():
        t_pf0 = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        t_prefill_ms = (time.perf_counter() - t_pf0) * 1000

    for h in hooks:
        h.remove()

    logits = out.logits[0, -1]  # [151936]
    probs_t10 = F.softmax(logits / 1.0, dim=-1)
    probs_t03 = F.softmax(logits / 0.3, dim=-1)
    probs_t15 = F.softmax(logits / 1.5, dim=-1)

    top_vals, top_idx = torch.topk(logits, 10)
    top10 = []
    cum_p = 0.0
    print(f"\n[3&4. Prefill & Softmax] Prefill time={t_prefill_ms:.1f} ms, logits shape={list(out.logits.shape)}")
    for rank in range(10):
        tid = int(top_idx[rank].item())
        p10 = float(probs_t10[tid].item())
        cum_p += p10
        row = {
            "rank": rank + 1,
            "token_id": tid,
            "token": tokenizer.decode([tid]),
            "logit": round(float(top_vals[rank].item()), 3),
            "prob_t10": round(p10 * 100, 2),
            "prob_t03": round(float(probs_t03[tid].item()) * 100, 2),
            "prob_t15": round(float(probs_t15[tid].item()) * 100, 2),
            "cum_prob_t10": round(cum_p * 100, 2),
        }
        top10.append(row)
        print(f"   #{rank+1:2d} {row['token']!r:<10} id={tid:<7d} logit={row['logit']:6.3f} | T=0.3:{row['prob_t03']:6.2f}% | T=1.0:{row['prob_t10']:6.2f}% (cum {row['cum_prob_t10']:6.2f}%) | T=1.5:{row['prob_t15']:5.2f}%")

    # Entropy at different temperatures
    def entropy(p):
        p_nz = p[p > 1e-12]
        return float(-(p_nz * torch.log2(p_nz)).sum().item())

    results["forward_and_softmax"] = {
        "prefill_ms": round(t_prefill_ms, 2),
        "logits_shape": list(out.logits.shape),
        "logits_min": round(float(logits.min().item()), 3),
        "logits_max": round(float(logits.max().item()), 3),
        "layer_stats": layer_stats,
        "top10": top10,
        "entropy_bits": {
            "T0.3": round(entropy(probs_t03), 3),
            "T1.0": round(entropy(probs_t10), 3),
            "T1.5": round(entropy(probs_t15), 3),
        },
    }

    # ------------------------------------------------------------------
    # 5. Step-by-step Decode Benchmark: KV Cache ON vs KV Cache OFF
    # ------------------------------------------------------------------
    N_GEN = 24
    # (A) With KV Cache
    step_times_kv = []
    gen_tokens_kv = []
    with torch.no_grad():
        t_start = time.perf_counter()
        out_pf = model(input_ids=input_ids, use_cache=True)
        ttft_ms = (time.perf_counter() - t_start) * 1000
        pkv = out_pf.past_key_values
        next_tok = torch.argmax(out_pf.logits[:, -1, :], dim=-1, keepdim=True)
        gen_tokens_kv.append(int(next_tok.item()))
        for step in range(N_GEN - 1):
            ts = time.perf_counter()
            out_d = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            dt_ms = (time.perf_counter() - ts) * 1000
            step_times_kv.append(round(dt_ms, 2))
            pkv = out_d.past_key_values
            next_tok = torch.argmax(out_d.logits[:, -1, :], dim=-1, keepdim=True)
            gen_tokens_kv.append(int(next_tok.item()))
        total_kv_s = time.perf_counter() - t_start

    # (B) Without KV Cache (recomputing full sequence every step)
    step_times_nokv = []
    seq_nokv = input_ids.clone()
    with torch.no_grad():
        t_start_nk = time.perf_counter()
        for step in range(N_GEN):
            ts = time.perf_counter()
            out_nk = model(input_ids=seq_nokv, use_cache=False)
            dt_ms = (time.perf_counter() - ts) * 1000
            step_times_nokv.append(round(dt_ms, 2))
            next_tok = torch.argmax(out_nk.logits[:, -1, :], dim=-1, keepdim=True)
            seq_nokv = torch.cat([seq_nokv, next_tok], dim=-1)
        total_nokv_s = time.perf_counter() - t_start_nk

    # (C) 1 thread vs 4 threads decode speed (10 tokens)
    torch.set_num_threads(1)
    with torch.no_grad():
        t1_0 = time.perf_counter()
        o1 = model(input_ids=input_ids, use_cache=True)
        pkv1 = o1.past_key_values
        nt1 = torch.argmax(o1.logits[:, -1, :], dim=-1, keepdim=True)
        t1_steps = []
        for _ in range(10):
            ts = time.perf_counter()
            o1 = model(input_ids=nt1, past_key_values=pkv1, use_cache=True)
            t1_steps.append((time.perf_counter() - ts) * 1000)
            pkv1 = o1.past_key_values
            nt1 = torch.argmax(o1.logits[:, -1, :], dim=-1, keepdim=True)
    avg_1t_ms = sum(t1_steps) / len(t1_steps)
    torch.set_num_threads(4)

    avg_kv_ms = sum(step_times_kv) / len(step_times_kv)
    avg_nokv_ms = sum(step_times_nokv) / len(step_times_nokv)
    tps_kv = 1000.0 / avg_kv_ms
    tps_nokv = 1000.0 / avg_nokv_ms
    tps_1t = 1000.0 / avg_1t_ms

    generated_text_greedy = tokenizer.decode(ids_list + gen_tokens_kv)
    print(f"\n[5. KV Cache & Threading Benchmark ({N_GEN} tokens)]")
    print(f"   With KV Cache (4T):    TTFT={ttft_ms:.1f}ms | Avg Decode={avg_kv_ms:.1f}ms/tok ({tps_kv:.2f} tok/s) | Total={total_kv_s:.2f}s")
    print(f"   Without KV Cache (4T): Avg Step={avg_nokv_ms:.1f}ms/tok ({tps_nokv:.2f} tok/s) | Total={total_nokv_s:.2f}s | Speedup={total_nokv_s/total_kv_s:.2f}x")
    print(f"   1 Thread vs 4 Threads: 1T={avg_1t_ms:.1f}ms/tok ({tps_1t:.2f} tok/s) vs 4T={avg_kv_ms:.1f}ms/tok ({tps_kv:.2f} tok/s) | Scaling={avg_1t_ms/avg_kv_ms:.2f}x")
    print(f"   Greedy output: {generated_text_greedy!r}")

    results["benchmarks"] = {
        "n_gen": N_GEN,
        "ttft_ms": round(ttft_ms, 2),
        "kv_step_times_ms": step_times_kv,
        "nokv_step_times_ms": step_times_nokv,
        "avg_kv_ms": round(avg_kv_ms, 2),
        "avg_nokv_ms": round(avg_nokv_ms, 2),
        "tps_kv_4t": round(tps_kv, 2),
        "tps_nokv_4t": round(tps_nokv, 2),
        "total_kv_s": round(total_kv_s, 2),
        "total_nokv_s": round(total_nokv_s, 2),
        "kv_speedup": round(total_nokv_s / total_kv_s, 2),
        "avg_1t_ms": round(avg_1t_ms, 2),
        "tps_kv_1t": round(tps_1t, 2),
        "thread_speedup_4v1": round(avg_1t_ms / avg_kv_ms, 2),
        "greedy_tokens": [tokenizer.decode([t]) for t in gen_tokens_kv],
        "greedy_text": generated_text_greedy,
    }

    # ------------------------------------------------------------------
    # 6. Hyperparameter Comparison (Real Outputs)
    # ------------------------------------------------------------------
    hp_configs = [
        {"name": "Greedy (贪心解码)", "kwargs": {"do_sample": False, "max_new_tokens": 28}},
        {"name": "低温采样 (T=0.2, top_p=0.9)", "kwargs": {"do_sample": True, "temperature": 0.2, "top_p": 0.9, "max_new_tokens": 28}},
        {"name": "均衡采样 (T=0.8, top_k=50, top_p=0.9)", "kwargs": {"do_sample": True, "temperature": 0.8, "top_k": 50, "top_p": 0.9, "max_new_tokens": 28}},
        {"name": "高温发散 (T=1.5, top_k=50)", "kwargs": {"do_sample": True, "temperature": 1.5, "top_k": 50, "max_new_tokens": 28}},
        {"name": "重复惩罚 (T=0.8, rep_penalty=1.3)", "kwargs": {"do_sample": True, "temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.3, "max_new_tokens": 28}},
    ]
    hp_results = []
    print("\n[6. Hyperparameter Experiments]")
    for item in hp_configs:
        torch.manual_seed(42)
        with torch.no_grad():
            out_ids = model.generate(input_ids=input_ids, pad_token_id=tokenizer.eos_token_id, **item["kwargs"])
        txt = tokenizer.decode(out_ids[0], skip_special_tokens=True).replace("\n", " ")
        hp_results.append({"name": item["name"], "kwargs": item["kwargs"], "output": txt})
        print(f"   - {item['name']}: {txt}")
    results["hyperparameters"] = hp_results

    # ------------------------------------------------------------------
    # 7. Real PyTorch CPU Operator Profile (Decode Step)
    # ------------------------------------------------------------------
    with torch.no_grad():
        out_p = model(input_ids=input_ids, use_cache=True)
        pkv_p = out_p.past_key_values
        nt_p = torch.argmax(out_p.logits[:, -1, :], dim=-1, keepdim=True)
        # Warmup 2 decode steps
        for _ in range(2):
            out_p = model(input_ids=nt_p, past_key_values=pkv_p, use_cache=True)
            pkv_p = out_p.past_key_values
            nt_p = torch.argmax(out_p.logits[:, -1, :], dim=-1, keepdim=True)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            for _ in range(5):
                out_p = model(input_ids=nt_p, past_key_values=pkv_p, use_cache=True)
                pkv_p = out_p.past_key_values
                nt_p = torch.argmax(out_p.logits[:, -1, :], dim=-1, keepdim=True)

    avgs = prof.key_averages()
    total_self_us = sum(e.self_cpu_time_total for e in avgs)
    top_ops = sorted(avgs, key=lambda e: e.self_cpu_time_total, reverse=True)[:12]
    ops_list = []
    print(f"\n[7. CPU Operator Profile (5 Decode Steps, total self CPU={total_self_us/1000:.1f} ms)]")
    for e in top_ops:
        pct = (e.self_cpu_time_total / total_self_us * 100) if total_self_us else 0.0
        ops_list.append({
            "op": e.key,
            "calls": e.count,
            "self_ms": round(e.self_cpu_time_total / 1000.0, 2),
            "pct": round(pct, 2),
        })
        print(f"   {e.key:<32s} calls={e.count:5d} | self={e.self_cpu_time_total/1000:7.2f} ms ({pct:5.2f}%)")
    results["operator_profile"] = {
        "decode_steps_profiled": 5,
        "total_self_ms": round(total_self_us / 1000.0, 2),
        "top_ops": ops_list,
    }

    # ------------------------------------------------------------------
    # 8. Also measure BF16 vs FP32 on CPU (bonus real data!)
    # ------------------------------------------------------------------
    model_bf16 = model.to(torch.bfloat16)
    with torch.no_grad():
        t_b0 = time.perf_counter()
        ob = model_bf16(input_ids=input_ids, use_cache=True)
        ttft_bf16_ms = (time.perf_counter() - t_b0) * 1000
        pkvb = ob.past_key_values
        ntb = torch.argmax(ob.logits[:, -1, :], dim=-1, keepdim=True)
        bf16_steps = []
        for _ in range(10):
            ts = time.perf_counter()
            ob = model_bf16(input_ids=ntb, past_key_values=pkvb, use_cache=True)
            bf16_steps.append((time.perf_counter() - ts) * 1000)
            pkvb = ob.past_key_values
            ntb = torch.argmax(ob.logits[:, -1, :], dim=-1, keepdim=True)
    avg_bf16_ms = sum(bf16_steps) / len(bf16_steps)
    results["benchmarks"]["bf16_ttft_ms"] = round(ttft_bf16_ms, 2)
    results["benchmarks"]["bf16_avg_ms"] = round(avg_bf16_ms, 2)
    results["benchmarks"]["bf16_tps"] = round(1000.0 / avg_bf16_ms, 2)
    print(f"\n[8. BF16 CPU Check] TTFT={ttft_bf16_ms:.1f}ms | Avg Decode={avg_bf16_ms:.1f}ms/tok ({1000.0/avg_bf16_ms:.2f} tok/s)")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved complete trace & benchmark JSON to {OUT_JSON}")

if __name__ == "__main__":
    main()
