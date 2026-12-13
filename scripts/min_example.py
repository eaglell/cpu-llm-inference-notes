import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()

messages = [{"role": "user", "content": "用一句话解释什么是大模型推理"}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
n_in = inputs["input_ids"].shape[1]
print("输入 Token 数:", n_in)

t0 = time.perf_counter()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
dt = time.perf_counter() - t0
n_new = out.shape[1] - n_in
print("回答:", tok.decode(out[0][n_in:], skip_special_tokens=True))
print(f"生成 {n_new} 个 Token，用时 {dt:.1f} s，约 {n_new / dt:.1f} tok/s（纯 CPU，FP32）")
