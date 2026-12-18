#!/usr/bin/env bash
# =====================================================================
#  纯 CPU 跑大模型 · 一键部署脚本
#  在任何 x86_64 Linux 上执行：bash deploy.sh [安装目录]
#  要求：python3 >= 3.9；4 核 / 15 GB 内存即可；首次运行需联网下模型（约 1 GB）
#  幂等：重复执行会复用已有虚拟环境，只补缺失的依赖
# =====================================================================
set -euo pipefail

DIR="${1:-$HOME/cpu-llm-demo-quick}"
PYBIN="${PYTHON:-python3}"

step() { printf "\n\033[1;34m==> %s\033[0m\n" "$*"; }

step "检查环境"
command -v "$PYBIN" >/dev/null || { echo "  未找到 python3，请先安装 Python >= 3.9"; exit 1; }
"$PYBIN" - <<'EOF'
import sys
assert sys.version_info >= (3, 9), f"需要 Python >= 3.9，当前 {sys.version.split()[0]}"
print(f"  Python {sys.version.split()[0]} OK")
EOF

step "创建虚拟环境：$DIR/venv"
mkdir -p "$DIR"
[ -d "$DIR/venv" ] || "$PYBIN" -m venv "$DIR/venv"
# shellcheck disable=SC1091
source "$DIR/venv/bin/activate"

step "安装依赖（CPU 版 PyTorch + transformers，约 250 MB）"
python -m pip install --quiet --upgrade pip
python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --quiet transformers accelerate

step "写入最小示例 demo.py"
cat > "$DIR/demo.py" <<'PYEOF'
"""最小推理示例：纯 CPU 跑 Qwen2.5-0.5B-Instruct（对应分享第 2 节）"""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()

messages = [{"role": "user", "content": "用一句话解释什么是大模型推理"}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
n_in = inputs["input_ids"].shape[1]

t0 = time.perf_counter()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
dt = time.perf_counter() - t0
n_new = out.shape[1] - n_in
print("回答:", tok.decode(out[0][n_in:], skip_special_tokens=True))
print(f"生成 {n_new} 个 Token，用时 {dt:.1f} s，约 {n_new / dt:.1f} tok/s（纯 CPU，FP32）")
PYEOF

step "运行最小示例（首次运行会下载约 1 GB 模型权重，已缓存则直接用）"
# 国内网络默认走 hf-mirror 镜像；海外环境可 export HF_ENDPOINT= 覆盖，或设 HF_HUB_OFFLINE=1 用本地缓存
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
cd "$DIR"
python demo.py

step "部署完成"
cat <<TIP

  目录          : $DIR
  最小示例      : $DIR/demo.py        （重新运行：cd $DIR && source venv/bin/activate && python demo.py）
  完整测量脚本  : 见仓库 scripts/ —— trace_cpu_inference.py 等 5 个脚本按顺序运行，
                  可复现分享里的全部数字（分词、KV Cache、耗时拆分、内存账本）
TIP
