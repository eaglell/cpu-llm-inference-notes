# 纯 CPU 跑大模型：一个 Token 的诞生（实测笔记）

没有 GPU，在一台 4 vCPU / 15 GB 内存的 x86 云主机上用 PyTorch CPU 版跑 **Qwen2.5-0.5B-Instruct**，把"生成一个 Token"的全过程走一遍：分词 → Embedding → 24 层前向传播 → LM Head → Softmax → 采样。再实测它慢在哪、内存花在哪，最后延伸到训练为什么吃内存、多卡训练为什么需要集合通信。

> 文中所有数字都来自真实运行（原始数据在 `data/`，脚本在 `scripts/`）；不同批次之间会有 ±5% ~ 10% 的抖动。

## 0. 结论速览

| 项目 | 实测结果 |
|---|---|
| 生成速度（Decode，4 线程） | FP32 **6.6 tok/s**（152 ms/Token）· BF16 **12.4 tok/s** · INT8 动态量化 **26.8 tok/s** |
| 首 Token 延迟（提示词 5 个 Token） | 201 ms（FP32） |
| 一步 Decode 的时间构成 | MLP 三个投影 54% · LM Head 22% · 注意力四个投影 10% · 注意力计算本身 7% |
| 瓶颈 | 内存带宽：耗时 ≈ 权重字节数 ÷ 约 12 GB/s；算力只用出 4.8% |
| KV Cache | 每个 Token 24 KB（FP32）；生成 24 个 Token，开启后总耗时 6.84 s → 3.71 s |
| 推理内存 | 进程常驻 2.3 GB；Prefill 临时内存随长度线性增长；Decode 每步峰值只有 4 MB |
| 训练内存（FP32 + AdamW，序列长 128） | 稳态峰值 9.35 GB，约是推理的 4 倍；模型状态合计 16 字节/参数 |

![最小推理例子](images/04-terminal-min-example.png)

## 1. 环境

任何 x86_64 Linux 都行，4 核 15 GB 足够：

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU 版
pip install transformers
```

以上步骤也可以用 `scripts/deploy.sh` 一键完成（自动建 venv、装依赖、写入并运行最小示例；国内默认走 hf-mirror 下载模型）。

模型在 [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 上（约 1 GB）；国内可用环境变量 `HF_ENDPOINT=https://hf-mirror.com`。

## 2. 最小推理例子（20 行）

```python
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()

messages = [{"role": "user", "content": "用一句话解释什么是大模型推理"}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
n_in = inputs["input_ids"].shape[1]

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)

n_new = out.shape[1] - n_in
print(tok.decode(out[0][n_in:], skip_special_tokens=True))
```

`apply_chat_template` 会给 Instruct 模型套上对话模板（角色标记、`<|im_end|>` 结束符），所以 1 句话变成了 36 个输入 Token。不带模板直接续写，输出风格会完全不同。

## 3. 逐步拆解：一个 Token 是怎么出来的

为了看清中间过程，下面的追踪脚本对提示词 **「大模型推理的本质是」** 做一次裸续写，并把每一步的张量形状、数值和耗时打印出来：

![追踪脚本输出](images/01-terminal-trace.png)

| 步骤 | 做了什么 | 实测细节（Qwen2.5-0.5B） |
|---|---|---|
| ① Tokenizer | 文本切成 Token，再查表变成整数 ID | 9 个汉字 → 5 个 Token：`大 / 模型 / 推理 / 的本质 / 是`，ID 为 26288 / 104949 / 113272 / 110907 / 20412 |
| ② Embedding | 按 ID 从矩阵 `W_emb ∈ R^(151936×896)` 里取出对应的一行 | `[1, 5]` → `[1, 5, 896]`；这张表占全模型 27.6% 的参数，和 LM Head 共享 |
| ③ 24 层 Transformer | 每层：RMSNorm → GQA 注意力 → 残差 → RMSNorm → SwiGLU 前馈 → 残差 | 14 个 Query 头共享 2 个 KV 头；MLP 中间维 4864，占单层 87.7% 的参数 |
| ④ LM Head | `[1, 896] × [896, 151936]`，给词表里每个词打一个分 | Logits 范围 [-11.8, 15.8]，最高分「基于」15.806 |
| ⑤ Softmax | 分数变成概率：`P(yᵢ) = exp(zᵢ) / Σ exp(zⱼ)` | Top-1「基于」6.69%，Top-2「将」5.41%，前 10 名合计 32.78% |
| ⑥ 采样 | 按概率挑一个词，拼回输入，回到 ① | 贪心解码选「基于」；采样则受温度、Top-K、Top-P 控制 |

大模型不是一次想好整段话，而是**每次只预测下一个词**，把它接到输入末尾再算一遍，循环往复。

![Top-10 分布](images/chart-top10.png)

### 温度、Top-K、Top-P

温度 `T` 用 `z / T` 缩放 Logits，控制分布的"尖锐程度"。同一组 Logits，温度从 1.5 降到 0.3，「基于」的概率从 1.58% 涨到 50.51%，分布的信息熵从 11.77 bits 降到 2.20 bits：

![温度对比](images/chart-temp.png)

HuggingFace 的真实执行顺序是：Logits → 重复惩罚 → ÷ 温度 → Top-K 截断 → Top-P 截断 → Softmax → 按概率抽样。同一提示词换 5 组超参数的真实输出：

![超参数输出与算子画像](images/02-terminal-hyperparams-ops.png)

## 4. 性能：它慢在哪

### 4.1 Prefill 与 Decode 是两种负载

- **Prefill（预填充）**：把整段提示词一次性并行算完，是矩阵 × 矩阵（GEMM），吃算力。实测 2048 个 Token 用时 18 s，折合 113 GFLOP/s，达到这台机器实测峰值（134 GFLOP/s）的 84%。
- **Decode（逐个生成）**：每步只算 1 个新 Token，是向量 × 矩阵（GEMV），吃内存带宽。每吐一个词都要把 1.88 GB 权重从内存读一遍，所以同样是算一个 Token，Decode 要 152 ms，而 Prefill 批量算只要 8.8 ms，相差 17 倍。

### 4.2 KV Cache：不要重复计算历史

Decode 每一步只需要"新 Token 的查询"去和"历史的 Key / Value"做注意力。把历史 K、V 缓存起来，就不用每步重算整段序列：

![KV Cache 开关对比](images/chart-kv-cache.png)

关掉 KV Cache，单步延迟随序列变长从 193 ms 涨到 370 ms；开着则稳定在约 152 ms。代价是内存：本模型每个 Token 的 K、V 占 24 KB（FP32），上下文越长、并发越多，占用越大。

### 4.3 Decode 耗时 ≈ 权重字节数 ÷ 带宽

把权重从 FP32 换成 BF16、再换成 INT8，字节数减半再减半，耗时也几乎等比下降：

![Decode 耗时与权重大小](images/chart-decode-bytes.png)

三个证据说明 Decode 卡在"读权重"上：

1. 换精度只减字节，速度就等比提升（BF16 1.9×，INT8 4.1×）。
2. 加线程没用：FP32 下 1 / 2 / 4 线程分别是 133 / 133 / 152 ms；单独测矩阵 × 向量的内存带宽也是 23.5 / 23.7 / 23.8 GB/s，同样不随线程变化。
3. 算力大量闲置：Decode 只跑出 6.5 GFLOP/s，是实测峰值 134 GFLOP/s 的 4.8%。

用 Roofline 的说法：Decode 的算术强度只有 0.5 FLOP/Byte（每读 4 字节权重做 2 次浮点运算），远低于这台机器的平衡点（134 ÷ 23.5 ≈ 5.7 FLOP/Byte），所以是访存受限。

### 4.4 一步 Decode 的时间花在哪

用 PyTorch 的计时钩子把一步 Decode（约 158 ms）拆到模块：

![按模块拆分](images/chart-module-attr.png)

MLP 的三个投影占 54%，LM Head 22%，注意力的四个投影 10%，而真正做注意力计算（打分、Softmax、加权）的内核只有 7%。从算子层面看，`aten::mm` + `aten::addmm` 占 91% 的 CPU 时间——大模型推理在 CPU 上就是一连串"向量 × 矩阵"。

### 4.5 优化抓手

| 手段 | 原理 | 本机实测 |
|---|---|---|
| 量化 | 权重从 4 字节降到 1 字节，要读的数据变少 | INT8 动态量化：152 → 37 ms，26.8 tok/s（4.1×） |
| 批处理 | 把多个请求的 Decode 攒成矩阵 × 矩阵 | 批量计算每 Token 仅 8.8 ms，是逐个 Decode 的 1/17；vLLM 等引擎的 Continuous Batching 就是这个思路 |
| 专用引擎、算子融合 | 手写 SIMD 微内核，合并小算子，减少访存和调度开销 | 本文数据均为 PyTorch 原生算子，未做此项 |
| 投机解码 | 小模型先猜几个词，大模型一次并行验证 | 未实测 |

## 5. 内存：推理与训练

### 5.1 推理时内存被谁占了

推理内存 = 权重（常驻）+ KV Cache（随上下文和并发增长）+ 瞬时激活值 + 运行时库：

![推理内存](images/chart-mem-infer.png)

- **权重**：FP32 1.88 GB，BF16 0.94 GB，INT8 0.47 GB。进程常驻约 2.3 GB（含 0.4 GB 运行时库）。
- **KV Cache**：实测 24 KB/Token。单请求 32K 上下文是 768 MB；32 并发 × 8K 上下文约 6 GB——这就是推理引擎要做分页管理（PagedAttention）的原因。
- **激活值**：推理在 `no_grad` 下"算完即弃"，所以 Decode 每步峰值只有 4 MB；Prefill 的临时内存与长度成正比，实测序列长 128 / 512 / 2048 时为 111 / 339 / 1310 MB，其中 67% ~ 91% 是输出 Logits 那个 `[S × 151936]` 的大矩阵。

### 5.2 训练时内存为什么多 4 倍

在同一台机器上真的做了一步训练（FP32 + AdamW，batch 1，序列长 128）：

![训练内存](images/03-terminal-training-memory.png)

![推理 vs 训练](images/chart-mem-train.png)

多出来的部分是：

1. **梯度**：和权重同尺寸，1.88 GB。
2. **Adam 优化器状态**：一阶矩 + 二阶矩，各和权重同尺寸，3.77 GB。
3. **激活值**：反向传播要用到前向每一层的输入输出，必须留到反向结束才能释放。实测每个 Token 要保留约 3 MB，与 层数 × Batch × 序列长 × 隐藏维 成正比。

权重 + 梯度 + Adam 状态合计 **16 字节/参数**。按这个规律：7B 模型光模型状态就要 112 GB，70B 要 1.12 TB，单张 80 ~ 192 GB 显存的卡放不下。

省内存的手段里，**梯度检查点**最容易上手：只保存每层输入，反向时重算层内结果。实测序列长 512 时，前向临时内存从 1997 MB 降到 752 MB（-62%），代价是反向多算约 27%。

## 6. 从单机到多卡：为什么需要集合通信

上一节的结论是单卡放不下大模型的训练状态，只能切到多张卡上。切分方式有五种，每种都对应一种"集合通信"：

| 切分方式 | 切的是什么 | 需要的集合通信 |
|---|---|---|
| 数据并行 DP | Batch：每卡一份完整模型 | 反向后梯度 **All-Reduce** 求平均 |
| 张量并行 TP | 单层权重矩阵按列 / 行拆开 | 每层前向 2 次 + 反向 2 次 All-Reduce 激活值 |
| 流水并行 PP | 按层切成多个阶段 | P2P Send / Recv 交接激活值 |
| ZeRO / FSDP | 优化器状态、梯度、权重再分片 | 用之前 **All-Gather** 权重，反向后 **Reduce-Scatter** 梯度 |
| 专家并行 EP（MoE） | 专家分到不同卡 | **All-to-All** 分发与回收 Token |

![四种集合通信原语](images/chart-primitives.png)

为什么切完必须通信：每张卡只剩局部信息——数据并行只有局部梯度，张量并行只有局部输出，ZeRO 只有局部权重——必须把它们拼回来，才能在数学上等价于"一张巨型 GPU"。

通信量有多大：7B 模型做数据并行，BF16 梯度 14 GB，8 张卡用 Ring All-Reduce，每卡收发约 24.5 GB。走 NVLink（约 300 GB/s 可用）不到 0.1 秒；走 200G InfiniBand 约 1 秒；走普通 25G 网线约 8 秒，比算一步还久（理论下限，未计协议开销）。所以工程上要做三件事：能不通信就不通信（梯度累积）、必须通信就少通信和就近通信、通信与计算重叠。这是 NVLink、InfiniBand 和 NCCL 这类通信库存在的理由。

## 7. 分享材料

以上内容整理成了 12 页的分享（每页带演讲者备注）：第 1 页 AI 全栈地图（硬件 / 网络 / 集合通信 / 算子库 / 编译器 / 框架 / 引擎 / 应用，标出本实验用到哪几层），第 2 页实验总览，第 3 ~ 9 页沿推理过程逐页展开（分词 → Embedding → 前向传播上/下 → LM Head → Softmax → 采样与循环），第 10 页性能瓶颈，第 11 页延伸到训练内存与集合通信，第 12 页复现与一键部署。数据与本文一致。文件在 `slides/`：[PPTX](slides/LLM_CPU_Inference_30min_Share.pptx) · [PDF 预览版](slides/LLM_CPU_Inference_30min_Share.pdf)

| | |
|---|---|
| ![AI 全栈地图](images/slide-01.png) | ![实验总览](images/slide-02.png) |
| ![注意力与 KV Cache](images/slide-05.png) | ![Softmax](images/slide-08.png) |
| ![为什么慢](images/slide-10.png) | ![延伸：训练内存与集合通信](images/slide-11.png) |

### 另一版：AI 基础设施分享（AI Native 视角，15 页）

面向「AI 应用背后的东西」的 30 分钟分享：第 2 页是一张 AI 系统全栈架构图（硬件 / 网络 / 集合通信 / 算子库 / 编译器 / 框架 / 推理引擎 / 应用，共 8 层），随后自下而上逐层展开，第 11 页用一个请求的完整链路串起全栈，最后回到本实验——用纯 CPU 推理的实测数字逐层验证前文知识，收尾附一键部署。文件在 `slides/`：[PPTX](slides/AI_Infra_Stack_30min_Share.pptx) · [PDF 预览版](slides/AI_Infra_Stack_30min_Share.pdf)

| | |
|---|---|
| ![AI 系统全栈架构图](images/infra-slide-02.png) | ![一个请求的完整链路](images/infra-slide-11.png) |
| ![用全栈知识预判实测数字](images/infra-slide-13.png) | ![总结与一键部署](images/infra-slide-15.png) |

## 8. 仓库内容

| 路径 | 内容 |
|---|---|
| `slides/LLM_CPU_Inference_30min_Share.pptx` | 分享用 PPT（12 页，含演讲者备注）；同名 PDF 便于直接预览 |
| `scripts/min_example.py` | 第 2 节的最小推理例子 |
| `scripts/trace_cpu_inference.py` | 第 3 节的逐步追踪，以及 KV Cache、线程、超参数、算子画像的测量 |
| `scripts/bench_more.py` | 线程 / 精度 / INT8 交错测量、按模块拆分耗时、推理内存、带宽与峰值算力 |
| `scripts/bench_training.py`、`scripts/bench_mem2.py` | 训练内存：为反向保留的激活值统计、梯度检查点对比 |
| `scripts/train_mem_print.py` | 第 5.2 节：真实训练一步的内存占用 |
| `scripts/build_ppt.py` | 读取 `data/` 里的结果，重新生成图表和 CPU 主线分享 PPT |
| `scripts/build_infra_ppt.py` | 生成「AI 基础设施」15 页分享 PPT（复用 `charts/` 图表） |
| `scripts/deploy.sh` | 一键部署：新环境自动建 venv、装依赖、跑通最小推理示例 |
| `data/results.json`、`data/results_more.json` | 原始测量数据 |

脚本默认把结果读写到 `~/cpu-llm-demo/` 下（见各脚本开头的路径变量），建议按 `trace_cpu_inference.py` → `bench_more.py` → `bench_training.py` → `bench_mem2.py` → `build_ppt.py` 的顺序运行。`build_ppt.py` 需要 `matplotlib`、`python-pptx` 和 Noto Sans CJK 字体。

## 9. 测量方法备忘

- **计时**：多种配置交错轮换测量，取中位数，避免机器状态漂移；每次先预热几步。
- **进程内存**：读 `/proc/self/status` 的 `VmRSS`；向 `/proc/self/clear_refs` 写 `5` 可重置峰值 `VmHWM`，从而分段测峰值。
- **为反向保留了多少激活值**：用 `torch.autograd.graph.saved_tensors_hooks`，在 `pack_hook` 里累加每个被保存张量的字节数。
- **算子耗时**：`torch.profiler.profile(activities=[ProfilerActivity.CPU], record_shapes=True)`，按输入形状就能判断是哪个投影。

```python
with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()   # 必须在同一个 with 块里
```
