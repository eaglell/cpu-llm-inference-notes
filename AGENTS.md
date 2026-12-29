# AGENTS.md

给在这个仓库里工作的 AI 助手看的说明。开始任何任务前，先读这份文件，再读本机的 `LOCAL.md`（访问方式、路径等私有上下文，已加入 `.gitignore`，不会提交）。

## 这个项目是什么

“纯 CPU 跑大模型”的实测笔记与分享材料，并且是一个会持续演进的项目，不是一次性归档：

- 用 PyTorch CPU 版在远程开发机上运行 Qwen2.5-0.5B-Instruct，拆解生成一个 Token 的全过程（分词 → Embedding → 前向传播 → LM Head → Softmax → 采样）。
- 实测性能瓶颈（内存带宽、Prefill 与 Decode 的差异、KV Cache、量化）、推理与训练的内存占用，并延伸到多卡训练为什么需要集合通信。
- 产出物：`README.md`（主文档）、`scripts/deploy.sh`（一键部署）、`slides/` 两套分享 PPT（12 页 CPU 推理主线版 + 15 页「AI 应用背后的基础设施」版，均含演讲者备注，后者以本实验收尾）、`images/`（终端截图、图表、PPT 页面截图）。

## 仓库结构与生成链路

| 路径 | 内容 | 由什么生成 |
|---|---|---|
| `README.md` | 主文档 | 手写 |
| `data/results.json` | 分词、Embedding、Top-10、KV Cache 开关、超参数输出、算子画像 | `scripts/trace_cpu_inference.py` |
| `data/results_more.json` | 线程 / 精度 / INT8 测量、模块级耗时、推理内存、带宽与峰值算力（`params`、`decode`、`module_attribution`、`op_shapes`、`mem_inference`、`system`） | `scripts/bench_more.py` |
| 同上，`training` 键 | 真实训练一步的内存 | `scripts/bench_training.py` |
| 同上，`mem2` 键 | 激活值统计、梯度检查点对比 | `scripts/bench_mem2.py` |
| `charts/`（仓库内未保存，产物在开发机） | 所有图表 PNG | `scripts/build_ppt.py` |
| `slides/*.pptx` | 两套 PPT：`LLM_CPU_Inference_30min_Share`（12 页主线版）、`AI_Infra_Stack_30min_Share`（15 页基础设施版） | `scripts/build_ppt.py`、`scripts/build_infra_ppt.py`（复用 charts/） |
| `scripts/deploy.sh` | 一键部署：新环境建 venv、装依赖、跑通最小推理示例 | 手写（已在全新云主机端到端验证） |
| `images/chart-*.png` | README 用到的图表，从 `charts/` 里挑出来改名 | 手工复制 |
| `images/slide-XX.png` | PPT 页面截图 | LibreOffice 转 PDF，再用 `pdftoppm` 出图 |
| `images/0X-terminal-*.png` | 终端输出截图 | 开发机上把真实运行日志渲染成终端样式图片 |

脚本默认把结果读写到开发机的 `~/cpu-llm-demo/` 下，运行顺序是 `trace_cpu_inference.py` → `bench_more.py` → `bench_training.py` → `bench_mem2.py` → `build_ppt.py`。

## 硬性约定

1. **数字必须有实测依据。** README 和 PPT 里的每个数字都要能追溯到 `data/` 里的字段或某张终端截图。推算值、理论值、没测过的东西要明确写出“理论”“未实测”，不能和实测数字混在一起。
2. **数据变了就整条链路重跑。** 重测之后要重新生成图表、PPT、页面截图，并同步修改 README 里的数字；三处不一致比不更新更糟。
3. **不同批次的测量有 ±5% ~ 10% 的抖动。** 截图里的数字和 `data/` 里的数字来自不同批次，略有出入是正常的，改文档时以 `data/` 为准，不要为了“对上截图”去改数据。
4. **隐私红线。** IP、主机名、用户名、密码、token、许可证号、序列号、个人邮箱，一律不能出现在任何会提交的文件里（包括图片、PPT 元数据）。提交前做一次关键词扫描。
5. **不提交大文件。** 模型、数据集、虚拟机镜像都放在仓库外。
6. **截图口径。** 终端截图是“真实运行日志渲染成终端样式”，不是屏幕截图，文档里要保持这个说法。
7. **提交。** 提交信息用中文，一个主题一个提交；推送需要用户临时提供凭据，不要把凭据写进任何文件。
8. **合入即执行，不反复确认。** 用户说「合入 / 提交 / 推上去」时，一次做完 commit + push + 远端校验（用 GitHub API 拉远端 commit 与文件内容确认落地），不要每一步都回头问。只有涉及删除用户已有文件、覆盖未提交改动、触发重启/停服务、或需要用户提供额外凭据时才停下来问。

## 写作口径

- README 是面向读者的成稿，中文，先给结论再讲过程；不确定的地方直接说不确定。
- 模型的局限要写明，例如：BF16 在这台开发机的 CPU 上没有原生指令支持，走的是软件模拟，结论不能直接套到有 AVX-512 BF16 / AMX 的机器上。

## 已知缺口与下一步候选

按“补上之后最能提升说服力”排序：

1. **专用推理引擎对比缺失。** 曾尝试 llama.cpp 的 conda-forge 预编译版，在这台开发机上只有 6.8 tok/s，明显偏慢，不能代表它的真实水平，所以没有放进材料。要补这个对比，需要用针对 AVX2 优化的构建重测，并先弄清上次慢的原因。
2. **超参数对比每组只采样了 1 次。** 只能看趋势，不能下统计结论；应改成多个随机种子、统计长度分布和重复率。
3. **Prefill 只测了序列长度，没测 batch 维度。** “批量计算效率高”目前只有单条长序列的证据，应补 batch = 1 / 4 / 8 / 16 的吞吐曲线，才能支撑 Continuous Batching 那一段。
4. **投机解码、算子融合没有实测。** 目前只作为方向性介绍。
5. **分享 PPT 已于 2026-12 重构为 12 页**（原 18 页对 30 分钟偏紧的问题已解决）：沿"一次推理的过程"组织，训练内存与集合通信压缩为一页延伸内容。若要加页（如 hello 实验、llama.cpp 对比），注意保持 30 分钟节奏。
6. **Android 与 QNX 虚拟化是另一个独立项目**，不在本仓库范围内，不要在这里扩展。
