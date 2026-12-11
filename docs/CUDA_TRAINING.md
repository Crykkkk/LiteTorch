# 单卡 RTX 4090 上训练 GPT-2 Small

> 当前结果见 [Phase 5](PHASE5.md)，早期基线见[三精度 GEMM 消融](GEMM_ABLATION.md)。下文记录的是两套框架同进程交替、PyTorch AMP 缓存关闭的早期结果。独立进程启用缓存后 BF16 排名反转。对外比较优先使用新结果。

2026-12-11，LiteTorch `aea6092`。1.244 亿参数，batch 1，序列长度 1,024。**BF16 完整 SGD 训练步达到 46,276 tokens/s**，相同输入与初始权重的 PyTorch SDPA + fused SGD 为 **38,825 tokens/s**。三轮独立进程的中位数吞吐比分别落在 1.176–1.201 之间。这个结果对应固定输入的单卡训练步。持续读取文本、做梯度裁剪与 AdamW 更新的结果单列。

## 同卡配对

| 精度与 PyTorch 配置 | LiteTorch p50 / p90，ms | PyTorch p50 / p90，ms | LiteTorch / PyTorch，tokens/s | 吞吐比 |
|---|---:|---:|---:|---:|
| BF16，SDPA + fused SGD | 22.128 / 22.486 | 26.375 / 26.861 | 46,276 / 38,825 | 1.192 |
| BF16，显式注意力 + 单张量 SGD | 22.109 / 22.374 | 30.968 / 36.396 | 46,316 / 33,066 | 1.401 |
| FP16，显式注意力 + 单张量 SGD | 21.744 / 21.958 | 35.655 / 36.430 | 47,093 / 28,720 | 1.640 |
| FP32，显式注意力 + 单张量 SGD | 53.061 / 53.285 | 41.809 / 42.008 | 19,299 / 24,492 | 0.788 |

- BF16 两组各运行三个独立进程，每个进程预热 5 次、测量 21 次。进程内交替先后顺序。FP16 和 FP32 各一轮。表中按合并样本的 p50 计算吞吐。按全部计时步数除以累计耗时，BF16 强对照为 46,160 / 38,995 tokens/s。[逐次样本和梯度误差](../benchmarks/results/rtx-4090-training/aea6092.json)保留到微秒。[聚合脚本](../benchmarks/results/rtx-4090-training/summarize.py)可直接复算表格。
- 两边均清空梯度、前向、计算交叉熵、反向并更新参数。每步前后同步，数据预置显存。输入为固定随机移位 token，种子 2026，学习率 0.0003，dropout 为 0。FP32 权重和 GEMM 累加，关闭 TF32 与 PyTorch 半精度中间归约，FP16 SGD 不做损失缩放。
- PyTorch 强对照调用 `scaled_dot_product_attention(is_causal=True)` 和 `SGD(fused=True)`，具体注意力内核由 PyTorch 分派。未测 `torch.compile`、CUDA Graph、其他 batch 或多卡。LiteTorch 使用手写 CUDA 内核，cuBLAS 仅用于单独的矩阵乘对照。FP32 和单算子仍有明显差距。
- BF16 强对照的活跃峰值为 1,891.8 / 1,746.0 MiB，分配器保留峰值为 2,176 / 1,780 MiB。PyTorch SDPA 更省显存。两个模型同进程驻留时，最终测试整卡采样最高 5,930 MiB。不同指标不能相加。
- 设备报告 NVIDIA GeForce RTX 4090、SM89、49,140 MiB，CUDA 13.2，Release，Python 3.11.6，PyTorch 2.15.0。LiteTorch CPU 后端与 PyTorch 算子线程数均为 1，`OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=2`。在远端核对了 Git 归档中的 80 个文件。

## 持续训练

以 [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 做可复现的训练压力测试。前 1,003,854 字节训练，末尾 111,540 字节验证，按连续区间划分。训练随机抽取窗口，每 250 步在相同的 16 个留出窗口上验证，另外记录初始值。全程 6,000 次 AdamW 更新，学习率 0.0001，权重衰减 0.1 只作用于矩阵，全局梯度范数裁剪为 1。下表计时从首次验证前开始，排除模型初始化和写日志文件。

| 版本 | 训练 p50 / p90，ms | 纯训练 tokens/s | 含 25 轮验证 tokens/s | 总时长 | 末次验证 loss |
|---|---:|---:|---:|---:|---:|
| [布局调整前](../benchmarks/results/rtx-4090-training/sustained-d0defad.json) | 27.382 / 27.569 | 37,366 | 36,662 | 167.58 s | 1.7132 |
| [最终版](../benchmarks/results/rtx-4090-training/sustained-aea6092.json) | 24.761 / 25.089 | 41,275 | 40,420 | 152.00 s | 1.7100 |

- 最终版 6,144,000 个训练 token，零跳步。验证交叉熵从 11.007 降至 1.710。每个 token 是一个原始字节，仍计算完整 50,257 维输出和梯度。窗口有重复，不能把样本量理解为独立文本总量，也不能与 GPT-2 BPE 的训练质量或吞吐直接比较。
- 最终版活跃峰值 2,766.4 MiB，CUDA 池保留峰值 3,008 MiB，整卡约每 300 ms 采样的最高值为 3,404 MiB。三者分别对应实际持有的块、包含空闲页的池与包含其他进程和上下文的设备总占用。采样可能遗漏短峰值。
- AdamW 结果是 LiteTorch 独立训练，包含采样、输入上传、前后向、梯度范数和更新。只有上节的 SGD 实验进行了 PyTorch 同步配对。

## 优化依据

| 改动 | 实测观察 |
|---|---|
| 让 CUDA 异步内存池跨同步保留工作集 | 原版 BF16 SGD 为 76.05 ms。保留阈值 3 GiB 时 50.72 ms，5 GiB 时 38.21 ms。没有预分配整块显存。阈值取设备显存的四分之一与 5 GiB 的较小值，另有 256 MiB 软件缓存。 |
| 融合 GELU、交叉熵、全局范数与 AdamW | 交叉熵按行以 FP32 计算最大值和指数和，反向重计算概率。物理梯度行距对齐到 50,304，逻辑类别仍为 50,257。AdamW 将反缩放、裁剪系数、矩更新、衰减和写回合并。短跑分段计时中更新从约 20 ms 降到 4 ms。 |
| 缩放、掩码与 softmax 合并 | 每行保留两个 FP32 统计量，反向按分数重算概率。上限 1,024，启用 dropout 或更长序列走组合路径。仍会构建平方级注意力矩阵。原生反向跟踪由 731 个节点降到 556 个，包含叶子和 Python 节点。 |
| 共享词表按参数布局转换精度 | [改动前](../benchmarks/results/rtx-4090-training/d0defad.json)先转置再转换，投影梯度是非连续视图。先转换再转置后，跟踪中的索引直接累加由 0 次变为 1 次，省去一张 147.24 MiB 梯度表的分配、清零和全表加法。BF16 强对照的 LiteTorch p50 从 24.860 降到 22.128 ms，活跃峰值持平，保留峰值从 2,496 降到 2,176 MiB。 |

前两项来自开发过程中的短跑，包含流上等待主机提交的时间。最后一项在两个独立提交上重复了完整对照。原版 `eebf6ff` 的 BF16 训练步为 13,464 tokens/s，主要损失来自频繁同步后的显存页回收，不能把全部收益归给 GEMM。

## 手写 GEMM 与 cuBLAS

输入 1,024 × 768，权重 3,072 × 768。同一流、输入布局和预分配输出，交错执行。每个 CUDA Event 样本在 C++ 内连续调用 10 次，以 2MNK 除以单次延迟。原版一轮 21 组，优化后三轮共 63 组。单位为 TFLOP/s。[分位数](../benchmarks/results/rtx-4090-training/projection.json)来自 `eebf6ff` 和 `d0defad`，后续词表布局提交没有更改矩阵乘。

| 精度 | 布局 | 优化前 | 优化后 | 同轮 cuBLAS | 占 cuBLAS |
|---|---|---:|---:|---:|---:|
| FP16 | 前向 | 93.25 | 94.56 | 130.43 | 72.5% |
| FP16 | 输入梯度 | 68.58 | 77.74 | 111.29 | 69.9% |
| FP16 | 权重梯度 | 83.64 | 89.37 | 120.07 | 74.4% |
| BF16 | 前向 | 91.23 | 90.39 | 130.71 | 69.2% |
| BF16 | 输入梯度 | 70.22 | 73.04 | 111.02 | 65.8% |
| BF16 | 权重梯度 | 72.82 | 80.52 | 118.89 | 67.7% |
| FP32 | 前向 | 23.12 | 23.11 | 37.48 | 61.7% |
| FP32 | 输入梯度 | 18.22 | 18.16 | 35.45 | 51.2% |
| FP32 | 权重梯度 | 22.28 | 22.24 | 36.98 | 60.1% |

在分发处验证两侧地址、主次步幅、batch 步幅和 tile 边界。满足条件的 Tensor Core 内核省去 K 循环中的尾块检查，其他形状保留通用路径。BF16 前向有约 0.9% 回退。强制所有形状使用 64 × 64 在大投影上明显变慢，保留了 64 × 128 选项。

## 数值验收与限制

- CUDA 运行时 164 项通过。额外的 376 项算子差分在 `d0defad` 通过。最终版单独覆盖了 AMP 共享词表、重复索引、重放、奇数词表、非连续输入、AdamW 矩、溢出跳步和检查点恢复。CPU 构建 124 项通过，40 个 CUDA 用例跳过。
- 配对实验在计时前与计时后检查各层隐藏状态、logits、loss、全部参数梯度和更新。BF16 强对照三轮末步全局梯度相对 L2 误差为 1.04%–1.07%。Tiny 的 BF16 前向重放命中 14 次，Mini 在学习率 0.0003 下末步梯度相对 L2 为 0.70%。
- **保留的失败用例**是 Mini BF16，batch 2，序列 256，SGD 学习率 0.01。各自独立训练时第 8 步开始有隐藏状态超出原容差，第 14 步最后一组隐藏状态有 11.6% 元素越界，最大绝对差 0.22945。每步把 LiteTorch 当前权重复制给 PyTorch 后再比较，14 步隐藏状态都在原容差内。这个实验支持多步舍入差异被放大的解释，无法保证高学习率轨迹等价。未放宽断言。Tiny BF16 的 Python 反向引擎单步对照另行通过。

## 复现

按 [README](../README.md#cuda-backend) 编译。下载 [Tiny Shakespeare 原文](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)到 `build/shakespeare.txt`，SHA-256 为 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`。以下命令在项目根目录执行。

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m pytest -q tests/runtime
mkdir -p build/measurements
for run in 1 2 3; do
  python -m benchmarks.gpt --profile gpt2 --device cuda --precision bfloat16 \
    --batch-size 1 --sequence-length 1024 --lr 0.0003 --warmup 5 --repeats 21 \
    --torch-attention sdpa --torch-sgd fused --output "build/measurements/sdpa-$run.json"
  python -m benchmarks.gpt --profile gpt2 --device cuda --precision bfloat16 \
    --batch-size 1 --sequence-length 1024 --lr 0.0003 --warmup 5 --repeats 21 \
    --output "build/measurements/explicit-$run.json"
  python -m benchmarks.cuda --profile projection --dtype all --warmup 5 --repeats 21 \
    --output "build/measurements/projection-$run.json"
done
python -m benchmarks.sustained --data build/shakespeare.txt --steps 6000 \
  --eval-every 250 --eval-batches 16 --output build/measurements/history.json
python benchmarks/results/rtx-4090-training/summarize.py
```

最后一条命令从仓库中的精简样本重算表格。持续训练的固定验证窗口每次由种子 2027 生成。对照中的训练输入与初始模型均使用种子 2026。

远端原始归档位于 `/home/jovyan/work/temp_torch/phase34-gpu/lt-4090-aea6092.zip`，共 112 个文件。包含完整精度计时、两轮逐步历史、原生反向跟踪、监控、测试及压力失败日志。归档 SHA-256 为 `3686c1b3ccd39df8efbf118493b3a6b95d3652314c47a5c68b0cd7e024d6eb1e`。最终版对应 `latest/` 与 `long/`，上一个版本对应 `result/` 与 `sustained/`。开发期短跑沿用了原版归档中的版本字段，按实验目录判别。最终两版均逐文件校验过 Git 归档。
