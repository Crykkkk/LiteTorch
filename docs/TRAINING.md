# LiteTorch 反向引擎与 GPT 训练

实测版本为 `aace42c`。机器为 Apple M5，CPU FP32，LiteTorch 顺序后端启用 SME 和 NEON，PyTorch 2.15.0 eager 的算子线程数设为 1。两个框架在同一进程中交替先后执行。以下是本机结果，CUDA 新路径仍需在 4090 验收。

## 训练步吞吐

两个模型使用相同初值、同一批移位 token 和共享词表权重。计时包括清梯度、前向、交叉熵、反向和 SGD 更新。两边均关闭 dropout，使用显式注意力，PyTorch 侧使用 eager 算子。初始化、数据准备、逐层比较和第一次检查均在计时区间外。固定输入便于对齐数值，学习曲线另用变动输入和 AdamW 检验。

| 模型与原始数据 | 参数量 | batch × 序列 | LiteTorch p50 / p90 (ms) | PyTorch p50 / p90 (ms) | tokens/s，LiteTorch / PyTorch | 吞吐比例 | LiteTorch 峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Tiny](../benchmarks/results/apple-m5-training/tiny.json) | 445,952 | 2 × 64 | 3.492 / 3.665 | 3.395 / 3.547 | 36,655 / 37,698 | 97.2% | 5.66 MiB |
| [Mini](../benchmarks/results/apple-m5-training/mini.json) | 12,417,024 | 1 × 64 | 28.477 / 31.301 | 24.267 / 24.498 | 2,247 / 2,637 | 85.2% | 152.84 MiB |
| [GPT-2 Small](../benchmarks/results/apple-m5-training/gpt2.json) | 124,439,808 | 1 × 128 | 300.937 / 303.454 | 277.306 / 279.649 | 425.3 / 461.6 | 92.1% | 1,389.35 MiB |
| [GPT-2 Small](../benchmarks/results/apple-m5-training/gpt2-full.json) | 124,439,808 | 1 × 1,024 | 3,583.753 / 4,176.729 | 3,148.350 / 3,170.790 | 285.7 / 325.2 | 87.9% | 3,061.40 MiB |

比例为 LiteTorch 吞吐除以 PyTorch 吞吐。峰值是 LiteTorch 分配器在计时阶段的活动块容量，包含模型和梯度，排除空闲缓存、Python 对象和框架外内存。PyTorch CPU 分配器峰值未采集。每行是一轮配对测量，测量次数见下方命令。小样本 p90 仅供定位波动。结果不代表多线程 CPU、优化注意力或 GPU 训练的相对性能。

### 长序列复测

[第一轮完整上下文](../benchmarks/results/apple-m5-training/gpt2-full-before.json)使用 `44ce62a`。该版本只对共享矩阵的 batch 合并执行 SME，多头注意力的独立矩阵会走通用路径。随后增加按 batch 步幅定位矩阵、逐头复用工作区的 SME 路径，将连续末轴的 softmax 反向改成行内点积和一次输出，免去两张注意力大小的临时张量。

在 1 × 1,024、相同预热和采样次数下，LiteTorch p50 从 7.138 降到 3.584 秒，同轮 PyTorch p50 分别为 3.348 和 3.148 秒。两轮吞吐比分别为 46.9% 和 87.9%。两项优化一起启用，未单独测各自的贡献。

### 数值校验

每轮计时前、后各额外做一个成对训练步。比较 embedding 输出、每层残差、末层归一化、logits、loss、每个参数的梯度和更新后的权重。FP32 逐元素使用 `atol=2e-5`、`rtol=3e-4`，并要求整组梯度的相对 L2 误差不超过 `1e-3`。下表为计时后额外一步，原始 JSON 另含首步误差和每个样本的延迟。

| 配置 | logits 最大绝对误差 | 梯度最大绝对误差 | 梯度相对 L2 | 参数最大绝对误差 |
|---|---:|---:|---:|---:|
| Tiny | 8.94e-7 | 1.47e-6 | 3.87e-6 | 1.12e-8 |
| Mini | 9.57e-6 | 8.17e-6 | 8.37e-6 | 1.19e-7 |
| GPT-2 Small，128 token | 1.48e-5 | 2.95e-6 | 6.44e-6 | 1.19e-7 |
| GPT-2 Small，1,024 token | 7.57e-6 | 7.75e-7 | 2.55e-6 | 1.19e-7 |

## 从拓扑调度到训练热点

- [C++ 图执行器](../clownpiece/tensor/autograd_bindings.cc)为每次反向独立创建梯度槽和未完成依赖计数。相同叶子按对象身份合并，输入槽按输出编号区分。独占且连续的梯度可原地累加。自定义 Python 反向抛错时，尚未提交的叶子梯度会丢弃。已开始释放的图在错误后需要重新前向。
- [原生求导规则](../clownpiece/tensor/autograd.cc)只保存反向需要的数据。视图沿用底层 Storage 的写入计数。修改反向需要的数据会报错，单纯依赖形状的梯度仍可计算。默认 `backward()` 支持重复调用。训练器用 `retain_graph=False` 在执行完各节点后释放保存值和上游引用。保留图可并发反向，释放图时需要独占访问。当前支持一阶求导。
- [Tiny 反向记录](../benchmarks/results/apple-m5-training/tiny-trace.json)有 94 个节点，其中 28 个叶子、64 个原生计算节点和两个通过 Python 执行的 Chunk 节点。6 次梯度累加都复用了缓冲区，其中一次直接将 Embedding 梯度加进输出层的已有梯度。GPT-2 Small 词表为 50,257 × 768，少分配一张 FP32 表约节省 147.24 MiB 的临时空间。分配器峰值还取决于各张量的存活时段。
- 原来的 SME 路径遇到 K 大于 16,384 时会退出。现在按深度分段，将上一段输出重新载入 ZA，按原始顺序继续外积。高矩阵按行分块限制打包空间，边界用掩码处理。针对 50,257 长内积、跨块尾行及尾列做了 FP64 参考检查。
- [CPU 原始计时](../benchmarks/results/apple-m5-training/cpu-native.json)在图已建立、计时只覆盖反向的条件下，32 次加法链 LiteTorch / PyTorch 中位数为 31.58 / 54.79 µs。8 个输出共用激活和权重时为 45.67 / 74.79 µs。后者也包含乘法、tanh 求导和归并。另有[旧 Python 引擎独立进程结果](../benchmarks/results/apple-m5-training/cpu-python.json)，每个进程均包含各自配对的 PyTorch 数据。

```python
import litetorch as lt

x = lt.randn([4, 128], requires_grad=True)
with lt.autograd.profile() as traces:
    x.tanh().pow(2).sum().backward(retain_graph=False)
trace = traces[0]
print(trace["nodes"], trace["memory"], trace["events"][:2])
```

事件的 `us` 包含主机侧提交与梯度分发时间。CUDA 异步工作需要另用设备事件测量。`saved_bytes` 按原生节点引用的逻辑元素计算，跨节点共享值和视图可能重复计入，不能直接求和估算峰值。

## 图重放

[lt.compile](../litetorch/graph.py) 首次按输入签名执行 eager 并建立前向程序，再次调用时读取当前输入和权重，重新构建反向边。签名检查形状、布局、类型、设备、别名、梯度模式、混合精度、模块状态和受支持的闭包。默认缓存 8 个签名并按最近使用顺序淘汰。支持查看 `plan.nodes`、`plan.live_ranges` 与 `cache_info()`。

重写器识别单次使用、连续 FP32 的 `x @ w.transpose(0, 1) + b`。CPU 在 GEMM 的输出缓冲区加偏置，CUDA 接入已有的带偏置投影。可用 `fuse=False` 禁用。遇到读取张量值、原地写入、训练态 dropout 等情况，相关签名回退到 eager。只编译纯前向，避免依赖变化的全局状态和任意 Python 副作用。修改全局配置后需调用 `clear_cache()`。

[Tiny 重放对照](../benchmarks/results/apple-m5-training/tiny-replay.json)包含 58 个前向操作，两个签名共命中 28 次，首次执行和捕获两个前向共 72.31 ms。稳态 p50 为 3.478 ms，eager 为 3.492 ms。两者仅相差约 0.4%，单次测量不足以说明重放有稳定加速。GPT 本身已直接使用原生 Linear，此处主要验证重放和参数更新语义。当前生成的是 Python 调用序列，尚未使用 CUDA Graph。

## AdamW 训练与恢复

[训练入口](../litetorch/training.py)支持 `tiny`、`mini` 和 `gpt2`。初始化、采样、dropout 使用独立随机数生成器，采样和 dropout 状态会存入检查点。模型为 pre-norm 因果解码器，包含位置向量、QKV 投影、缩放点积注意力、tanh 近似 GELU 和输入输出权重共享。开启 dropout 时由 CPU 生成掩码，CUDA 模式下需上传。注意力仍显式保存序列长度平方规模的中间值。

```sh
python -m litetorch.training --preset tiny --block-size 64 --batch-size 2 --grad-accum 2 --dropout 0.1 --steps 20 --checkpoint build/tiny.zip --checkpoint-every 5
python -m litetorch.training --resume build/tiny.zip --steps 40 --history build/history.json
```

- `--steps` 指恢复后要达到的总步数。默认数据为周期序列，用于快速检查训练链路。传入 `--data-dir` 时读取 `train.bin` 和 `val.bin`，采用无头小端整数流，默认 uint16，亦支持 uint32、int32、int64。每个样本读取连续 T+1 个 token，前 T 个作输入，后 T 个作目标。使用 `--vocab-size` 覆盖词表大小。
- AdamW 只对矩阵做权重衰减。微批次归一化累积后，先反缩放，再按全局梯度范数裁剪。CUDA 可以使用 `--device cuda:0 --dtype bfloat16` 或 `float16`，FP32 权重和优化器状态保留。FP16 溢出时跳过整次更新并回退损失缩放。
- 在步边界用临时文件、刷盘和原子替换保存 ZIP，包含 JSON、模型和两个 AdamW 矩的原始字节。恢复时检查配置、数据 SHA-256、张量尺寸、优化器步数和随机状态，再写入已有参数对象。测试验证启用 dropout 的 CPU 续训与连续运行逐元素相同。CUDA 重复索引的浮点原子加法次序可能变化。
- [40 步 AdamW 对照](../benchmarks/results/apple-m5-training/adamw.json)从 `course-final` 的 `clownpiece/tensor.py` 取 27,889 个训练字节，从 `clownpiece/nn/layers.py` 取 10,920 个验证字节。每字节一个 token，2 × 64、累积 2 次，共 10,240 个训练 token。每 5 步采样 8 个验证批次。LiteTorch 在第 20 步保存并重建训练器，PyTorch 连续训练，两边独立地按同种子采样。
- 验证交叉熵由 5.4017 降到 3.5274。40 次训练 loss、全局梯度范数、9 次验证 loss 对照的最大绝对差分别为 7.15e-7、1.43e-6、4.47e-7。此小语料实验检验训练器与恢复行为，无法据此判断通用语言建模能力。

## 复现

按 [README](../README.md) 构建后从仓库根目录执行。训练曲线的默认输入需要保留 `course-final` 标签，也可传入自备的 uint16 字节数据目录。

```sh
python -m benchmarks.cpu --profile small --warmup 10 --repeats 51 --output build/cpu-native.json
LT_AUTOGRAD_ENGINE=python python -m benchmarks.cpu --profile small --warmup 10 --repeats 51 --output build/cpu-python.json
python -m benchmarks.gpt --profile tiny --batch-size 2 --sequence-length 64 --warmup 5 --repeats 21 --trace build/tiny-trace.json --output build/tiny.json
python -m benchmarks.gpt --profile tiny --batch-size 2 --sequence-length 64 --warmup 5 --repeats 21 --replay --output build/tiny-replay.json
python -m benchmarks.gpt --profile mini --batch-size 1 --sequence-length 64 --warmup 3 --repeats 11 --output build/mini.json
python -m benchmarks.gpt --profile gpt2 --batch-size 1 --sequence-length 128 --warmup 2 --repeats 7 --output build/gpt2.json
python -m benchmarks.gpt --profile gpt2 --batch-size 1 --sequence-length 1024 --warmup 1 --repeats 5 --output build/gpt2-full.json
python -m benchmarks.trajectory --steps 40 --output build/adamw.json
```

GPU 恢复后先按[路线图](ROADMAP.md)复测 Phase 2。新训练基准可先使用 `python -m benchmarks.gpt --profile tiny --device cuda:0 --precision float32 --check-only`。对照进程同时持有两套模型及其梯度，应先确认可用显存，再增加规模。
