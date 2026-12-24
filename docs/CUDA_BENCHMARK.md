# RTX 4090 单卡实测

本文保留最初的算子基线。更新后的三精度 GEMM、完整 GPT-2 和持续训练见 [4090 训练报告](CUDA_TRAINING.md)。

2026-12-11，LiteTorch `3ccf499`。手写 FP16 前向投影为 **93.07 TFLOP/s**，同形状 cuBLAS 为 **129.99 TFLOP/s**。输入梯度的差距较大。残差 MLP 的两种混合精度配置在这台机器上均快于 PyTorch eager，FP32 较慢。PyTorch 的跨进程时延波动较大，建议以同卡 GEMM 对照作为当前性能结论。

## 运行条件和口径

- 单张 NVIDIA GeForce RTX 4090，驱动报告 49,140 MiB，SM89，驱动 595.80，CUDA 13.2，GCC 13.2.0，Release，Python 3.11.6，PyTorch 2.15.0，NumPy 1.26.4。CPU 配额相当于 8 核，`OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=2`。启动前 GPU 利用率为 0%，空闲 48,759 MiB。
- 固定种子 2026。禁用 TF32 和低精度中间归约，矩阵乘用 FP32 累加。三个独立进程各预热 5 次、采样 21 次，轮换调用顺序。下表按每项合并的 63 个样本计算分位数。
- 投影输入为 1,024 × 768，权重为 3,072 × 768。下表使用 C++ 循环、相同输入布局、相同流、预分配输出和 CUDA Event，每个样本连续调用 10 次，吞吐为 2MNK 除以每次调用的耗时中位数。cuBLAS 只用作显式对照。
- 训练步用同步墙钟计时。每个进程用相同输入、目标和初值，执行清梯度、LayerNorm、两层带偏置投影、tanh、残差、MSE、反向和 SGD 更新。混合精度只降低投影精度，参数与更新为 FP32。FP16 采用未缩放梯度。这个工作负载是单个残差 MLP，数据常驻显存。

## 手写 GEMM 与 cuBLAS

各格为 LiteTorch / cuBLAS，单位 TFLOP/s。括号里为同形状吞吐比。

| 计算 | FP32 | FP16 | BF16 |
|---|---:|---:|---:|
| 前向 X Wᵀ | 23.10 / 37.78 (61.1%) | 93.07 / 129.99 (71.6%) | 91.27 / 131.07 (69.6%) |
| 输入梯度 dY W | 18.22 / 35.80 (50.9%) | 69.49 / 111.02 (62.6%) | 70.22 / 110.77 (63.4%) |
| 权重梯度 dYᵀ X | 22.28 / 37.04 (60.2%) | 83.51 / 119.16 (70.1%) | 72.61 / 117.98 (61.5%) |

FP16 前向三轮的吞吐中位数均约 93.1 TFLOP/s。相同 FLOP 数下，输入梯度对应更长的归约维度和更少的输出块。后续可优先测量该形状的并行度、访存效率和分块选择。

## 残差 MLP 训练

| 投影精度 | LiteTorch p50 / p90 (µs) | PyTorch eager p50 / p90 (µs) | LiteTorch / PyTorch 首个采样步分配器峰值 (MiB) |
|---|---:|---:|---:|
| FP32 | 1,655.2 / 1,665.9 | 1,279.9 / 1,425.9 | 75.09 / 87.04 |
| FP16 | 764.7 / 805.9 | 1,531.6 / 1,727.2 | 69.04 / 79.04 |
| BF16 | 776.9 / 801.0 | 1,182.8 / 1,553.7 | 69.04 / 79.04 |

单独启动第四个进程，预热 15 组、采样 31 组，每组连续训练 5 步再同步。计时前后各有一次更新与逐参数校验，共 232 步。下表的误差取末步，梯度取各参数相对 L2 误差中的最大值。

| 投影精度 | LiteTorch / PyTorch 每步 p50 (µs) | LiteTorch 首步 → 末步 loss | loss 绝对误差 | 梯度相对 L2 | 参数最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| FP32 | 1,489.58 / 1,190.07 | 2.39999 → 2.32480 | 0 | 1.36e-6 | 1.49e-8 |
| FP16 | 618.51 / 1,474.03 | 2.39998 → 2.32480 | 0 | 9.27e-3 | 1.25e-6 |
| BF16 | 626.79 / 1,500.52 | 2.39998 → 2.32479 | 3.34e-6 | 4.02e-3 | 1.94e-6 |

三轮单步同步时，FP16 的 PyTorch 进程中位数范围为 1,044–1,576 µs，LiteTorch 为 758–766 µs。另在仅导入 PyTorch 的进程中按同结构、独立随机初值连续五步计时，FP32、FP16、BF16 分别约 958、1,702、1,584 µs。该诊断仅检验环境波动。端到端结果包含 Python 调度、类型转换、分配与同步开销，不能据此推断单个内核优势。完整 Transformer 训练和 torch.compile 对照留待后续阶段。

## FP16 公开接口

同步墙钟 p50，单位 µs，包含调用和输出分配。输入为上述投影规格，尾块广播用 [3,37,79] × [1,79,113]。

| 算子 | LiteTorch | PyTorch eager |
|---|---:|---:|
| 加法 | 28.8 | 43.5 |
| 广播偏置 | 29.4 | 43.9 |
| 步长切片加法 | 45.0 | 59.3 |
| 转置后连续化 | 37.7 | 53.4 |
| tanh | 26.8 | 39.2 |
| 末轴求和 | 29.2 | 46.6 |
| 按列求和 | 33.6 | 53.6 |
| softmax | 28.9 | 42.5 |
| Embedding | 50.0 | 67.1 |
| Gather | 44.0 | 50.0 |
| 前向 GEMM | 73.4 | 79.4 |
| 输入梯度 GEMM | 92.7 | 84.7 |
| 权重梯度 GEMM | 79.9 | 85.7 |
| 尾块广播 GEMM | 35.9 | 99.1 |

## 验证和资源

- [批量入口](../benchmarks/cuda.py) 的 smoke、small、gpt2、projection 均通过 FP32、FP16、BF16 差分。核对设备、形状、dtype、有限性、逐元素误差、相对 L2、传输快照、活跃内存、布局、索引、损失、反向和更新。梯度与参数在首步和末步核对。
- 补充脚本通过 376 项张量结果比对，覆盖两轴归约、softmax 反向、最长 13,001 元素的归约、带偏移和步长的矩阵乘、FP32 卷积和多头注意力。另核对卷积与注意力共 10 组参数梯度、随机种子重放、越界索引拒绝和释放后活动字节数。单卡环境未覆盖跨卡拷贝。
- 两轮训练监控均每 200 ms 采样一次 nvidia-smi，整卡已用显存的采样最大值为 732 MiB，退出后为 1 MiB。短暂峰值可能落在采样间隔内。分配器记录只覆盖各自管理的活动块。
- 独立拷贝测试每次搬运 128 MiB，5 次预热、21 次采样，按同步墙钟中位数计算。LiteTorch 与 PyTorch 的 D2D 单向有效载荷分别为 451.88、448.68 GB/s，合计读写分别为 903.76、897.36 GB/s。PyTorch 页锁定 H2D / D2H 为 20.69 / 15.05 GB/s。LiteTorch 分段上传为 16.36 GB/s，普通 `.cpu()` 为 2.24 GB/s，后者包含新建主机张量。两组主机端缓冲区策略不同。

## 复现

按 [README](../README.md#cuda-backend) 构建，然后在项目根目录执行。

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m benchmarks.cuda --profile smoke --dtype all --check-only --output build/smoke.json
for profile in small gpt2 projection; do
  python -m benchmarks.cuda --profile "$profile" --dtype all --output "build/$profile.json"
done
for run in 2 3; do
  python -m benchmarks.cuda --profile projection --dtype all --output "build/projection$run.json"
done
python -m benchmarks.cuda --profile projection --dtype all --warmup 15 --repeats 31 --inner 5 --output build/steady.json
```

远端归档 `work/temp_torch/phase2-3ccf499/lt-4090.zip` 含 JSON、监控 CSV 和补充脚本。原入口误读了外层工作区版本。归档时逐文件核对上传的 git archive，按 ZIP 提交注释校正 revision、写入源码包 SHA-256，dirty 标为未知。采样值保持原样。版本检测修复见 `3b8dafa`。

- 源码包 SHA-256 为 `b82acbfb03590cd1e33a3fac2f878c7af33258e330119a862b26d6e26da667a2`。
- 结果包 SHA-256 为 `6b97c15963d785e7d4f8cf9eb4ebf4bf66dd92f05b7156786f8f7545a7409da2`。
