# CPU 训练与算子实测

**结论**　在 Apple M5 上，LiteTorch 完成一次残差 MLP 训练步的中位耗时为 11.88 ms，同机 PyTorch eager 为 9.69 ms，吞吐达到其 81.6%。线性投影前向约 598 GFLOP/s，输入梯度仍是三种矩阵乘里差距最大的一项。这里的 `gpt2` 表示 GPT-2 Small 的 MLP 投影尺寸，工作负载只覆盖一个残差 MLP。

## 测量范围

- 代码版本 `bf1b034`，干净工作树。macOS 26.5.2、Apple LLVM 21、Release、Python 3.12.16、PyTorch 2.15.0、FP32。LiteTorch 为 seq，启用了 SME 和 NEON。PyTorch 设置 `torch.set_num_threads(1)`。两端均按框架单线程配置，未做绑核或系统库内部线程控制。
- 启动三个独立进程，每进程每项预热 8 次、采样 31 次。交替两端顺序，用单调时钟计量 Python 调用到 CPU 完成的时间。汇总 93 个样本，不丢弃慢样本。相对吞吐为 PyTorch p50 除以 LiteTorch p50。原始 JSON 在 [results/apple-m5](../benchmarks/results/apple-m5/)。
- 固定种子 2026，同一输入、权重和上游梯度。输入形状为 [1,128,768]，权重为 [3072,768]。前向 `X Wᵀ`、输入梯度 `dY W` 和权重梯度 `dYᵀ X` 分开计时，每次计算量为 2 × 128 × 768 × 3072 FLOP。布局操作包含在计时中。投影前反向含清梯度、前向、建图和反传，不含 bias。
- `backward_32_add` 只计预建 32 层加法链的反向。训练步含清梯度、LayerNorm、两层带偏置投影、中间 tanh、残差相加、MSE、反传及 SGD 更新。输入与目标为固定合成数据。初始化、数据转换、校验在计时外。
- 每个进程在首次更新和第 41 次更新后校验 loss、全部梯度与参数，容差为 atol 2e-5、rtol 2e-4。末次校验的 loss 从初始约 2.378 降至约 2.313。这只能验证短程数值行为。下表后列出三轮末次校验的最大绝对误差。

## 主结果

Apple M5 · gpt2 · float32 · 3 × 31 samples · PyTorch 2.15.0

| Workload | LiteTorch p50 / p90 (µs) | PyTorch p50 / p90 (µs) | Relative throughput |
|---|---:|---:|---:|
| add | 22.17 / 22.57 | 19.42 / 19.74 | 87.6% |
| add_bias | 16.12 / 16.61 | 13.21 / 13.46 | 81.9% |
| add_transposed | 28.83 / 29.69 | 21.33 / 21.87 | 74.0% |
| sum_last | 12.21 / 12.42 | 7.54 / 8.37 | 61.8% |
| tanh | 108.00 / 112.01 | 372.00 / 377.90 | 344.4% |
| softmax | 104.04 / 133.32 | 162.12 / 197.70 | 155.8% |
| gemm_nt | 1010.00 / 1907.58 | 946.75 / 2831.91 | 93.7% |
| gemm_dx | 1424.75 / 2512.39 | 970.08 / 1577.37 | 68.1% |
| gemm_dw | 944.79 / 1029.79 | 787.67 / 872.01 | 83.4% |
| linear_fwd_bwd | 3242.96 / 3690.34 | 2693.79 / 3141.97 | 83.1% |
| backward_32_add | 73.17 / 77.60 | 56.00 / 59.60 | 76.5% |
| mlp_sgd_step | 11880.50 / 12730.79 | 9692.88 / 10682.86 | 81.6% |

- loss_max_abs = 2.384e-07
- gradient_max_abs = 9.022e-10
- parameter_max_abs = 5.96e-08

## 如何解读

- 投影前向在三个独立进程里的 LiteTorch p50 分别为 0.932、1.703 和 0.773 ms。主表报告合并分布。受系统调度影响，单次最快值不宜作为持续吞吐。
- 另测小尺寸 [4,64,128]，同样预热 8 次，单进程采样 31 次。LiteTorch / PyTorch 的线性投影前反向为 274.50 / 171.67 µs，训练步为 1.245 / 1.092 ms。原始记录见 [small.json](../benchmarks/results/apple-m5/small.json)。
- 分配器在首个正式训练步记录到新增活动峰值 8,397,056 字节，缓存复用 423 次，新申请 0 次。该值相对步前基线，包含按容量取整的张量与打包缓冲区，不含 Python、栈和系统库，不能等同于进程 RSS。
- [内存回归测试](../tests/runtime/test_numerics.py) 单独检查 [64,2,128] 输入与 [256,128] 权重。逐 batch 产生权重梯度需要 8 MiB 临时张量，直接归约路径要求反向新增峰值小于 2 MiB。

## 复现

完成 [README](../README.md) 的 Release 构建后，在仓库根目录执行。原始数据的重新汇总只依赖 NumPy。

```sh
for n in 1 2 3
do
  python -m benchmarks.cpu --profile gpt2 --warmup 8 --repeats 31 --output "build/results/gpt2-$n.json"
done
python -m benchmarks.report build/results/gpt2-*.json
python -m benchmarks.cpu --profile small --warmup 8 --repeats 31 --output build/results/small.json
python -m benchmarks.report benchmarks/results/apple-m5/gpt2-*.json
```

切换硬件、编译选项或精度后单独报告。可用 `LT_DISABLE_SME=1` 对照 NEON 回退路径。Arm 流式函数与 ZA 状态声明遵循 [Arm C Language Extensions](https://arm-software.github.io/acle/main/acle.html)。
