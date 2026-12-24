# Phase 5 · 单卡 GPT-2 训练与手写 CUDA 内核

后续严格 FP32、TF32 和热点矩乘调优见 [Phase 5D](PHASE5D.md)。下表保留本阶段原始口径。

在 RTX 4090 上，124,439,808 参数的 GPT-2 Small 使用手写 CUDA 路径，BF16 完整 SGD 训练步达到 **约 64,440 tokens/s**。吞吐为同卡 PyTorch eager 的 **1.28 倍**，为 Inductor reduce-overhead 的 **81.0%**。另用 AdamW 训练 1,024,000 个字节 token，含验证实测 **53,102 tokens/s**。

## 完整训练步

| 精度 | 上一版复测，ms | 当前 p50 / p90，ms | PyTorch eager，ms | PyTorch compile，ms | 当前吞吐相对 eager / compile |
|---|---:|---:|---:|---:|---:|
| BF16 | 21.742 | 15.890 / 16.285 | 20.331 | 12.876 | 127.9% / 81.0% |
| FP16 | 21.297 | 15.859 / 15.974 | 23.510 | 12.930 | 148.2% / 81.5% |
| FP32 | 52.866 | 46.830 / 47.016 | 34.200 | 32.279 | 73.0% / 68.9% |

每组独立进程。固定输入与权重初值，batch 1，序列长 1,024，词表 50,257，种子 2026。每步清梯度、前向、交叉熵、反向和 SGD 更新，学习率 0.0003。首次运行单列，预热 8 步，计时 31 步，每步同步，按 1,024 除以 p50 估算吞吐。两边保留 FP32 权重和矩乘累加，关闭 TF32 和半精度中间归约。FP16 在这组对照中不做梯度缩放。PyTorch 2.15.0+cu132 使用 AMP 权重缓存、SDPA、fused SGD，compile 组编译模型与损失，使用 reduce-overhead。未计编译时间。该表只涵盖此工作负载。

## BF16 消融

| 按顺序打开功能 | 每步 p50，ms | 峰值活跃分配，MiB |
|---|---:|---:|
| 新 GEMM，显式注意力 | 19.790 | 1,816.6 |
| 加分块因果注意力 | 16.880 | 1,236.0 |
| 加残差与 LayerNorm 融合 | 16.215 | 1,236.0 |
| 加词表投影与损失共用工作区 | 15.890 | 1,189.6 |

最大单项收益来自分块注意力，每步减少 2.91 ms 和 580.6 MiB。注意力内部的矩乘由 MMA 指令直接完成，通用 GEMM 调用从每步 219 次减到 147 次。表中为依次打开功能的增量，存在交互效应。显存记录 LiteTorch 分配器峰值活跃容量，设备上下文、缓存和其他进程另计。PyTorch compile 的图内存池统计口径不同，不作横向显存比较。

**单算子仍有差距。** BF16 的 1,024×768 到 3,072 维 MLP 投影，手写版前向、输入梯度、权重梯度分别为 45.06、45.77、47.00 µs，cuBLAS 为 35.12、41.37、38.52 µs。三者相加后达到 cuBLAS 吞吐的约 83%。矩乘在 C++ 中交替测量，预分配输出。合并 QKV 的 BF16 注意力前反向在序列长 1,024、头维 64 时测得 193.54 µs，PyTorch SDPA 调用链为 439.26 µs。后者随进程波动明显，CUDA Event 区间包含自动求导、拆分与合并布局、主机提交空隙，不宜解读为纯内核速度比。

## 正确性与持续训练

- CUDA 运行时 216 项通过，独立差分检查 376 项通过。本地 CPU 124 项通过，92 项需要 CUDA。另在同一进程中用相同初值及样本对照 PyTorch，首步及 5 次预热、21 次计时后的下一步核对隐藏状态、logits、loss、所有梯度与参数。AMP 在非计时验证中另做一次确定性前向提取 logits，梯度来自实际的损失路径。最后一次全量梯度相对 L2 误差为 BF16 1.061%、FP16 0.799%、FP32 0.000609%。独立进程 31 步测试另作抽样，详见[数据](../benchmarks/results/rtx-4090-training/phase5.json)。
- Tiny Shakespeare 原始字节按位置切为 90% 训练、10% 验证，保留 GPT-2 模型和词表大小。BF16 AdamW，学习率 0.0001，1,000 次更新，耗时 19.284 秒，训练步 p50 18.756 ms，峰值活跃分配 2,138.9 MiB。每 250 步使用相同的 16 个留出窗口，验证交叉熵依次为 11.0069、2.5250、2.5130、2.5237、2.4845。该实验检查短程训练稳定性，数据和分词与 GPT-2 预训练不同。
- 本地实现为 `5b1f53d`，与远端核对 96 个归档文件。旧基线为 `e13edac`，同轮 PyTorch 参照在最终归档前运行，原始记录沿用基底版本字段，PyTorch 计时逻辑相同。最终测试期间整卡采样峰值 5,338 MiB。远端原始记录为 `/home/jovyan/work/temp_torch/phase5-gpu/phase5-5b1f53d.zip`。

## 代码怎么读

1. 从 [MMA 指令](../clownpiece/tensor/cuda/mma.cuh) 开始。一个 warp 算 16×8，沿 K 轴每次累加 16 个元素，每个线程持有 4 个 FP32 结果。[GEMM](../clownpiece/tensor/cuda/gemm_kernels.cuh) 用异步拷贝交叠搬运和计算，按行异或置换共享内存地址，使用 `ldmatrix` 装入寄存器。偏置在写回前相加。FP32 单独用 SIMT，关闭 TF32。
2. 看 [注意力](../clownpiece/tensor/cuda/flash.cu) 的 `online` 和 `attention`。每次加入一块键值，先用新旧行最大值之差缩放已有分母和输出，再加上新块的贡献。前向只留输出和每行的 log-sum-exp，反向从 QKV 重算概率。dQ 按查询分工，dK 和 dV 按键值分工，多做一次分数计算，换来独立写回。输入为合并的 QKV，支持 FP16/BF16、头维 64 或 128、因果遮罩和关闭 dropout 的场景。其他配置保留显式路径。
3. 看 [解码器](../litetorch/gpt.py) 怎样跨层传递残差和归一化结果。[双输出 LayerNorm](../clownpiece/tensor/cuda/fused.cu) 让残差保持 FP32，同时直接输出投影所需精度。宽度上限 1,024。12 层共融合 23 处，首尾归一化单独计算。
4. `model(tokens, targets=targets)` 只返回平均损失。混合精度下，[VocabLoss](../clownpiece/tensor/cuda/bindings.cc) 在权重转换时把 50,257 行补到 50,304 行，交叉熵只归约真实类别。反向用 dLogits 覆盖私有 logits，补齐部分的梯度置零。计算完 dX、dW 后释放大缓冲区，再转换 FP32 权重梯度。保留图再次反向时重算投影。常规 `model(tokens)` 仍返回 50,257 维 logits。

## 实测后删掉了什么

- 只改变线程块遍历顺序，FP16 词表前向从 1,326 降至 771 µs。先扫短轴让相邻线程块有机会复用权重。未采集硬件缓存命中率。
- 64×128 分块全部使用三级流水时，FP16 词表 dW 从 576 增至 628 µs。最终保留宽块双缓冲，窄块三级流水。额外的尾块硬件补零和更宽的注意力反向分块也没有稳定收益。
- 另写了训练态 Linear + bias + GELU 写回实验，保留反向所需的预激活值。1,024×768×3,072，5 轮预热，31 轮交替，每轮 20 次调用。融合版与拆分版结果逐位相同。向量写回后 FP16 耗时 57.70 / 55.96 µs，BF16 耗时 57.34 / 55.71 µs，主路径保留独立 GELU。

## 复现

按 [README](../README.md#cuda-backend) 构建 CUDA 扩展。一次只运行一个测量进程。以下在仓库根目录执行，`$TEXT` 为与[早期训练](CUDA_TRAINING.md)相同的 Tiny Shakespeare 原始文本。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
out=build/phase5
mkdir -p "$out"
python -m pytest -q tests/runtime
python -m benchmarks.decoder_kernels --output "$out/kernels.json"
for p in bfloat16 float16 float32; do
  python -m benchmarks.ablation --backend native --precision "$p" --output "$out/native-$p.json"
  for mode in eager reduce-overhead; do
    python -m benchmarks.ablation --backend torch --precision "$p" --mode "$mode" --output "$out/$mode-$p.json"
  done
  python -m benchmarks.gpt --device cuda --profile gpt2 --batch-size 1 --sequence-length 1024 \
    --precision "$p" --lr 0.0003 --warmup 5 --repeats 21 --torch-attention sdpa --torch-sgd fused \
    --output "$out/pair-$p.json"
done
for bits in 000 100 110; do
  LT_FLASH=${bits:0:1} LT_FUSED_NORM=${bits:1:1} LT_VOCAB_LOSS=${bits:2:1} \
    python -m benchmarks.ablation --backend native --precision bfloat16 --output "$out/$bits-bfloat16.json"
done
python -m benchmarks.ablation_report "$out" > build/phase5-summary.json
python -m benchmarks.sustained --data "$TEXT" --steps 1000 --eval-every 250 --eval-batches 16 --output "$out/history.json"
```
