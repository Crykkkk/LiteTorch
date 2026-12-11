# Phase 5D · 严格 FP32 与热点矩乘调优

RTX 4090 上，GPT-2 Small 完整 SGD 训练步从 **46.81 降至 35.59 ms**，约 **28,773 tokens/s**。关闭 TF32，全程使用手写计算内核。吞吐为同卡 PyTorch eager 的 96.0%，为 Inductor reduce-overhead 的 90.7%。[结果摘要](../benchmarks/results/rtx-4090-training/phase5d.json)含 p90、调优选择、误差和单算子对照。

| 每步 p50，ms | 旧版复测 | 默认 | 调优 | PyTorch eager |
|---|---:|---:|---:|---:|
| FP32 | 46.807 | 37.397 | 35.589 | 34.165 |
| FP16 | 15.860 | 15.714 | 15.754 | 23.686 |
| BF16 | 15.873 | 15.835 | 15.826 | 20.406 |

同卡独立进程，124,439,808 参数，batch 1，序列长 1,024，固定输入和初值，种子 2026。每步包括清梯度、前向、交叉熵、反向和 SGD 更新。首次运行单列，预热 8 步，每步同步计时 31 步。PyTorch 2.15.0+cu132 启用 SDPA 和 fused SGD。严格 FP32 的编译对照为 32.285 ms，不含编译时间。单独允许 TF32 后，手写路径为 27.501 ms，PyTorch eager 为 26.812 ms。此时手写路径相对严格 FP32 参考的末步抽样梯度误差为 0.314%。

**调优成本**

FP32 选出 12 个热点，两次预热共 275 ms。按每步省 1.81 ms 粗估，扣掉两次普通预热后约 111 步摊平搜索开销。FP16、BF16 在这个模型上收益很小，建议保留默认路径。

**矩乘耗时**

训练步外另跑相同负载，用 CUDA Event 记录各次调用。词表 dX 将 K 分成 4 段，用 12 MiB 工作区，旧版、调优版和 cuBLAS 分别为 4.74、1.85、1.59 ms。各层投影累计从 23.66 降至 17.57 ms，cuBLAS 为 15.83 ms。仅把 LiteTorch 的矩乘换成 cuBLAS 并拆开偏置，整步为 33.17 ms。尝试过的 128×128 分块对整步帮助很小，已移除。

独立微基准用 C++ 交替启动手写内核与 cuBLAS，预分配输出。MLP 上投影的前向、dX、dW 依次为 158.71、153.59、120.32 µs，cuBLAS 为 131.48、136.50、135.16 µs。微基准单独调优，不含偏置，与整步内的调用条件不同。

**其他消融**

默认 FP32 为 37.40 ms。关闭分块注意力后为 39.28 ms，活跃分配峰值由 1,404 增至 2,561 MiB。单独关闭词表工作区后为 39.44 ms。两项分别相对默认配置测量。

**验证**

CPU 124 项通过，111 项依赖 CUDA。GPU 235 项通过，另有 376 项差分检查通过。配对运行在首步及 5 步预热、21 步计时后验证隐藏状态、logits、损失、全部参数梯度与更新。末次全量梯度相对 L2 误差为 FP32 3.87e-06、FP16 0.789%、BF16 1.062%。本地提交 `6b16098` 与远端 100 个源文件逐一核对。整卡每 300 ms 采样一次，峰值 4,218 MiB。原始记录保存在 `/home/jovyan/work/temp_torch/phase5d-gpu/phase5d-6b16098.zip`。

## 两次预热做了什么

```python
plans = lt.cuda.autotune_gemm(step, top_k=12, workspace_mib=32)
```

`step` 是无参回调，包含一次完整训练更新。第一次用 CUDA Event 累计每类矩乘的 GPU 时间。第二次遇到热点时，用相同输入反复写入尚未交给下游的输出，按三次计时中位数选方案。**回调实际执行两次，优化器也更新两次**。搜索失败会丢弃本次新方案，已执行的训练更新仍然有效。

- [调优器](../clownpiece/tensor/cuda/gemm_plan.cuh) 按设备、精度、M/N/K、两侧步幅和有无偏置区分工作负载。缓存只属于当前主机线程，稳态查表，不再计时。用 `lt.cuda.gemm_plans()` 查看，用 `lt.cuda.clear_gemm_cache()` 清除。未命中走默认分发。未对齐、尾块及未合并的多批次输入沿用通用内核。
- [FP32 GEMM](../clownpiece/tensor/cuda/simt.cuh) 用 FP32 FMA、异步双缓冲和向量读写。候选块为 64×64、64×128、128×64。两侧都沿 K 连续的宽块复用原有寄存器预取，搬运时完成转置。FP16/BF16 只在前两种块之间选。
- [长 K 矩乘](../clownpiece/tensor/cuda/gemm.cu) 可以将 K 分成 2、4 或 8 段并行计算，按固定顺序合并 FP32 部分和，最后只加一次偏置。归约顺序变化会带来舍入差异。工作区上限按单次操作计算，设为 0 可排除拆分。
- [FP32 因果注意力](../clownpiece/tensor/cuda/flash_fp32.cu) 支持头维 64、关闭 dropout 的合并 QKV。在线 softmax 和反向分块重算避免保存完整注意力矩阵。只请求损失时，词表工作区补到 50,304 行，交叉熵仍只计算 50,257 类。
- [TF32](../clownpiece/tensor/cuda/tf32.cuh) 需显式把前反向放进 `with lt.cuda.matmul_backend("tf32"):`。满足对齐条件的 FP32 矩乘对输入舍入后执行 Tensor Core MMA，累加保持 FP32。其他形状走原生路径。严格 FP32 的搜索不会选到 TF32 或 cuBLAS。

## 复现

使用 [CUDA 构建步骤](../README.md#cuda-backend)。每条命令独立启动一个进程。保持相同的预热和计时步数，调优占用其中两次预热。

```sh
for backend in native cublas tf32 torch; do
  python -m benchmarks.ablation --backend "$backend" --precision float32 --output "build/$backend.json"
done
python -m benchmarks.ablation --backend native --precision float32 --tune --output build/tuned.json
python -m benchmarks.ablation --backend torch --precision float32 --mode reduce-overhead --output build/compile.json
python -m benchmarks.ablation --backend torch --precision float32 --relaxed --output build/relaxed.json
python -m benchmarks.decoder_kernels --tune --repeats 21 --output build/kernels.json
python -m benchmarks.gpt --profile gpt2 --device cuda --precision float32 --batch-size 1 \
  --sequence-length 1024 --lr 0.0003 --warmup 5 --repeats 21 --tune \
  --torch-attention sdpa --torch-sgd fused --output build/pair.json
```
