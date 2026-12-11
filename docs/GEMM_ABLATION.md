# GPT-2 Small 三精度 GEMM 消融

> 本文保留 Phase 4 基线。当前手写矩乘、分块注意力与词表损失的实测见 [Phase 5](PHASE5.md)。

单张 RTX 4090，SM89，CUDA 13.2，PyTorch 2.15.0。一次只运行一个框架和一种配置。BF16 手写版达到 47,224 tokens/s，PyTorch eager 为 50,083，Inductor reduce-overhead 为 79,583。[上一轮配对实验](CUDA_TRAINING.md)在同一进程内轮流运行，并关闭 PyTorch AMP 权重缓存。改成独立进程、启用缓存后 BF16 排名反转。两个条件一起变化，无法给缓存单独归因。

## 完整训练步

单位为 ms，越小越好。模型 124,439,808 参数，1 × 1,024，词表 50,257，固定输入，种子 2026，学习率 0.0003。相同权重、移位标签、清梯度、前向、交叉熵、反向和 SGD，权重为 FP32。每组独立进程，首次执行单列，再预热 8 步、同步墙钟测 31 步。表中为 p50。[27 组数据](../benchmarks/results/rtx-4090-training/ablation.json)包含 p90、分阶段 CUDA Event 中位数、梯度采样和显存读数。

| 配置 | FP16 | BF16 | FP32 |
|---|---:|---:|---:|
| LiteTorch 原生融合 | 21.427 | 21.684 | 52.981 |
| LiteTorch 原生，独立 bias | 21.613 | 21.761 | 53.255 |
| LiteTorch cuBLAS，独立 bias | 25.589 | 22.790 | 34.608 |
| LiteTorch 混合，独立 bias | 21.594 | 21.741 | 34.540 |
| PyTorch eager | 23.613 | 20.446 | 34.104 |
| PyTorch compile default | 13.355 | 14.434 | 32.679 |
| PyTorch compile reduce-overhead | **12.935** | **12.867** | **32.269** |
| PyTorch eager，放宽计算精度 | 19.632 | 19.602 | 26.649 |
| PyTorch reduce-overhead，放宽计算精度 | 13.006 | 12.987 | 25.135 |

PyTorch 全部使用因果 SDPA、fused SGD，混合精度保留 autocast 默认权重缓存。编译范围为模型与损失，反向由 AOTAutograd 生成，SGD 单独执行。固定形状、fullgraph。前七行关闭 TF32 和半精度中间归约。最后两行保留半精度归约默认值，FP32 允许 TF32。额外 eager 组的 profiler 显示 FP16/BF16 走 Flash Attention，FP32 走 efficient attention。没有穷举 autotune 或证明理论上限。

reduce-overhead 的 FP16、BF16、FP32 首步分别为 17.52、17.38、14.93 秒，含编译和首次执行，不含构造模型。不同进程复用磁盘编译缓存，不能等同于完全冷启动。图私有内存池可能未反映在 PyTorch 活跃分配器计数中，尤其不能用 476 MiB 推断整卡峰值。

## 为什么更换 GEMM 不能保证更快

独立诊断每步记录 219 次 GEMM，包含 144 次常规投影、72 次注意力 batched GEMM 和 3 次共享词表投影。每类分别求和，去掉第一轮后对五轮取中位数。独立 bias 组均先将 GEMM 结果舍入为输出精度，再执行同一加法。混合组对半精度 M、N、K 中有任一维不是 8 的倍数的矩阵使用手写实现，其他交给 cuBLAS。FP32 混合组与全 cuBLAS 路径相同。

| 精度 | 常规投影，手写拆分 → cuBLAS | 注意力 GEMM | 词表头 | 整步 |
|---|---:|---:|---:|---:|
| FP16 | 6.84 → 5.57 | 2.17 → 1.97 | 2.99 → 6.88 | 21.61 → 25.59 |
| BF16 | 7.26 → 5.59 | 2.25 → 1.99 | 3.01 → 3.88 | 21.76 → 22.79 |
| FP32 | 26.52 → 15.78 | 6.62 → 6.02 | 13.15 → 5.13 | 53.26 → 34.61 |

FP32 的投影与词表头合计节省约 18.8 ms，与整步节省的 18.65 ms 接近。低精度下直接切到 cuBLAS 会遇到词表头输入梯度 dX 的异常代价。FP16 词表前向和 dW 分别仅需 0.666、0.494 ms，dX 却需 5.718 ms。混合组将 dX 降至 1.090 ms，整步接近原生。

进一步固定数据、地址布局和行距，计算 [1024,K] × [K,768]，将末尾 47 个元素填零。每组预热 5 次、采样 21 次，每次连续调用 3 次，输出预分配。

| cuBLAS dX | K = 50,257 | K = 50,304 |
|---|---:|---:|
| FP16 | 5.754 ms | 0.628 ms |
| BF16 | 2.755 ms | 0.623 ms |
| FP32 | 1.601 ms | 1.609 ms |

可以确认该形状对低精度 cuBLAS 有强烈影响，具体内部选核原因未验证。实验不含打包成本。当前默认仍为手写融合，混合分发仅作显式选项。

## 剩余差距

BF16 手写版的清梯度及前向含损失、反向、更新分别为 9.36、10.63、1.82 ms。reduce-overhead 为 4.00、7.19、1.63 ms。差距主要落在前向与反向。即使混合分发将常规投影从 7.26 降至 5.58 ms，整步仍为 21.74 ms。Event 包括流等待主机提交的空隙，分段计时与墙钟测量分开执行，各自中位数不可直接相加。融合、显式注意力矩阵、主机提交和编译调度各自贡献多少仍需进一步隔离。

首步及第 41 步检查 loss，并对每个参数及其梯度各取 256 个位置。相对严格 eager，严格精度组末步采样梯度相对 L2 最大约 3.20%，绝对 loss 差最大约 0.00109。抽样用于诊断，不等同于逐元素通过。CUDA 运行时 169 项通过，CPU 124 项通过、45 项跳过。原生拆分 FP32 组已生成完整记录后，批处理脚本因运行期间修改而报错，另起独立进程复跑成功，测得 53.184 ms，表中保留首次 53.255 ms。

## 复现

按 [README](../README.md#cuda-backend) 构建，在项目根目录串行运行。默认后端可通过 `with lt.cuda.matmul_backend("cublas"):` 临时切换，作用域须覆盖 backward，退出会恢复。测量程序按调用线程设置。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
out=build/ablation
mkdir -p "$out"
for dtype in bfloat16 float16 float32; do
  for backend in native native-split cublas hybrid; do
    python -m benchmarks.ablation --backend "$backend" --precision "$dtype" --output "$out/$backend-$dtype.json"
  done
  for mode in eager default reduce-overhead; do
    python -m benchmarks.ablation --backend torch --mode "$mode" --precision "$dtype" --output "$out/$mode-$dtype.json"
  done
  python -m benchmarks.ablation --backend torch --mode eager --relaxed --precision "$dtype" --output "$out/relaxed-$dtype.json"
  python -m benchmarks.ablation --backend torch --mode reduce-overhead --relaxed --precision "$dtype" --output "$out/fast-$dtype.json"
done
python -m benchmarks.vocab_gemm --output "$out/vocab.json"
python -m benchmarks.ablation_report "$out" > build/ablation-summary.json
```

远端原始记录位于 `/home/jovyan/work/temp_torch/phase34-gpu/lt-ablation-80739d2.zip`。测试从 `aea6092` 的归档增量部署，原始 revision 字段仍为基底。实现与测试收录在 `80739d2`，混合分发及诊断字段在首批实验之后加入。
