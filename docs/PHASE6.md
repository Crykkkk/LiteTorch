# Phase 6 · CUDA Graph 训练与显存复用

在单张 RTX 4090 上，用手写 CUDA 内核执行 GPT-2 Small 完整 SGD 训练步，**BF16 为 78,642 tokens/s，FP16 为 79,031 tokens/s**。两者分别达到同卡 PyTorch Inductor 吞吐的 99.1% 和 99.9%。严格 FP32 仍有差距。另用 AdamW 训练 1,024,000 个原始字节 token，含验证达到 **58,386 tokens/s**。

## 同卡训练步

| 精度 | LiteTorch p50，ms | PyTorch eager，ms | torch.compile，ms | LiteTorch tokens/s | 相对 compile 的吞吐 |
|---|---:|---:|---:|---:|---:|
| BF16 | 13.021 | 20.374 | 12.908 | 78,642 | 99.1% |
| FP16 | 12.957 | 23.590 | 12.944 | 79,031 | 99.9% |
| FP32，关闭 TF32 | 34.824 | 34.170 | 32.340 | 29,405 | 92.9% |

124,439,808 个参数，batch 1，序列长 1,024，种子 2026。固定输入和权重初值，每步清梯度、前向、交叉熵、反向并执行 SGD，学习率 0.0003。两边权重和矩乘累加均为 FP32，关闭 TF32 和低精度中间归约，FP16 不做损失缩放。PyTorch 2.15.0+cu132 使用 SDPA、AMP 权重缓存和 fused SGD。编译组以 `reduce-overhead` 编译模型和损失，优化器在编译区外。LiteTorch 用原生矩乘，FP32 开启热点调优。

各组用独立进程串行运行，首步单列，预热 8 步，逐步同步计时 31 次。混合精度的图重放和编译组交换运行顺序复测两轮，表中取三轮 p50 的中位数，其余配置测一轮。吞吐按 1,024 除以每步时间估算。BF16 重放三轮为 12.934、13.035、13.021 ms，编译组为 12.880、12.924、12.908 ms。结论限于这个固定形状和优化器。[结果摘要](../benchmarks/results/rtx-4090-training/phase6.json)中 `steps` 为首轮，`repeat_p50_ms` 保留三轮。

## 收益和代价

| BF16 首轮 | p50 / p90，ms | 主机提交 p50，ms | 每步从 CUDA 池新分配次数 | 活跃分配峰值，MiB |
|---|---:|---:|---:|---:|
| 普通执行 | 15.975 / 16.136 | 9.184 | 179 | 1,189.6 |
| 加 CUDA Graph | 13.602 / 13.632 | 0.174 | 0 | 1,321.9 |
| 再融合梯度转换与 SGD | 12.934 / 12.970 | 0.168 | 0 | 1,321.9 |

- 重放省去逐算子调度和中间分配，整步省 2.373 ms。主机提交和 GPU 执行有重叠，不能把提交时间的降幅直接加到整步上。再融合 96 处更新，图从 781 个节点减至 685 个，整步又省 0.668 ms。
- 图工作区经两次改进，容量从 1,157.7 MiB 降到 978.4 MiB，最后降到 847.2 MiB。最终用 23 块底层显存满足 729 次请求。即使复用，稳态活跃峰值仍比普通执行高 132.3 MiB。分配次数只计向 CUDA 内存池申请新块，缓存命中另计。各框架的图内存统计范围不同。
- BF16 首步共 92.59 ms，其中捕获和实例化占 78.76 ms。普通执行首步为 81.54 ms，编译组为 2,539.83 ms。未清空编译缓存，首步还包含运行时初始化和一次实际更新。
- 严格 FP32 由 37.395 ms 经 GEMM 调优降到 35.402 ms，再加图重放为 34.824 ms。仅启用图重放为 36.762 ms。该路径没有低精度梯度转换可融合，减少主机提交对整步的帮助有限。

## 持续训练与正确性

Tiny Shakespeare 按原始字节切分，前 90% 训练，后 10% 验证。保留 50,257 维词表，BF16 AdamW 学习率 0.0001，启用梯度裁剪。两次训练使用相同初值与采样顺序，各更新 1,000 步。总耗时包含初始验证、每 250 步的 16 个固定验证窗口及首次构图。

| LiteTorch | 总耗时，秒 | 含验证 tokens/s | 训练步 p50 / p90，ms | 活跃分配峰值，MiB |
|---|---:|---:|---:|---:|
| 普通执行 | 19.385 | 52,823 | 18.839 / 18.974 | 2,138.9 |
| 重放前反向 | 17.538 | 58,386 | 17.010 / 17.053 | 2,451.1 |

重放后吞吐提高 10.5%，活跃峰值增加 312.2 MiB。两次运行的 1,000 个训练损失和 5 个验证损失逐项相同，验证损失依次为 11.006917、2.524871、2.513096、2.523694、2.484716。这里检验短程训练一致性，未对照 PyTorch AdamW 或 GPT-2 预训练质量。

另与 PyTorch eager 配对，在首步和 5 步预热、21 步计时后的下一步，检查隐藏状态、logits、损失、全量梯度和更新后参数。隐藏状态和 logits 由额外的无梯度前向读出。末次梯度相对 L2 误差为 BF16 1.061%、FP16 0.789%、FP32 3.82×10⁻⁶。

CPU 124 项通过，128 项需要 CUDA。4090 运行时 252 项、额外差分 376 项通过。远端核对了提交 `3ce59fa` 的 104 个源文件。整卡每 300 ms 采样，观测峰值 4,416 MiB。原始样本和日志保存在 `/home/jovyan/work/temp_torch/phase6-gpu/phase6-3ce59fa.zip`。

## 怎么使用

```python
step = lt.cuda.GPTStep(model, precision="bfloat16", lr=3e-4)
for tokens, targets in batches:
    loss = step(tokens, targets)
print(step.stats())
```

[GPTStep](../litetorch/cuda_graph.py) 只支持 LiteTorch GPT。每次调用先清梯度，返回一份独立的标量损失。指定学习率会执行一次无动量 SGD，省略学习率则只做前反向，供外部优化器使用。梯度缓冲区在下次重放时复用，跨步保存梯度需先克隆。模型和训练步由同一调用方独占。

首次调用记录并启动一次，不额外更新模型。只缓存一个形状，其他形状走 eager，回到原形状还能重放。训练时开启 dropout、切换矩乘后端、替换或冻结参数，也会回退到 eager。改变网络结构、重新调优或想换常用形状时调用 `step.clear()`，再用新批次捕获。FP32 建议先对普通训练步调用 [GEMM 调优](PHASE5D.md)，再启用图。

## 实现与限制

- [图运行时](../clownpiece/tensor/cuda/graph.cu) 在独立流记录，在原有执行流启动。图持有用到的显存。最后一个张量视图释放后，后续节点可以复用对应区间。分配器按需扩大底层块，每次在活动区间之间找够用的最小空隙。它保留固定地址，代价是常驻显存。
- [输入准备](../clownpiece/tensor/cuda/pointwise.cu) 每次从当前批次读取 token、目标和位置，校验并压入固定的 int32 缓冲区。支持 int32/int64 及非连续视图。启动前同步读取一次错误标志，越界直接中止，不会部分更新权重。计时包含这次同步、输入整理和损失快照。
- [反向引擎](../clownpiece/tensor/autograd_bindings.cc) 只在低精度 Cast 直达独占 FP32 叶子且没有待累加贡献时，合并梯度转换、写回与 SGD。共享词表先合并两路梯度，再更新一次。每次启动递增相关存储版本号。
- [Embedding 反向](../clownpiece/tensor/cuda/indexing.cu) 对 FP32 非标量梯度、宽度至少 64、2 至 2,048 个索引的情况，由首个匹配位置按输入顺序累加，消除重复 token 的原子写入顺序差异。其他情况保留原路径。没有对所有形状承诺确定性。
- [Trainer](../litetorch/training.py) 的 `--cuda-graph` 只捕获单微批、无 dropout 的 FP32/BF16 前反向。梯度裁剪、非有限值检查、AdamW 的步数和矩更新仍在图外。FP16 动态缩放、多微批累积及不满足条件的配置使用普通训练流程。

## 复现

按 [CUDA 构建说明](../README.md#cuda-backend) 编译。各组使用独立进程，不并发占卡。`shakespeare.txt` 为与[早期训练](CUDA_TRAINING.md)相同的原始文本，摘要内有 SHA-256。

```sh
python -m pytest -q tests/runtime
run_step_benchmark() {
  name=$1
  shift
  python -m benchmarks.ablation --precision "$p" --output "build/p6/$name-$p.json" "$@"
}
for p in bfloat16 float16 float32; do
  run_step_benchmark native --backend native
  if [ "$p" = float32 ]; then
    run_step_benchmark tuned --backend native --tune
    run_step_benchmark graphtuned --backend native --cuda-graph --tune
  else
    run_step_benchmark unfused --backend native --cuda-graph --no-fuse-sgd
  fi
  run_step_benchmark graph --backend native --cuda-graph
  run_step_benchmark eager --backend torch
  run_step_benchmark compile --backend torch --mode reduce-overhead
done
python -m benchmarks.ablation_report build/p6
python -m benchmarks.gpt --device cuda --profile gpt2 --batch-size 1 --sequence-length 1024 \
  --lr 0.0003 --warmup 5 --repeats 21 --torch-attention sdpa --torch-sgd fused \
  --precision bfloat16 --cuda-graph --output build/pair.json
python -m benchmarks.sustained --data shakespeare.txt --steps 1000 --eval-every 250 \
  --eval-batches 16 --cuda-graph --output build/graph-history.json
```

混合精度复测只运行 `compile` 和 `graph` 两组，第二轮先运行 `compile`，第三轮先运行 `graph`，各轮单独保存。配对测试另以 FP16 和带 `--tune` 的 FP32 各跑一遍。持续训练对照去掉 `--cuda-graph`，输出到不同文件。
