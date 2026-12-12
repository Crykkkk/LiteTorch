# LiteTorch

LiteTorch extends the ClownpieceTorch course framework with a C++17 tensor runtime, native autograd, CPU and CUDA kernels, and a causal Transformer trainer. The [CPU training report](docs/TRAINING.md) covers the Apple M5 and the autograd engine. The original course snapshot is tagged `course-final`. See the [roadmap](docs/ROADMAP.md) and [CPU results](docs/CPU_BENCHMARK.md).

## Single-GPU training on RTX 4090

With both frameworks replaying the entire BF16 AdamW update as a CUDA Graph, LiteTorch sustained **68,182 tokens/s** and PyTorch Inductor **63,619 tokens/s** (+7.2%). Medians across three seeds on GPT-2 Small, 3,000 updates per run, batch 1 × 1,024. This comparison uses raw Tiny Shakespeare bytes for continuity with [Phase 7](docs/PHASE7.md).

The following shorter runs use **GPT-2 BPE tokens** from the same text. Each row compares matched weights and input windows over 200 updates with one seed. Throughput includes sampling, upload, forward, backward, clipping, AdamW and synchronized metrics after 20 warmup steps.

| Parameters | Batch × context | LiteTorch tokens/s | Inductor + graph tokens/s | Difference |
|---|---:|---:|---:|---:|
| 124M | 1 × 1,024 | 68,362 | 63,590 | +7.5% |
| 124M | 2 × 1,024 | 93,173 | 88,119 | +5.7% |
| 124M | 4 × 1,024 | 112,025 | 109,104 | +2.7% |
| 355M | 1 × 1,024 | 28,338 | 25,936 | +9.3% |

The runtime stores each private BF16 projection and its gradient in the same buffer. After the last input-gradient read, the weight-gradient GEMM reuses that buffer. AdamW then writes the next rounded weight alongside its FP32 master update. The tied token embedding keeps its two gradient contributions in FP32.

[Training protocol and ablations](docs/PHASE8.md) · [Measurements](benchmarks/results/rtx-4090-training/phase8.json) · [Graph runtime](clownpiece/tensor/cuda/graph.cu) · [Attention](clownpiece/tensor/cuda/flash.cu)

## Build and test

Use Python 3.10+, CMake 3.20+ and a C++17 compiler with `_Float16` support. Run from the repository root. The extension builds in place.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cmake -S . -B build -DPython_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
python -m pytest -q tests/runtime
python -m benchmarks.cpu --profile smoke --output build/smoke.json
```

```python
import litetorch as lt

x = lt.randn([2, 64, 128], requires_grad=True)
layer = lt.nn.Linear(128, 512)
loss = layer(x).tanh().pow(2).sum()
loss.backward()
print(lt.build_info(), x.grad.shape)
```

The default build uses a sequential CPU backend. Configure with `-DCT_PARALLEL_BACKEND=pool` and set `CT_NUM_THREADS=4` before running Python to test the worker pool. Use `-DLT_PORTABLE=ON` to disable architecture-specific intrinsics or `LT_DISABLE_SME=1` at process startup to keep NEON and skip SME. Rebuild after changing CMake options. The original import path and [course graders](tests/run_course.py) remain available.

## Autograd and GPT training

The default C++ engine schedules a backward call from all its roots, accumulates shared gradients and checks the versions of saved storage. Python functions can participate in the same graph. Use `loss.backward(retain_graph=False)` for a training step that releases saved tensors immediately. The default keeps the graph for repeated backward calls. Set `LT_AUTOGRAD_ENGINE=python` before importing LiteTorch to run the Python implementation.

```sh
python -m litetorch.training --preset tiny --steps 20 --grad-accum 2 --dropout 0.1 --checkpoint build/tiny.zip
python -m litetorch.training --resume build/tiny.zip --steps 40 --history build/history.json
python -m benchmarks.trajectory --steps 40 --output build/adamw.json
python -m benchmarks.gpt --profile tiny --batch-size 2 --sequence-length 64 --trace build/backward.json --output build/tiny.json
python -m benchmarks.gpt --profile gpt2 --batch-size 1 --sequence-length 128 --output build/gpt2.json
```

`litetorch.training` uses a periodic token stream by default. Set `--data-dir` to a directory containing `train.bin` and `val.bin` for memory-mapped training. The trajectory check uses separate source files at the `course-final` tag as byte streams. The throughput benchmark checks a matched SGD step against PyTorch eager and accepts `--replay` for a guarded, deterministic forward. See [training, graph replay and measurements](docs/TRAINING.md) for input formats, reproducibility and limitations.

## CUDA backend

For BF16 or FP32 GPT training, `--graph-optimizer` captures forward, backward, global norm clipping and AdamW in one graph. Each launch refreshes the bias corrections. Non-finite loss or gradients suppress the update. The trainer falls back to ordinary execution for dropout, multiple microbatches or dynamic FP16 loss scaling. Use `--cuda-graph` to replay only forward and backward.

After building, use the [Phase 8 instructions](docs/PHASE8.md#复现) to prepare the byte and BPE data, then run both whole-step graphs on a single idle GPU.

```sh
bash benchmarks/phase8.sh build/shakespeare.txt build/shakespeare.gpt2 build/phase8
```

On one RTX 4090, the [Phase 6 measurements](docs/PHASE6.md) show **78.6k tokens/s** for a full BF16 GPT-2 Small SGD step at batch size 1 and sequence length 1,024, or 99.1% of PyTorch Inductor throughput. A separate 1,000-step BF16 AdamW run on raw Shakespeare bytes sustained **58.4k tokens/s** including validation.

LiteTorch captures a full GPT SGD step as a CUDA Graph. Use `step = lt.cuda.GPTStep(model, precision="bfloat16", lr=3e-4)` and call `loss = step(tokens, targets)` for each training batch. Omit `lr` to run forward and backward without updating the weights.

[Phase 5D](docs/PHASE5D.md) adds strict FP32 tiled attention and GEMM, optional TF32 and shape-based tuning. Call `lt.cuda.autotune_gemm(step)` during warmup. It performs two real training steps and caches the selected tiles and split-K counts on the current host thread. Pass `--tune` to the CUDA GPT benchmark to include these steps in its warmup budget.

See [Phase 5](docs/PHASE5.md) for the attention, GEMM and loss kernels and the [earlier ablation](docs/GEMM_ABLATION.md) for operator timings. The [GPT-2 and cuBLAS measurements](docs/CUDA_TRAINING.md) and the [original operator baseline](docs/CUDA_BENCHMARK.md) document earlier versions.

The backend targets SM80+ and defaults to SM89. Use a CUDA toolkit with NVCC 11.8+, cuBLAS development files, a compatible host C++ compiler, and the same Python environment for CMake and the benchmarks. The CPU and CUDA build directories both produce the in-place Python extension.

```sh
cmake -S . -B build/cuda -DLT_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/cuda --parallel 2
python -m benchmarks.cuda --check-only --profile smoke --dtype all --output build/cuda/checks.json
python -m benchmarks.cuda --profile projection --dtype all --output build/cuda/projection.json
python -m benchmarks.gpt --device cuda --profile gpt2 --precision bfloat16 --batch-size 1 \
  --sequence-length 1024 --warmup 5 --repeats 21 --lr 0.0003 --torch-attention sdpa \
  --torch-sgd fused --output build/cuda/gpt2-sdpa.json
```

```python
import litetorch as lt

lt.cuda.manual_seed(42)
x = lt.randn([2, 64, 768], device="cuda:0", requires_grad=True)
layer = lt.nn.Linear(768, 3072).cuda()
target = lt.zeros([2, 64, 3072], device=x.device)
with lt.autocast(dtype=lt.bfloat16):
    prediction = layer(x).tanh()
loss = lt.nn.MSELoss()(prediction.to(lt.float32), target)
loss.backward()
lt.cuda.synchronize()
```

- Each device owns one ordered stream. Use `x.to("cuda:0", non_blocking=True)` for staged uploads. The ring holds up to three 8 MiB pinned buffers. CPU reads and cross-device copies wait for completion. Pickles store portable CPU values.
- `lt.cuda.memory_stats()` reports live and peak block capacity, idle blocks retained by LiteTorch, and allocation/reuse counts. The software cache has a 256 MiB limit per device. The CUDA pool retains pages across synchronizations up to a release threshold of min(5 GiB, device memory / 4). The counters `reserved_bytes` and `peak_reserved_bytes` include active blocks and idle pages in this pool. CUDA contexts and cuBLAS workspace are separate. `empty_cache()` drains the device stream and trims idle storage.
- `lt.autocast` selects the CUDA matmul and Linear dtype. The benchmark keeps FP32 parameters and updates, with FP32 accumulation for GEMM and reduced MSE. It uses the same input, initial state, loss and SGD learning rate in both frameworks. The FP16 case uses unscaled gradients.
- `--check-only` runs numerical and memory checks. Timed runs also compare gradients and parameters after warmup and sampling. The `projection` profile uses 1,024 positions and 768 → 3,072 → 768 projections in a residual MLP. Tokens/s measures this MLP step.
- `benchmarks` records CUDA event intervals on each framework's stream and synchronized wall times for the same calls. The event interval includes any gaps in submission. `--inner` sets calls per sample. `preallocated_gemm` alternates native and cuBLAS launches in C++ with one output buffer and at least ten launches per sample. GEMM throughput uses 2MNK per matrix. Bandwidth uses logical tensor bytes. FP32 comparisons disable TF32.
- Regular operators default to handwritten kernels. Scope forward and backward in `with lt.cuda.matmul_backend("cublas"):` to switch GEMMs on the current thread. See [the ablation](docs/GEMM_ABLATION.md) for hybrid and split-bias controls. `lt.cuda.cublas_matmul` exposes the forward-only reference explicitly.

## Original course materials

# ClownpieceTorch-2026

**Teaching Assistant:** cyl06

## Preface

This repository hosts the 2026 Summer Semester project for the Program Design and Data Structures course in SJTU's John Class.

The project aims to build a minimal PyTorch-style machine learning framework with C++ and Python.

As this project is newly developed, it may contain some imperfections or bugs. We encourage you to contact the TAs if you encounter any issues.

## Introduction

> I. What will you learn?

In this project, you will gain a deep understanding of the core mechanics behind modern deep learning frameworks like PyTorch. You will learn:
*   The fundamentals of `tensor` operations and how to implement a tensor library from scratch in C++.
*   The methodology to bind flexibilible Python frontend and performant C++ backend.
*   The concepts and princples behind the automatic differentiation engine.
*   The effective way to manage and construct neural network with module abstraction.
*   The basics of training a neural network, and its utilities like optimizer, scheduler, and dataloader.

Additionally, you will develop proficiency in Python programming.

> II. What will you build?

You will construct a functional mini deep learning framework similar to PyTorch:
*   **Week 1:** A multi-threaded CPU-based tensor library in C++ with Python bindings
*   **Week 2:** An autograd engine for differentiable operations implemented in Python
*   **Week 3:** A module system in Python to create and manage neural network components, and implementation of common modules(Linear, Conv2D, ReLU, etc.)
*   **Week 4:** A complete training pipeline with optimizers (SGD/Adam), schedulers, and dataloaders for building an image classification model

> III. What are the prerequisites?

Required:
*   Strong C++ programming skills (critical for Weeks 1 and 2)
*   Solid understanding of fundamental data structures
*   Basic calculus knowledge in the real domain, particularly derivatives and the chain rule

Helpful but not required:
*   Prior experience with machine learning or Python is beneficial; you'll build many ML concepts from the ground up, and Python is relatively easy to learn

> IV. How is the workload?

The project requires approximately 800 lines of code per week, which aligns with previous summer semester projects.

The first two weeks are in general more demanding, and minor delays are allowed.

Students with prior ML knowledge may find certain aspects less challenging, but will still gain valuable insights by implementing these fundamental components.

> V. What is the grading policy?

Your grade will primarily be determined by correctness of your code on the provided test sets (all available offline).

The first two weeks are in general more demanding, so minor delays are allowed.

The rest of grade depends on good coding style and final presentation.

> VI. Why "Clownpiece"?

<center>
<div style="width: 400px">
  <!-- <img src="docs/media/clownpiece.png" alt="Clownpiece"> -->
  <img src="https://en.touhouwiki.net/images/1/15/Hell_Whos_Who.png" alt="Clownpiece">
  
   <font color="gray"><p>Clownpiece appears at the bottom of the illustration.</p></font>
  <p><em>Credit: 東方Project人妖名鑑 宵暗篇 </br>Illustrator: 匡吉</em></p>

</div>
</center>

'Cause she holds a **torch**; that's it.

---

## Reference

Here are some references you may find helpful.

1. [Beginner Python Tutorial](https://docs.python.org/3/tutorial/index.html)
2. [Pytorch Tutorial](https://docs.pytorch.org/tutorials)
3. [Pytorch Documents](https://docs.pytorch.org/docs/stable/index.html)

More references will be provided in weekly tutorial documents.

---

## Future Work

We appreciate contributions from students with CUDA experience to include an optional CUDA tensor library challenge in next year's iteration of the project.

---

## Acknowledgements

This project is developed by Teaching Assistants [fAKe](https://github.com/fAKe2004) and [MasterFHC](https://github.com/MasterFHC) (SJTU John Class 2023).

---

## License

Permission is granted to redistribute and adapt this work for pedagogical purposes without requiring prior consent from the authors.