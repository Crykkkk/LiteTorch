# Agent Notes

- Follow `docs/**/tutorial*.md` first. If the docs are unclear, match PyTorch behavior.
- Keep error messages concise; avoid overly defensive programming.
- In WSL, compile and run inside the `ct` conda environment, for example with `conda run -n ct ...`.
- Current Week 1 tensor work lives mainly in `clownpiece/tensor/tensor.cc` and `tensor.h`.
- Existing implementation style is simple metadata views plus explicit loops over logical flat indices; prefer reusing `offset_at`, `get_offset`, `data_at`, `broadcast_to`, and `compute_contiguous_stride` instead of adding new storage abstractions.
- Week 1 Part V/VI/VIII require `matmul`, single-dimension reductions/softmax, and helper constructors; tests are `tests/week1/grade_part5.py`, `grade_part6.py`, and `grade_part8.py`.
