---
title: Tensor Cores
status: seed
updated: 2026-12-05
order: 4
tags: [hardware, gpu]
---
> **Why it matters.** Tensor Cores are the units inside each GPU SM that multiply small matrix tiles in one instruction; nearly all the advertised FLOPs of a modern GPU come from them. They only run fast on low-precision inputs (fp16, bf16, tf32, int8, fp8 on newer GPUs) and well-shaped matrices — which is why training uses [[Mixed-Precision Training|mixed precision]] and why model dimensions are multiples of 64.

**Builds on:** [[How a GPU Works]] · [[Matrix Multiplication]] · [[Mixed-Precision Training]] · [[Arithmetic Intensity and the Roofline Model]]<br>**Leads to:** [[FLOPs and Memory of a Transformer]] · [[FlashAttention]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- What one instruction does: a warp computes a tile update $$D = AB + C$$ (e.g. $$16 \times 16 \times 16$$ for fp16), with $$A, B$$ in low precision and the accumulator $$C, D$$ usually in fp32.
- How much faster: on an A100 each SM has 4 Tensor Cores doing 1024 dense fp16 FMAs per clock vs 64 FP32 FMAs on the ordinary cores, i.e. 16× — about 312 vs 19.5 TFLOP/s for the whole chip (approximate).
- Why low-precision inputs with fp32 accumulation is accurate enough: products of [[bf16]] numbers summed in fp32; link to [[Floating-Point Numbers]] and [[Quantization]] (int8 / fp8 Tensor Core paths).
- Shape rules: matrix dimensions that are multiples of 8 or 16 (better 64) avoid padding waste; e.g. GPT-2's 50,257-token vocabulary is often padded to 50,304 = 64 × 786.
- How code reaches them: cuBLAS / cuDNN matmuls, PyTorch autocast, warp-level `mma` / WMMA instructions, and Triton tiles that stage data through shared memory.
- Figure idea: a warp's 16 × 16 output tile built from a row strip of A and a column strip of B, with the fp32 accumulator kept in registers.

## Learn more
- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/): the "Warp Matrix Functions" (WMMA) section — tile shapes and supported precisions.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the GPU chapter (Tensor Cores per SM and where peak FLOPs come from).
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): why non-matmul ops cannot use Tensor Cores and what that means for real speed.
