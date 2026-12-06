---
name: MM GPU Optimization
tools: [CUDA]
image: /assets/MM/MM_cover.png
description: Optimizing Matmul on GPU using CUDA
---

# Back To Basics: Optimizing Matmul on GPU using CUDA

<br />

With recent developments in agentic capabilities, I have been finding myself getting more and more complacent while writing and analyzing code. I am certainly more productive at work, thanks to agents essentially providing a higher level of abstraction for me to reason about systems, but I can't help but feel that I am missing out on the nitty-gritty, time-consuming, and occasionally frustrating parts of debugging and development. With that in mind, I thought it'd be fun to spend some time writing and optimizing some of the more basic kernels, such as matmul, transpose, and convolution. This post will cover my explorations with matmul first, and I'll be using [LeetGPU](https://leetgpu.com/)'s NVIDIA T4 GPUs for benchmarking and analysis.

## CPU Baseline

