---
name: MM GPU Optimization
tools: [CUDA]
image: /assets/MM/MM_cover.png
description: Writing the fastest matmul on LeetGPU
---

<style>
.code-toggle {
  display: list-item;
  width: fit-content;
  list-style-position: inside;
  padding: 0.25rem 0.65rem;
  border: 1px solid currentColor;
  border-radius: 0.35rem;
  color: #0056b3;
  font-style: italic;
  font-weight: 400;
  cursor: pointer;
}

[data-theme="dark"] .code-toggle {
  color: #8ab4ff;
}

.code-toggle:hover,
.code-toggle:focus-visible {
  text-decoration: underline;
}

details[open] > .code-toggle {
  margin-bottom: 2.0rem;
}
.benchmark-highlight {
  color: #0056b3;
}

[data-theme="dark"] .benchmark-highlight {
  color: #8ab4ff;
}
</style>

# Back To Basics: Optimizing Matmul on GPU using CUDA

<!-- <p style="font-size: 1.35rem;">Achieving the fastest submission on LeetGPU</p> -->

<br />

With recent developments in agentic capabilities, I have been finding myself getting more and more complacent while writing and analyzing code. I have certainly been more productive at work, thanks to agents essentially providing a higher level of abstraction to reason about systems, but I can't help but feel that I'm missing out on the nitty-gritty, time-consuming, and occasionally frustrating parts of debugging and development. With that in mind, I thought it'd be fun to spend some time writing and optimizing some of the more basic kernels, such as matmul, transpose, convolution, and so on. 

This post will cover my explorations with matmul first, and I'll be using [LeetGPU](https://leetgpu.com/)'s NVIDIA T4 GPUs for benchmarking and analysis.

## Baseline Code

To start off, let's use LeetGPU's matmul problem: we want to get *C = A x B*, where *A* has size *M x N* and *B* has size *N x K*. 

A basic implementation would be the following:

<!-- <details markdown="1">
<summary>Show code</summary>

```cpp
for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) {
        // calculate dot product
        int acc = 0;
        for (int n = 0; n < N; n++) {
            acc = acc + A[m * N + n] * B[n * K + k];
        }
        C[m * K + k] = acc;
    }
}
```

</details> -->

```cpp
for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) {
        // calculate dot product
        int acc = 0;
        for (int n = 0; n < N; n++) {
            acc = acc + A[m * N + n] * B[n * K + k];
        }
        C[m * K + k] = acc;
    }
}
```

Let's move this logic onto GPU device, and iterate on a few optimizations.

## Iteration 1: Naive GPU with Memory Coalescing

Similar to the basic implementation, we iterate through the output matrix size *M x K*. In the GPU implementation below, we assign one thread to calculate each output element. One caveat is that we want to map `threadIdx.x` to the output columns, so that neighboring threads in the same warp will attempt to read adjacent elements of `B` and write to adjacent elements of `C`. This allows the GPU to coalesce these memory reads and writes.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // get current thread 
    const uint k = blockIdx.x * blockDim.x + threadIdx.x; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * blockDim.y + threadIdx.y; // rows

    // boundary condition
    if (m < M && k < K) {
        // calculate dot product Cij = sum(A[i,:] * B[:,j])
        float acc = 0;
        for (int n = 0; n < N; n++) {
            acc = acc + A[m * N + n] * B[n * K + k];
        }
        C[m * K + k] = acc;
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **995.06 ms**, at the 8.5th percentile of LeetGPU.

## Iteration 2: Leverage Shared Memory

Next, let's explore some of the suggestions from [PMPP](https://books.google.com.my/books/about/Programming_Massively_Parallel_Processor.html?id=96-vswEACAAJ&source=kp_book_description&redir_esc=y) -- as a starting point, we can already tell that our _Iteration 1_ implementation is extremely memory bandwidth-bound, since it does very little arithmetic for each byte it loads. To briefly estimate, each step of the dot product reads two FP32 values (8 bytes total) then performs a multiply and an add (2 FLOPs). This gives 0.25 FLOPs per byte. 

In contrast, the [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) specs show support of up to 8.1 TFLOPs of FP32 compute and 320 GB/s of memory bandwidth, which gives 25 FLOPs per byte of DRAM traffic. Therefore, in order to keep our compute units busy at peak throughput, we'd need to improve _Implementation 1_'s load pattern 100× assuming every load goes to DRAM.

To address this, we can utilize shared memory to reuse inputs within each thread block. With the implementation below, each block loads one `16 × 16` tile from `A` and another from `B` into shared memory. Each loaded value then contributes to 16 output elements (instead of just 1 output element). That gives 8192 FLOPs for 2048 bytes of input loads from global memory, which translates to 4 FLOPs per byte (a significant improvement!)

Check the code comments below for details:
<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // shared memory tiles
    __shared__ float Atile[TILE_SIZE * TILE_SIZE];
    __shared__ float Btile[TILE_SIZE * TILE_SIZE];

    // local threading parameters
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    // global threading parameters
    const uint k = blockIdx.x * blockDim.x + tx; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * blockDim.y + ty; // rows

    // accumulator for partial sums
    float acc = 0.0f;

    // reduce over inner dimension by TILE_SIZE
    for (int n = 0; n < N; n += TILE_SIZE) {
        // step 1: load shared tiles
        // Atile[ty, tx] = A[m, n+tx], and address boundary conditions
        if (m < M && n + tx < N) {
            Atile[ty * TILE_SIZE + tx] = A[m * N + (n + tx)];
        } else {
            Atile[ty * TILE_SIZE + tx] = 0.0f;
        }
        // Btile[ty, tx] = B[n+ty, k], and address boundary conditions
        if (n + ty < N && k < K) {
            Btile[ty * TILE_SIZE + tx] = B[(n + ty) * K + k];
        } else {
            Btile[ty * TILE_SIZE + tx] = 0.0f;
        }

        // remember to sync threads
        __syncthreads();

        // compute partial dot product
        // This thread ONLY accumulates for global m,k. It iterates across shared tile tx & ty
        for (int n0 = 0; n0 < TILE_SIZE; n0++) {
            // Atile[ty][n0] * Btile[n0][tx]
            acc += Atile[ty * TILE_SIZE + n0] * Btile[n0 * TILE_SIZE + tx];
        }
        
        // remember to sync threads
        __syncthreads();
    }
    // C[m, k] = acc. Address boundary conditions
    if (m < M && k < K) {
        C[m * K + k] = acc;
    }
}
```

</details>

This runs for **692.92 ms**, at the 67th percentile.

## Iteration 3: Loop Unrolling

Note that in the _Iteration 2_ implementation, all tile sizes and loop lengths are known at compile time. As such, we can use the `#pragma unroll` compiler directive to expand these loops into a straight-line sequence, thus eliminating loop counter updates and branches that could otherwise add additional overhead. This also allows the compiler to potentially better schedule the shared memory loads.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int TILE_SIZE = 16;

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // shared memory tiles
    __shared__ float Atile[TILE_SIZE * TILE_SIZE];
    __shared__ float Btile[TILE_SIZE * TILE_SIZE];

    // local threading parameters
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    // global threading parameters
    const uint k = blockIdx.x * blockDim.x + tx; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * blockDim.y + ty; // rows

    // accumulator for partial sums
    float acc = 0.0f;

    // reduce over inner dimension by TILE_SIZE
    for (int n = 0; n < N; n += TILE_SIZE) {
        // step 1: load shared tiles
        // Atile[ty, tx] = A[m, n+tx], and address boundary conditions
        if (m < M && n + tx < N) {
            Atile[ty * TILE_SIZE + tx] = A[m * N + (n + tx)];
        } else {
            Atile[ty * TILE_SIZE + tx] = 0.0f;
        }
        // Btile[ty, tx] = B[n+ty, k], and address boundary conditions
        if (n + ty < N && k < K) {
            Btile[ty * TILE_SIZE + tx] = B[(n + ty) * K + k];
        } else {
            Btile[ty * TILE_SIZE + tx] = 0.0f;
        }

        // remember to sync threads
        __syncthreads();

        // compute partial dot product
        // this thread ONLY accumulates for global m,k. It iterates across shared tile tx & ty
        // can unroll because accum order does not matter, can increase parallelism
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE; n0++) {
            // Atile[ty][n0] * Btile[n0][tx]
            acc += Atile[ty * TILE_SIZE + n0] * Btile[n0 * TILE_SIZE + tx];
        }
        
        // remember to sync threads
        __syncthreads();
    }
    // C[m, k] = acc. Address boundary conditions
    if (m < M && k < K) {
        C[m * K + k] = acc;
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **682.23 ms**, at the 69th percentile.

## Iteration 4: Thread Coarsening (1D)

So far, each thread only computes one output element. Taking another page from [PMPP](https://books.google.com.my/books/about/Programming_Massively_Parallel_Processor.html?id=96-vswEACAAJ&source=kp_book_description&redir_esc=y), we can add a `ROWS_PER_THREAD` tunable config, and have each thread compute `ROWS_PER_THREAD` outputs in the same column of C. Note that each thread still reads only one value, while reusing it across four accumulators.

Let's do some quick math: the output tile grows from `16 × 16` to `64 × 16`. For each step, the block loads a `64 × 16` tile from `A` and the same `16 × 16` tile from B. That’s four times the arithmetic, but with only 2.5 times the input bytes. Using the same approximation as _Iteration 2_, we get `32,768 FLOPs / 5,120 bytes = 6.4 FLOPs per byte`

Check the code comments below for details:
<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int TILE_SIZE = 16;
constexpr int ROWS_PER_THREAD = 4;

constexpr int TILE_SIZE_M = TILE_SIZE * ROWS_PER_THREAD; // we increase downwards tangent to the direction of reduction
constexpr int TILE_SIZE_N = TILE_SIZE;
constexpr int TILE_SIZE_K = TILE_SIZE;

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // shared memory tiles
    __shared__ float Atile[TILE_SIZE_M * TILE_SIZE_N];
    __shared__ float Btile[TILE_SIZE_N * TILE_SIZE_K];

    // local threading parameters
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    // global threading parameters
    // this needs to be updated because global index is now larger
    const uint k = blockIdx.x * TILE_SIZE_K + tx; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * TILE_SIZE_M + ty; // rows

    // accumulator for partial sums
    float acc[ROWS_PER_THREAD] = {0.0f}; // init all 0s

    // reduce over inner dimension by TILE_SIZE
    for (int n = 0; n < N; n += TILE_SIZE) {
        // step 1: load shared tiles
        // load larger Atile. This thread handles four loads
        // Atile[ty + i, tx] = A[m + i, n+tx], and address boundary conditions
        // always pragma unroll if no dependency in assignment
        #pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; i++) {
            // just update local and global m's
            const int local_m = ty + (i * TILE_SIZE);
            const int global_m = m + (i * TILE_SIZE);
            if (global_m < M && n + tx < N) {
                Atile[local_m * TILE_SIZE + tx] = A[global_m * N + (n + tx)];
            } else {
                Atile[local_m * TILE_SIZE + tx] = 0.0f;
            }
        }
        // Btile[ty, tx] = B[n+ty, k], and address boundary conditions
        if (n + ty < N && k < K) {
            Btile[ty * TILE_SIZE + tx] = B[(n + ty) * K + k];
        } else {
            Btile[ty * TILE_SIZE + tx] = 0.0f;
        }

        // remember to sync threads
        __syncthreads();

        // compute partial dot product
        // this thread ONLY accumulates for global m,k. It iterates across shared tile tx & ty
        // can unroll because accum order does not matter, can increase parallelism
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE; n0++) {
            // iterate over all ROWS_PER_THREAD for compute
            // can cache B (the whole point)
            const float b_val = Btile[n0 * TILE_SIZE + tx];

            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                // acc[i] += Atile[ty+i][n0] * Btile[n0][tx]
                acc[i] += Atile[(ty + i * TILE_SIZE) * TILE_SIZE + n0] * b_val;
            }
        }
        
        // remember to sync threads
        __syncthreads();
    }
    // write 4 outputs
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        // C[m+i, k] = acc. Address boundary conditions
        if (m + (i * TILE_SIZE) < M && k < K) {
            C[(m + (i * TILE_SIZE)) * K + k] = acc[i];
        }
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE_K - 1) / TILE_SIZE_K,
                       (M + TILE_SIZE_M - 1) / TILE_SIZE_M); // Note: this needs to be TILE_SIZE_M because we are doing more work per thread

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}

```

</details>
This runs for **379.55 ms**, at the 84.7th percentile.

## Iteration 5: Thread Coarsening (2D)

In _Iteration 4_, we expanded each thread computes outputs across multiple rows of C. We now extend across columns as well (`COLS_PER_THREAD`), so each thread computes a small 2D tile, then reuses values from both A and B.

With `ROWS_PER_THREAD=4` and `COLS_PER_THREAD=4`, each thread now computes a `4 × 4` output tile, and each block covers a `64 × 64` tile. For each step, the block now performs `131,072 FLOPs` and loads `8,192 bytes` of FP32 inputs from global memory. This gives `16 FLOPs per byte`, which is a huge jump from our previous `6.4 FLOPs per byte`!

Check the code comments below for details:
<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int TILE_SIZE = 16;
constexpr int ROWS_PER_THREAD = 4;
constexpr int COLS_PER_THREAD = 4;

constexpr int TILE_SIZE_M = TILE_SIZE * ROWS_PER_THREAD; // we increase downwards tangent to the direction of reduction
constexpr int TILE_SIZE_N = TILE_SIZE;
constexpr int TILE_SIZE_K = TILE_SIZE * COLS_PER_THREAD;

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // shared memory tiles
    __shared__ float Atile[TILE_SIZE_M * TILE_SIZE_N];
    __shared__ float Btile[TILE_SIZE_N * TILE_SIZE_K];

    // local threading parameters
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    // global threading parameters
    // this needs to be updated because global index is now larger
    const uint k = blockIdx.x * TILE_SIZE_K + tx; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * TILE_SIZE_M + ty; // rows

    // accumulator for partial sums
    float acc[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f}; // init all 0s

    // reduce over inner dimension by TILE_SIZE
    for (int n = 0; n < N; n += TILE_SIZE) {
        // step 1: load shared tiles
        // load larger Atile. This thread handles four loads
        // Atile[ty + i, tx] = A[m + i, n+tx], and address boundary conditions
        // always pragma unroll if no dependency in assignment
        #pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; i++) {
            // just update local and global m's
            const int local_m = ty + (i * TILE_SIZE);
            const int global_m = m + (i * TILE_SIZE);
            if (global_m < M && n + tx < N) {
                Atile[local_m * TILE_SIZE + tx] = A[global_m * N + (n + tx)];
            } else {
                Atile[local_m * TILE_SIZE + tx] = 0.0f;
            }
        }
        // Btile[ty, tx + i] = B[n+ty, k + i], and address boundary conditions
        #pragma unroll
        for (int i = 0; i < COLS_PER_THREAD; i++) {
            // just update local and global k's
            const int local_k = tx + (i * TILE_SIZE);
            const int global_k = k + (i * TILE_SIZE);
            if (n + ty < N && k < K) {
                Btile[ty * TILE_SIZE_K + local_k] = B[(n + ty) * K + global_k];
            } else {
                Btile[ty * TILE_SIZE_K + local_k] = 0.0f;
            }
        }

        // remember to sync threads
        __syncthreads();

        // compute partial dot product
        // this thread ONLY accumulates for global m,k. It iterates across shared tile tx & ty
        // can unroll because accum order does not matter, can increase parallelism
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE; n0++) {
            // instead of register being one value, just put both tiles into register
            float regA[ROWS_PER_THREAD];
            float regB[COLS_PER_THREAD];
            // Atile[ty+i][n0]
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                regA[i] = Atile[(ty + (i * TILE_SIZE)) * TILE_SIZE + n0];
            }
            // Btile[n0][tx+i]
            #pragma unroll
            for (int i = 0; i < COLS_PER_THREAD; i++) {
                regB[i] = Btile[(n0 * TILE_SIZE_K) + tx + (i * TILE_SIZE)];
            }

            // acc[i][j]] += Atile[ty+i][n0] * Btile[n0][tx+j]
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                for (int j = 0; j < COLS_PER_THREAD; j++) {
                    acc[i * ROWS_PER_THREAD + j] += regA[i] * regB[j];
                }
            }
        }
        
        // remember to sync threads
        __syncthreads();
    }
    // write all outputs
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        for (int j = 0; j < COLS_PER_THREAD; j++) {
            // C[m+i, k+j] = acc[i, j]. Address boundary conditions
            if (m + (i * TILE_SIZE) < M && k + (j * TILE_SIZE) < K) {
                C[(m + (i * TILE_SIZE)) * K + k + (j * TILE_SIZE)] = acc[i * ROWS_PER_THREAD + j];
            }
        }
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE_K - 1) / TILE_SIZE_K,
                       (M + TILE_SIZE_M - 1) / TILE_SIZE_M); // Note: this needs to be TILE_SIZE_M because we are doing more work per thread

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **176.66 ms**, at the 92.4th percentile.

## Iteration 6: Tune tile size

Another quick optimization is to simply tune `ROWS_PER_THREAD` and `COLS_PER_THREAD`. Increasing both parameters is always beneficial; for example, increasing both from 4 to 8 grows the block’s output tile from `64 × 64` to `128 × 128`. Each block does four times the arithmetic per step, while loading only twice as many input bytes. This raises the arithmetic intensity from 16 to 32 FLOPs per byte! 

However, one caveat is that larger tiles put more pressure on registers and shared memory. This could lead to reduced occupancy or even memory spillage, so we would need to balance this trade-off.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int TILE_SIZE = 16;
constexpr int ROWS_PER_THREAD = 8;
constexpr int COLS_PER_THREAD = 8;

constexpr int TILE_SIZE_M = TILE_SIZE * ROWS_PER_THREAD; // we increase downwards tangent to the direction of reduction
constexpr int TILE_SIZE_N = TILE_SIZE;
constexpr int TILE_SIZE_K = TILE_SIZE * COLS_PER_THREAD;

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // shared memory tiles
    __shared__ float Atile[TILE_SIZE_M * TILE_SIZE_N];
    __shared__ float Btile[TILE_SIZE_N * TILE_SIZE_K];

    // local threading parameters
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    // global threading parameters
    // this needs to be updated because global index is now larger
    const uint k = blockIdx.x * TILE_SIZE_K + tx; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * TILE_SIZE_M + ty; // rows

    // accumulator for partial sums
    float acc[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f}; // init all 0s

    // reduce over inner dimension by TILE_SIZE
    for (int n = 0; n < N; n += TILE_SIZE) {
        // step 1: load shared tiles
        // load larger Atile. This thread handles four loads
        // Atile[ty + i, tx] = A[m + i, n+tx], and address boundary conditions
        // always pragma unroll if no dependency in assignment
        #pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; i++) {
            // just update local and global m's
            const int local_m = ty + (i * TILE_SIZE);
            const int global_m = m + (i * TILE_SIZE);
            if (global_m < M && n + tx < N) {
                Atile[local_m * TILE_SIZE + tx] = A[global_m * N + (n + tx)];
            } else {
                Atile[local_m * TILE_SIZE + tx] = 0.0f;
            }
        }
        // Btile[ty, tx + i] = B[n+ty, k + i], and address boundary conditions
        #pragma unroll
        for (int i = 0; i < COLS_PER_THREAD; i++) {
            // just update local and global k's
            const int local_k = tx + (i * TILE_SIZE);
            const int global_k = k + (i * TILE_SIZE);
            if (n + ty < N && k < K) {
                Btile[ty * TILE_SIZE_K + local_k] = B[(n + ty) * K + global_k]; // NOTE: Btile is now TILE_SIZE_K col!!!!
            } else {
                Btile[ty * TILE_SIZE_K + local_k] = 0.0f;
            }
        }

        // remember to sync threads
        __syncthreads();

        // compute partial dot product
        // this thread ONLY accumulates for global m,k. It iterates across shared tile tx & ty
        // can unroll because accum order does not matter, can increase parallelism
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE; n0++) {
            // instead of register being one value, just put both tiles into register
            float regA[ROWS_PER_THREAD];
            float regB[COLS_PER_THREAD];
            // Atile[ty+i][n0]
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                regA[i] = Atile[(ty + (i * TILE_SIZE)) * TILE_SIZE + n0];
            }
            // Btile[n0][tx+i]
            #pragma unroll
            for (int i = 0; i < COLS_PER_THREAD; i++) {
                regB[i] = Btile[(n0 * TILE_SIZE_K) + tx + (i * TILE_SIZE)];
            }

            // acc[i][j]] += Atile[ty+i][n0] * Btile[n0][tx+j]
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                for (int j = 0; j < COLS_PER_THREAD; j++) {
                    acc[i * ROWS_PER_THREAD + j] += regA[i] * regB[j];
                }
            }
        }
        
        // remember to sync threads
        __syncthreads();
    }
    // write all outputs
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        for (int j = 0; j < COLS_PER_THREAD; j++) {
            // C[m+i, k+j] = acc[i, j]. Address boundary conditions
            if (m + (i * TILE_SIZE) < M && k + (j * TILE_SIZE) < K) {
                C[(m + (i * TILE_SIZE)) * K + k + (j * TILE_SIZE)] = acc[i * ROWS_PER_THREAD + j];
            }
        }
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE_K - 1) / TILE_SIZE_K,
                       (M + TILE_SIZE_M - 1) / TILE_SIZE_M); // Note: this needs to be TILE_SIZE_M because we are doing more work per thread

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **106.92 ms**, at the 98.2nd percentile.

## Iteration 7: Double Buffering

Joe Stam had a really interesting [talk](https://www.nvidia.com/en-us/on-demand/session/gtc25-s73619/) that has a few more ideas worth exploring; one of them is double-buffering, which is essentially creating two sets of shared memory tiles and alternating between them. While a thread block computes with one tile, we will in parallel prefetch the next tile from global memory. This allows the GPU to overlap the load latency with arithmetic as below:

![Double Buffering Timeline](/assets/MM/double_buffering_timeline.png)

Check the code comments below for details:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int TILE_SIZE = 16;
constexpr int ROWS_PER_THREAD = 8; // Note: tune this larger
constexpr int COLS_PER_THREAD = 8;

constexpr int TILE_SIZE_M = TILE_SIZE * ROWS_PER_THREAD; // we increase downwards tangent to the direction of reduction
constexpr int TILE_SIZE_N = TILE_SIZE;
constexpr int TILE_SIZE_K = TILE_SIZE * COLS_PER_THREAD;

// load tile from global memory into registers
__device__ void prefetch_tile(
    const float* A, const float* B,
    float* nextA, float* nextB, // registers
    int m, int n, int k,
    int tx, int ty,
    int M, int N, int K
) {
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        const int global_m = m + i * TILE_SIZE;
        const int global_n = n + tx;

        nextA[i] = (global_m < M && global_n < N)
            ? A[global_m * N + global_n]
            : 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < COLS_PER_THREAD; i++) {
        const int global_n = n + ty;
        const int global_k = k + i * TILE_SIZE;

        nextB[i] = (global_n < N && global_k < K)
            ? B[global_n * K + global_k]
            : 0.0f;
    }
}

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // shared memory tiles with double-buffered memory
    __shared__ float Atile[2][TILE_SIZE_M * TILE_SIZE_N];
    __shared__ float Btile[2][TILE_SIZE_N * TILE_SIZE_K];

    // local threading parameters
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    // global threading parameters
    // this needs to be updated because global index is now larger
    const uint k = blockIdx.x * TILE_SIZE_K + tx; // columns (preferred for memory coalescing)
    const uint m = blockIdx.y * TILE_SIZE_M + ty; // rows

    // accumulator for partial sums
    float acc[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f}; // init all 0s

    // registers for prefetching the next tile for double-buffering
    float nextA[ROWS_PER_THREAD];
    float nextB[COLS_PER_THREAD];

    const int num_tiles = 1 + (N - 1) / TILE_SIZE_N;

    // load first tile into registers
    prefetch_tile(
        A, B, nextA, nextB,
        m, 0, k, tx, ty, M, N, K
    );

    // reduce over inner dimension by TILE_SIZE
    for (int n = 0; n < N; n += TILE_SIZE) {

        // if true, n is odd
        const int buffer = (n / TILE_SIZE_N) & 1;

        // step 1: load registers -> shared memory
        #pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; i++) {
            const int local_m = ty + (i * TILE_SIZE);

            Atile[buffer][local_m * TILE_SIZE_N + tx] = nextA[i];
        }

        #pragma unroll
        for (int i = 0; i < COLS_PER_THREAD; i++) {
            const int local_k = tx + (i * TILE_SIZE);

            Btile[buffer][ty * TILE_SIZE_K + local_k] = nextB[i];
        }

        // remember to sync threads
        __syncthreads();

        // now, global -> register loads (which takes longer) and compute can be parallel

        // step 2: load tile from global -> registers
        if (n + TILE_SIZE_N < N) {
            const int next_n = n + TILE_SIZE_N;

            prefetch_tile(
                A, B, nextA, nextB,
                m, next_n, k, tx, ty, M, N, K
            );
        }

        // step 3: compute using current shared memory buffer
        // can unroll because accum order does not matter, can increase parallelism
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE; n0++) {
            // instead of register being one value, just put both tiles into register
            float regA[ROWS_PER_THREAD];
            float regB[COLS_PER_THREAD];

            // Atile[ty+i][n0]
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                regA[i] = Atile[buffer][(ty + (i * TILE_SIZE)) * TILE_SIZE_N  + n0];
            }
            // Btile[n0][tx+i]
            #pragma unroll
            for (int i = 0; i < COLS_PER_THREAD; i++) {
                regB[i] = Btile[buffer][(n0 * TILE_SIZE_K) + tx + (i * TILE_SIZE)];
            }

            // acc[i][j]] += Atile[ty+i][n0] * Btile[n0][tx+j]
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                #pragma unroll
                for (int j = 0; j < COLS_PER_THREAD; j++) {
                    acc[i * COLS_PER_THREAD + j] += regA[i] * regB[j];
                }
            }
        }
        
        // note: no need to sync threads, the next iter writes to the other buffer
    }
    // write all outputs
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; j++) {
            // C[m+i, k+j] = acc[i, j]. Address boundary conditions
            if (m + (i * TILE_SIZE) < M && k + (j * TILE_SIZE) < K) {
                C[(m + (i * TILE_SIZE)) * K + k + (j * TILE_SIZE)] = acc[i * COLS_PER_THREAD + j];
            }
        }
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE_K - 1) / TILE_SIZE_K,
                       (M + TILE_SIZE_M - 1) / TILE_SIZE_M); // Note: this needs to be TILE_SIZE_M because we are doing more work per thread

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}

```

</details>

Note that in the code above, we choose to not do the final sync barrier, since the next iteration writes to a different buffer.

This runs for **104.65 ms**, at the 98.5th percentile. The improvement is somewhat modest from before, as it is unclear how much load latency is hid from this optimization.

## Iteration 8: Load Vectorization

In our earlier iterations, each thread loaded the next tile one float32 at a time. However, another interesting suggestion from the same [talk](https://www.nvidia.com/en-us/on-demand/session/gtc25-s73619/) is that, we can float4 to load four contiguous FP32 values at once _when the address is 16-byte aligned_.

![Scalar vs Vectorized](/assets/MM/scalar_vs_vectorized.png)

* [Godbolt before](https://godbolt.org/#z:OYLghAFBqd5TKALEBjA9gEwKYFFMCWALugE4A0BIEAZgQDbYB2AhgLbYgDkAjF%2BTXRMiAZVQtGIHgBYBQogFUAztgAKAD24AGfgCsp5eiyahUAV0wtyKxqiIEh1ZpgDC6embZMQAVnLOAGQImbAA5TwAjbFIQAHYtcgAHdCViByY3Dy9fJJS0oSCQ8LYomPjrbFt7IREiFlIiTM9vPxtsO3Ta%2BqJCsMjouISlOoam7NaRnuC%2BkoH4gEprdDNSVE4uAFIAJgBmYNQPHABqDZ2XCWAyYiQ2U9wNrQBBbb2mA4tsE7PxJRUGu4ez12%2B0On1OLlQw0I6ABTxeII%2BXwhUPoBAisKBr3ex3B5giRiUAH0AG5bAB0SAx8LeoKR5kshNIZmEBA4FKpcN2ODoISOLlwAEkAoSACICgBqEAAsuQjqF5kcoFKFdsAEKK%2BUAWh4CoA9Br5oDAYTCcB6OgIhITUdiegCJgjkpgNg2GweCKAOr1RIAFQYwWAEGCRCOMqOwblsojAGlZTRzSwQxJEkgrICjhnM1nsznczmMExhkd4%2BhE0cAFSPWUFoslsvl1VxhMhqJ1cjpvOdrs5ush8suFWxVVGp4ZmshiOqqVfEVHABs0lOw9HR3H4eER1VoRn88XO2XjzHQiLk%2BjO4AHEuO2uIz7p6dZ5f9x3dfqBTQjgB3T7xgiJI7qEcxgOgAnkcSDRJ835HM6IYAH47Fo2w%2BEcjC/EciTRIIpBsMYazFmQqH1M6Ry4UQpAEGsShki%2B%2Bo%2BhBq4rKQzBELKiHIcWLDDNEq5CHQwArIm6RHMwSgrNgShHEQqYtuaqAANaSZ%2B1yOtgACOZgsQQEi0Uc%2BLoApAoipJLCoFRkkYFkhZHOgH7qioGlaRI9AgbKn5IAwnxKKmFEmFJDFKOwnykOgn42R%2Bjw0Sur5HPRXnmt%2BpC8Uw/GCdUTBfss9AOt59SfJZzSSbZRxVnpZhJmZEmScG6CbplZjZbpURHEwQiag5mkshIZJHCItXST%2BXFEDxBapaQQlCOBXF6dgRDDUlSiJEJEioQZEjECBunAeBzD4SwMHMYmPEBFs4HEEc43DVFh7JUWZgRqgABKoU7vphmYOoZKbc%2BK5rvdG6oJkr1yfJAofWS6hXnCv3HiG/0hiQdT0I9EkNUQSiqiD9iMDuU4VpuoRQzdMWHtJh0OgQknMYtx5ojj2GrhI5hGPYfl3iJjAcMI1UZQNelY5516w0c8MtZ49HkxjAs4w%2BUnoEjKNifQ6OYwZ8nY58dFSkTumK2jSiqNEqsKUc%2Bp68rBvRBL2AsA6D6y9btuW6QxvyR2XF/EQEBMOLSCS67GszrLb3ySKrIQ4aP3PNF%2Bo26gSBft6X4MPQjP0MzR1HDsWzluzlQuixShuSp2czQG/n5e4zT1EchBsNdR6FhOG5kzbrjuDure22Dn2ARxW5E43J4t37bfPWFstd5gPcQ6bBM6zHQH0HJmeLaZP6EXz5ikMxG4h4HwS9VKuDayuJq5cxmDWr2JVKBsPiqnj5abtG98ioPRznz52BX4SxbNpuO%2BD9VRnmfgPHw78o66SlOgYknx96eTljNYAwQmDl2Ko8MAXAqYvW2qqLBFkq5eA7IeNUssnovTAdOZ%2Br8o4ZnVGQnYs5AYdzAYTOhfIThbGHEw1c498ZPzlFw9ULDU5sIXsTfUJBMDoBAEBTAugzBFmkpTJBccE5TyQQmB0bA0Z/hxixCiEkgJMEwE1Wa80RLqESOac6W9TIBQIAALwku7X40QvaCJAUHXhIcw713UJHA8GYPYeIgFuARZ57a%2BJBv4iOH8/oRlQdETIpDeFTxnn3LYKEQFLlNvqT83pNSMDganAA4sfacGAJASVQAGIWTcRZJKYCEUg480mzgyeDQC%2BpckcMSRuZJpBMgMPSaPbu3SuE5PYeqGKhTSCJGKdgUpRwKkn14jUpQdSTANLus01p49RmdPGdPSZvSZkjkkUvFew1/Lk2KWtVO4h44byStTfW64LrYBQdxUgdBGAdhvlPc26N76qjvG/HcGwhxaDJEhWIkCDy6WWJY806B/ywJ4iHKSnk74rgZhAUWERQYfR3EhfcekSV9zOEcWh6piU92EbLEBg5gmZhiskRIDVM58xEJUxmLy8U3QzI8IBqohntMicI9crTUmQtls8B%2BErQqHhodKoZcqIEf3oWK5Vn51RsPVS0lJ7hhwQNxmCvVBqhFqhlSa%2BgZrEUdgzOfECbwp5KAgEEy5WYYq22JHheB0tsDOpKky3hfS2X0PDbObxz8LnQ2FQRJKhKIzU0ZbLcl6p02kvBLFbWFKyHcJzYEk4Q5Q0ZgJaLGRRAM28KzbXeWdaXAvzyUW1UNae6sorZmYFqMLZgpLfK7h9sVxdlFWCiAwLKH5ulSWhUYConcMbbWj6kKwFis7aSw1tqp6ZDftqzM0L35jrLSepNrr3UnM9d6lcx6fX5K/BRW5KKK5fKVqC/FhFU0bhLWSvJf680QsLSO4tEku1lqjXySd06wrP3Zra%2Bd%2BNty7pOfu81o6k1ZmTKmfGfaP1iqHRhkdp6sytn2s/FwMGTn8Pg/eZdSH43Sr3e4A9HD71wgRVwRY9BuA%2BH4N4LgOhyCyK4C4BQIpDxUdA/ZZYqwwS7D4OQIg2huOLAgrbAYXryDyV8AkXjXBpD8DYCAaQ0gyTnkszsOcNmtixGkAATniAucggnhOif4EoEACQVNCe4%2BQOAsAUAYDYIkTyFAqAQBC2FxgMQmDEjMjwHgsRyA4GJJRbA4oCDYE/AAeUwm5/g/z5peYgBEVT5AIjBHqCBbgSmQtcyILlpgLkKs4FwiYSQfnUsEGYh0OBXnuvYHUO0cq6wlPBkqBV1EERxqkBAm4HAFXyKsjq/5%2BMLBgBKCyzl/LzA1tyGEGIGpUhZCCGEMoNQmhuv6C2IYYwpgLBWBm15yAix0XpUG5qXLOwjiahFKEEUuBVQKDKX9zUzpWlHU1BgHAD56jxwfNFsbhJzxznILDkNTCwXI%2BGqj9HSg2D48hZqTUiQiDqC4pqD76Q75MM1MSP7UIkftuS55/OHRHAQGcGMbwPB/CmN6MUUoBhkipHSrz0XeR0pC/6DEfnbROdMC6KMIhfOKhVE6JMWXsx5fWEmJLhX2vpjC4GDqJYKw1gGEKcIfLtaUqib4DxvjAmKuiblOKFwLaktkliHCxU%2BBiCEReDqfgvmdDzHU23LTzvDPGZADsHgZIeBbDs%2BeHw54zOxEz7EHYrm3fcE8955TqnFiBeQCAFFXLWKRei%2BF0IQVuChE997pPfvhM/yDxRTABhzuiHEJIGQh3FAqA0BV275BPzjUSGt2P/H8/ddE7l8q1fwoe690cH37fFRuFC%2BFrh2d5hh9L7Hoz5ATO7DJA5yzOefB2diDwc8WwtApcKyJwv1hi/h7UzpvThhuA7Cu6L4f7f5l6IAQAoBpYZaUDUB16xYN4cBN4t6b5t5wr8Cd4kDd697yDHaD5nbyCXZj43YgB3aK7pROCmKG4C6YA64i785i75AZBq5S7i7pC0Fm4a7tDpQq6NDMEK4c7cHG5FBy4GDDDdBUFiENDsHy6LDkTYDYD2jeZz5AHubcAijLIZZHA7aJTr6t6%2B7%2B4QCB6YEH7858joB76xYH5bBH4l5%2BaR7kAaY4AxDaa6Y%2BD6bcBn5v4eaf4%2BYn7/5cBbDx48BaAJBeEgF%2BFwKkCpCODSBAA%3D)
* [Godbolt after](https://godbolt.org/#z:OYLghAFBqd5TKALEBjA9gEwKYFFMCWALugE4A0BIEAZgQDbYB2AhgLbYgDkAjF%2BTXRMiAZVQtGIHgBYBQogFUAztgAKAD24AGfgCsp5eiyahUAV0wtyKxqiIEh1ZpgDC6embZMQAVnLOAGQImbAA5TwAjbFIQAHYtcgAHdCViByY3Dy9fJJS0oSCQ8LYomPjrbFt7IREiFlIiTM9vPxtsO3Ta%2BqJCsMjouISlOoam7NaRnuC%2BkoH4gEprdDNSVE4uAFIAJgBmYNQPHABqDZ2XCWAyYiQ2U9wNrQBBbb2mA4tsE7PxJRUGu4ez12%2B0On1OLlQw0I6ABTxeII%2BXwhUPoBAisKBr3ex3B5giRiUAH0AG5bAB0SAx8LeoKR5kshNIZmEBA4FKpcN2ODoISOLlwAEkAoSACICgBqEAAsuQjqF5kcoFKFdsAEKK%2BUAWh4CoA9Br5oDAYTCcB6OgIhITUdiegCJgjkpgNg2GweCKAOr1RIAFQYwWAEGCRCOMqOwblsojAGlZTRzSwQxJEkgrICjhnM1nsznczmMExhkd4%2BhE0cAFSPWUFoslsvl1VxhMhqJ1cjpvOdrs5ush8suFWxVVGp4ZmshiOqqVfEVHABs0lOw9HR3H4eER1VoRn88XO2XjzHQiLk%2BjO4AHEuO2uIz7p6dZ5f9x3dfqBTQjgB3T7xgiJI7qEcxgOgAnkcSDRJ835HM6IYAH47Fo2w%2BEcjC/EciTRIIpBsMYazFmQqH1M6Ry4UQpAEGsShki%2B%2Bo%2BhBq4rKQzBELKiHIcWLDDNEq5CHQwArIm6RHMwSgrNgShHEQqYtuaqAANaSZ%2B1yOtgACOZgsQQEi0Uc%2BLoApAoipJLCoFRkkYFkhZHOgH7qioGlaRI9AgbKn5IAwnxKKmFEmFJDFKOwnykOgn42R%2Bjw0Sur5HPRXnmt%2BpC8Uw/GCdUTBfss9AOt59SfJZzSSbZRxVnpZhJmZEmScG6CbplZjZbpURHEwQiag5mkshIZJHCItXST%2BXFEDxBapaQQlCOBXF6dgRDDUlSiJEJEioQZEjECBunAeBzD4SwMHMYmPEBFs4HEEc43DVFh7JUWZgRqgABKoU7vphmYOoZKbc%2BK5rvdG6oJkr1yfJAofWS6hXnCv3HiG/0hiQdT0I9EkNUQSiqiD9iMDuU4VpuoRQzdMWHtJh0OgQknMYtx5ojj2GrhI5hGPYfl3iJjAcMI1UZQNelY5516w0c8MtZ49HkxjAs4w%2BUnoEjKNifQ6OYwZ8nY58dFSkTumK2jSiqNEqsKUc%2Bp68rBvRBL2AsA6D6y9btuW6QxvyR2XF/EQEBMOLSCS67GszrLb3ySKrIQ4aP3PNF%2Bo26gSBft6X4MPQjP0MzR1HDsWzluzlQuixShuSp2czQG/n5e4zT1EchBsNdR6FhOG5kzbrjuDure22Dn2ARxW5E43J4t37bfPWFstd5gPcQ6bBM6zHQH0HJmeLaZP6EXz5ikMxG4h4HwS9VKuDayuJq5cxmDWr2JVKBsPiqnj5abtG98ioPRznz52BX4SxbNpuO%2BD9VRnmfgPHw78o66SlOgYknx96eTljNYAwQmDl2Ko8MAXAqYvW2qqLBFkq5eA7IeNUssnovTAdOZ%2Br8o4ZnVGQnYs5AYdzAYTOhfIThbGHEw1c498ZPzlFw9ULDU5sIXsTfUJBMDoBAEBTAugzBFmkpTJBccE5TyQQmB0bA0Z/hxixCiEkgJMEwE1Wa80RLqESOac6W9TIBQIAALwku7X40QvaCJAUHXhIcw713UJHA8GYPYeIgFuARZ57a%2BJBv4iOH8/oRlQdETIpDeFTxnn3LYKEQFLlNvqT83pNSMDganAA4sfacGAJASVQAGIWTcRZJKYCEUg480mzgyeDQC%2BpckcMSRuZJpBMgMPSaPbu3SuE5PYeqGKhTSCJGKdgUpRwKkn14jUpQdSTANLus01p49RmdPGdPSZvSZkjkkUvFew1/Lk2KWtVO4h44byStTfW64LrYBQdxUgdBGAdhvlPc26N76qjvG/HcGwhxaDJEhWIkCDy6WWJY806B/ywJ4iHKSnk74rgZhAUWERQYfR3EhfcekSV9zOEcWh6piU92EbLEBg5gmZhiskRIDVM58xEJUxmLy8U3QzI8IBqohntMicI9crTUmQtls8B%2BErQqHhodKoZcqIEf3oWK5Vn51RsPVS0lJ7hhwQNxmCvVBqhFqhlSa%2BgZrEUdgzOfECbwp5KAgEEy5WYYq22JHheB0tsDOpKky3hfS2X0PDbObxz8LnQ2FQRJKhKIzU0ZbLcl6p02kvBLFbWFKyHcJzYEk4Q5Q0ZgJaLGRRAM28KzbXeWdaXAvzyUW1UNae6sorZmYFqMLZgpLfK7h9sVxdlFWCiAwLKH5ulSWhUYConcMbbWj6kKwFis7aSw1tqp6ZDftqzM0L35jrLSepNrr3UnM9d6lcx6fX5K/BRW5KKK5fKVqC/FhFU0bhLWSvJf680QsLSO4tEku1lqjXySd06wrP3Zra%2Bd%2BNty7pOfu81o6k1ZmTKmfGfaP1iqHRhkdp6sytn2s/FwMGTn8Pg/eZdSH43Sr3e4A9HD71wgRVwRY9BuA%2BH4N4LgOhyCyK4C4BQIpDxUdA/ZZYqwwS7D4OQIg2huOLAgrbAYXryDyV8AkXjXBpD8DYCAaQ0gyTnkszsOcNmtixGkAATniAucggnhOif4EoEACQVNCe4%2BQOAsAUAYDYIkTyFAqAQBC2FxgMQmDEjMjwHgsRyA4GJJRbA4oCDYE/AAeUwm5/g/z5peYgBEVT5AIjBHqCBbgSmQtcyILlpgLkKs4FwiYSQfnUsEGYh0OBXnuvYHUO0cq6wlPBkqBV1EERxqkBAm4HAFXyKsjq/5%2BMLBgBKCyzl/LzA1tyGEGIGpUhZCCGEMoNQmhuv6C2IYYwpgLBWBm15yAix0XpUG5qXLOwjiahFKEEUuBVQKDKX9zUzpWlHU1BgHAD56jxwfNFsbhJzxznILDkNTCwXI%2BGqj9HSg2D48hZqTUiQiDqC4pqD76Q75MM1MSP7UIkftuS55/OHRHAQGcGMbwPB/CmN6MUUoBhkipHSrz0XeR0pC/6DEfnbROdMC6KMIhfOKhVE6JMWXsx5fWEmJLhX2vpjC4GDqJYKw1gGEKcIfLtaUqib4DxvjAmKuiblOKFwLaktkliHCxU%2BBiCEReDqfgvmdDzHU23LTzvDPGZADsHgZIeBbDs%2BeHw54zOxEz7EHYrm3fcE8955TqnFiBeQCAFFXLWKRei%2BF0IQVuChE997pPfvhM/yDxRTABhzuiHEJIGQh3FAqA0BV275BPzjUSGt2P/H8/ddE7l8q1fwoe690cH37fFRuFC%2BFrh2d5hh9L7Hoz5ATO7DJA5yzOefB2diDwc8WwtApcKyJwv1hi/h7UzpvThhuA7Cu6L4f7f5l6IAQAoBpYZaUDUB16xYN4cBN4t6b5t5wr8Cd4kDd697yDHaD5nbyCXZj43YgB3aK7pROCmKG4C6YA64i785i75AZBq5S7i7pC0Fm4a7tDpQq6NDMEK4c7cHG5FBy4GDDDdBUFiENDsHy6LDkTYDYD2jeZz5AHubcAijLIZZHA7aJTr6t6%2B7%2B4QCB6YEH7858joB76xYH5bBH4l5%2BaR7kAaY4AxDaa6Y%2BD6bcBn5v4eaf4%2BYn7/5cBbDx48BaAJBeEgF%2BFwKkCpCODSBAA%3D)

Check the code comments below for details. Notice that we need to modify the load pattern such that memory access is now contiguous; furthermore, for tile edges or unaligned addresses, we still fall back to scalar loads, and zero-fill any out-of-bounds elements. 

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int TILE_SIZE = 16;
constexpr int ROWS_PER_THREAD = 8;
constexpr int COLS_PER_THREAD = 8;

constexpr int TILE_SIZE_M = TILE_SIZE * ROWS_PER_THREAD;
constexpr int TILE_SIZE_N = TILE_SIZE;
constexpr int TILE_SIZE_K = TILE_SIZE * COLS_PER_THREAD;

// vectorized loading parameters
constexpr int NUM_THREADS = TILE_SIZE * TILE_SIZE;
constexpr int VECTOR_SIZE = 4;

constexpr int A_LOADS_PER_THREAD = ROWS_PER_THREAD / VECTOR_SIZE;
constexpr int B_LOADS_PER_THREAD = COLS_PER_THREAD / VECTOR_SIZE;

static_assert(ROWS_PER_THREAD % VECTOR_SIZE == 0);
static_assert(COLS_PER_THREAD % VECTOR_SIZE == 0);
static_assert(TILE_SIZE_N % VECTOR_SIZE == 0);


// load four contiguous floats from global memory
__device__ float4 load_float4(
    const float* matrix,
    int m, int n,
    int M, int N
) {
    if (m >= M || n >= N) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float* ptr = matrix + static_cast<size_t>(m) * N + n;

    // only load with int4 load when all four elements are valid and aligned
    // & 15 gets the last four bits, if it is divisible by 16, should be == 0
    if (N - n >= 4 && (reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
        return *reinterpret_cast<const float4*>(ptr);
    }

    // scalar fallback for partial or unaligned vectors.
    return make_float4(
        ptr[0],
        n + 1 < N ? ptr[1] : 0.0f,
        n + 2 < N ? ptr[2] : 0.0f,
        n + 3 < N ? ptr[3] : 0.0f
    );
}


// load tile from global memory into registers.
__device__ __forceinline__
void prefetch_tile(
    const float* A, const float* B,
    float4* nextA, float4* nextB,
    int block_m, int n, int block_k,
    int tid,
    int M, int N, int K
) {
    #pragma unroll
    for (int i = 0; i < A_LOADS_PER_THREAD; i++) {
        // Note: use tid for contiguous memory loading
        const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

        const int local_m = idx / TILE_SIZE_N;
        const int local_n = idx % TILE_SIZE_N;

        nextA[i] = load_float4(
            A,
            block_m + local_m,
            n + local_n,
            M, N
        );
    }

    #pragma unroll
    for (int i = 0; i < B_LOADS_PER_THREAD; i++) {
        // Note: use tid for contiguous memory loading
        const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

        const int local_n = idx / TILE_SIZE_K;
        const int local_k = idx % TILE_SIZE_K;

        nextB[i] = load_float4(
            B,
            n + local_n,
            block_k + local_k,
            N, K
        );
    }
}


__global__ void matrix_multiplication_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
    // ensure 16-byte alignment for float4 stores.
    __shared__ __align__(16) float Atile[2][TILE_SIZE_M * TILE_SIZE_N];
    __shared__ __align__(16) float Btile[2][TILE_SIZE_N * TILE_SIZE_K];

    // local threading parameters.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // NOTE: use tid for contiguous memory loading
    const int tid = ty * TILE_SIZE + tx;
    // separate block offsets from thread offsets. Block offsets are for compute, thread offsets for loading
    const int block_m = blockIdx.y * TILE_SIZE_M;
    const int block_k = blockIdx.x * TILE_SIZE_K;
    const int m = block_m + ty;
    const int k = block_k + tx;

    float acc[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f};

    // vectorized prefetch registers
    float4 nextA[A_LOADS_PER_THREAD];
    float4 nextB[B_LOADS_PER_THREAD];

    // load first tile into registers
    if (N > 0) {
        prefetch_tile(
            A, B, nextA, nextB,
            block_m, 0, block_k, tid, M, N, K
        );
    }

    for (int n = 0; n < N; n += TILE_SIZE_N) {

        // if true, n is odd
        const int buffer = (n / TILE_SIZE_N) & 1;

        // step 1: load registers -> shared memory
        #pragma unroll
        for (int i = 0; i < A_LOADS_PER_THREAD; i++) {
            const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

            // 128-bit memory storing
            *reinterpret_cast<float4*>(&Atile[buffer][idx]) = nextA[i];
        }

        #pragma unroll
        for (int i = 0; i < B_LOADS_PER_THREAD; i++) {
            const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;
            // 128-bit memory storing
            *reinterpret_cast<float4*>(&Btile[buffer][idx]) = nextB[i];
        }

        // remember to sync threads
        __syncthreads();

        // now, global -> register loads (which takes longer) and compute can be parallel

        // step 2: load tile from global -> registers
        if (n + TILE_SIZE_N < N) {
            const int next_n = n + TILE_SIZE_N;

            // Note: this performs vectorized loads
            prefetch_tile(
                A, B, nextA, nextB,
                block_m, next_n, block_k, tid, M, N, K
            );
        }

        // step 3: compute using current shared memory buffer
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE_N; n0++) {
            float regA[ROWS_PER_THREAD];
            float regB[COLS_PER_THREAD];

            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                regA[i] = Atile[buffer][(ty + i * TILE_SIZE) * TILE_SIZE_N + n0
                ];
            }

            #pragma unroll
            for (int j = 0; j < COLS_PER_THREAD; j++) {
                regB[j] = Btile[buffer][n0 * TILE_SIZE_K + tx + j * TILE_SIZE
                ];
            }

            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                #pragma unroll
                for (int j = 0; j < COLS_PER_THREAD; j++) {
                    acc[i * COLS_PER_THREAD + j] += regA[i] * regB[j];
                }
            }
        }
        // note: no need to sync threads, the next iter writes to the other buffer
    }

    // write all outputs
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; j++) {
            const int global_m = m + i * TILE_SIZE;
            const int global_k = k + j * TILE_SIZE;

            // C[m+i, k+j] = acc[i, j]. Address boundary conditions
            if (global_m < M && global_k < K) {
                C[static_cast<size_t>(global_m) * K + global_k] = acc[i * COLS_PER_THREAD + j];
            }
        }
    }
}


// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE_K - 1) / TILE_SIZE_K,
                       (M + TILE_SIZE_M - 1) / TILE_SIZE_M); // Note: this needs to be TILE_SIZE_M because we are doing more work per thread

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

</details> 

This runs for **88.10 ms**, at the 99.5th percentile.

## Final Touch-Ups

With double-buffering and load vectorization, we are able to tune the implementation below to run with **75.88 ms**, reaching the 100th percentile on LeetGPU. At the time of writing, it is the fastest submission on the LeetGPU matmul leaderboard.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int TILE_SIZE = 16;
constexpr int ROWS_PER_THREAD = 8;
constexpr int COLS_PER_THREAD = 16;

constexpr int TILE_SIZE_M = TILE_SIZE * ROWS_PER_THREAD;
constexpr int TILE_SIZE_N = TILE_SIZE;
constexpr int TILE_SIZE_K = TILE_SIZE * COLS_PER_THREAD;

// vectorized loading parameters
constexpr int NUM_THREADS = TILE_SIZE * TILE_SIZE;
constexpr int VECTOR_SIZE = 4;

constexpr int A_LOADS_PER_THREAD = ROWS_PER_THREAD / VECTOR_SIZE;
constexpr int B_LOADS_PER_THREAD = COLS_PER_THREAD / VECTOR_SIZE;

static_assert(ROWS_PER_THREAD % VECTOR_SIZE == 0);
static_assert(COLS_PER_THREAD % VECTOR_SIZE == 0);
static_assert(TILE_SIZE_N % VECTOR_SIZE == 0);


// load four contiguous floats from global memory
__device__ float4 load_float4(
    const float* matrix,
    int m, int n,
    int M, int N
) {
    if (m >= M || n >= N) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float* ptr = matrix + static_cast<size_t>(m) * N + n;

    // only load with int4 load when all four elements are valid and aligned
    if (N - n >= 4 && (reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
        return *reinterpret_cast<const float4*>(ptr);
    }

    // scalar fallback for partial or unaligned vectors.
    return make_float4(
        ptr[0],
        n + 1 < N ? ptr[1] : 0.0f,
        n + 2 < N ? ptr[2] : 0.0f,
        n + 3 < N ? ptr[3] : 0.0f
    );
}


// load tile from global memory into registers.
__device__ __forceinline__
void prefetch_tile(
    const float* A, const float* B,
    float4* nextA, float4* nextB,
    int block_m, int n, int block_k,
    int tid,
    int M, int N, int K
) {
    #pragma unroll
    for (int i = 0; i < A_LOADS_PER_THREAD; i++) {
        // Note: use tid for contiguous memory loading
        const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

        const int local_m = idx / TILE_SIZE_N;
        const int local_n = idx % TILE_SIZE_N;

        nextA[i] = load_float4(
            A,
            block_m + local_m,
            n + local_n,
            M, N
        );
    }

    #pragma unroll
    for (int i = 0; i < B_LOADS_PER_THREAD; i++) {
        // Note: use tid for contiguous memory loading
        const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

        const int local_n = idx / TILE_SIZE_K;
        const int local_k = idx % TILE_SIZE_K;

        nextB[i] = load_float4(
            B,
            n + local_n,
            block_k + local_k,
            N, K
        );
    }
}


__global__ void matrix_multiplication_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
    // ensure 16-byte alignment for float4 stores.
    __shared__ __align__(16) float Atile[2][TILE_SIZE_M * TILE_SIZE_N];
    __shared__ __align__(16) float Btile[2][TILE_SIZE_N * TILE_SIZE_K];

    // local threading parameters.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // NOTE: use tid for contiguous memory loading
    const int tid = ty * TILE_SIZE + tx;
    // separate block offsets from thread offsets. Block offsets are for compute, thread offsets for loading
    const int block_m = blockIdx.y * TILE_SIZE_M;
    const int block_k = blockIdx.x * TILE_SIZE_K;
    const int m = block_m + ty;
    const int k = block_k + tx;

    float acc[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f};

    // vectorized prefetch registers
    float4 nextA[A_LOADS_PER_THREAD];
    float4 nextB[B_LOADS_PER_THREAD];

    // load first tile into registers
    if (N > 0) {
        prefetch_tile(
            A, B, nextA, nextB,
            block_m, 0, block_k, tid, M, N, K
        );
    }

    for (int n = 0; n < N; n += TILE_SIZE_N) {

        // if true, n is odd
        const int buffer = (n / TILE_SIZE_N) & 1;

        // step 1: load registers -> shared memory
        #pragma unroll
        for (int i = 0; i < A_LOADS_PER_THREAD; i++) {
            const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

            // use 128-bit shared memory stores
            *reinterpret_cast<float4*>(&Atile[buffer][idx]) = nextA[i];
        }

        #pragma unroll
        for (int i = 0; i < B_LOADS_PER_THREAD; i++) {
            const int idx = (tid + i * NUM_THREADS) * VECTOR_SIZE;

            *reinterpret_cast<float4*>(&Btile[buffer][idx]) = nextB[i];
        }

        // remember to sync threads
        __syncthreads();

        // now, global -> register loads (which takes longer) and compute can be parallel

        // step 2: load tile from global -> registers
        if (n + TILE_SIZE_N < N) {
            const int next_n = n + TILE_SIZE_N;

            // Note: this performs vectorized loads
            prefetch_tile(
                A, B, nextA, nextB,
                block_m, next_n, block_k, tid, M, N, K
            );
        }

        // step 3: compute using current shared memory buffer
        #pragma unroll
        for (int n0 = 0; n0 < TILE_SIZE_N; n0++) {
            float regA[ROWS_PER_THREAD];
            float regB[COLS_PER_THREAD];

            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                regA[i] = Atile[buffer][(ty + i * TILE_SIZE) * TILE_SIZE_N + n0
                ];
            }

            #pragma unroll
            for (int j = 0; j < COLS_PER_THREAD; j++) {
                regB[j] = Btile[buffer][n0 * TILE_SIZE_K + tx + j * TILE_SIZE
                ];
            }

            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; i++) {
                #pragma unroll
                for (int j = 0; j < COLS_PER_THREAD; j++) {
                    acc[i * COLS_PER_THREAD + j] += regA[i] * regB[j];
                }
            }
        }
        // note: no need to sync threads, the next iter writes to the other buffer
    }

    // write all outputs
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; j++) {
            const int global_m = m + i * TILE_SIZE;F
            const int global_k = k + j * TILE_SIZE;

            // C[m+i, k+j] = acc[i, j]. Address boundary conditions
            if (global_m < M && global_k < K) {
                C[static_cast<size_t>(global_m) * K + global_k] = acc[i * COLS_PER_THREAD + j];
            }
        }
    }
}


// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((K + TILE_SIZE_K - 1) / TILE_SIZE_K,
                       (M + TILE_SIZE_M - 1) / TILE_SIZE_M); // Note: this needs to be TILE_SIZE_M because we are doing more work per thread

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

</details> 

![Latest Submission Results](/assets/MM/latest_submission.png)

There are still a few more optimizations I want to explore, such as warp-tiling as suggested in [this blog](https://siboehm.com/articles/22/CUDA-MMM) as well as asynchronous global -> shared memory loading using `cp.async`. But those will be done in a future post another day.
