---
name: MM GPU Optimization
tools: [CUDA]
image: /assets/MM/MM_cover.png
description: Optimizing Matmul on GPU using CUDA
---

# Back To Basics: Optimizing Matmul on GPU using CUDA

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

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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

This runs for **995.06 ms**, at the 8.5th percentile.

## Iteration 2: Leverage Shared Memory
<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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


<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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

This runs for **103.44 ms**, at the 98.8th percentile.

## Iteration 7: Double Buffering

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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
This runs for **104.65 ms**, at the 98.5th percentile.

## Iteration 8: Load Vectorization



<details markdown="1" style="margin-bottom: 0.5rem;">
<summary>Show code</summary>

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
