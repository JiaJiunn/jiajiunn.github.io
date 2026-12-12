---
name: Transpose GPU Optimization
tools: [CUDA]
image: /assets/transpose/transpose_cover.png
description: Exploring optimizing data movement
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

# Optimizing Matrix Transpose on GPU 

Matrix transpose is an interesting optimization problem because unlike other matrix operations such as matmul and convolution, transpose involves no arithmetic, thus its performance depends purely on how efficiently the kernel moves data. This [talk](https://www.nvidia.com/en-us/on-demand/session/gtc25-s73619/) briefly covers several optimization ideas, so I figured it would be fun to test them out. 

Similar to the previous [post](https://jiajiunn.github.io/projects/mmgpuoptimization), I'll be using [LeetGPU](https://leetgpu.com/)'s NVIDIA T4 GPUs for benchmarking and analysis.

## Baseline Code

We will use the input signature from [LeetGPU](https://leetgpu.com/challenges/matrix-transpose). For an input matrix `A` of size `rows x cols`, we want to find `A^T` of size `cols x rows`. A naive CPU implementation will be to just iterate over the output matrix, and swap each element's `row` and `col`:

```cpp
for (int row = 0; row < rows; row++) {
    for (int col = 0; col < cols; col++) {
        output[col][row] = matrix[row][col];
    }
}
```

## Iteration 1: Naive GPU with Memory Coalescing

As a starting point, we move the logic onto GPU device and assign one thread per output element. By using the y-axis for columns, we are able to coalesce the memory reads, but writes will still not be coalesced. 

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x; // for memory coalesced read
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        // output[col][row] = input[row][col]
        output[col * rows + row] = input[row * cols + col];
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **2.68 ms**, at the 46.1st percentile of LeetGPU.

## Iteration 2: Leverage Shared Memory

Below, we write a naive implementation loading from global -> shared memory, then shared memory -> global. The first global -> shared memory read is coalesced, reading from shared memory is much faster, and our hope is that shared memory -> global writes will be coalesced.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

const int TILE_SIZE = 32;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && col < cols) {
        // tile[ty][tx] = input[row][col]
        tile[ty * TILE_SIZE + tx] = input[row * cols + col];
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    if (row < rows && col < cols) {
        // output[col][row] = tile[ty][tx] 
        // note: number of output columns is rows
        output[col * rows + row] = tile[ty * TILE_SIZE + tx];
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

However, this still runs slower for **4.06 ms** at the 6.9th percentile. This is because the output writes are still not coalesced. We can coalesce the write by flipping the tile indexing twice:

![Thread Indexing](/assets/transpose/transpose_tiling.png)

Check the code comments below for details:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

const int TILE_SIZE = 32;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && col < cols) {
        // tile[ty][tx] = input[row][col]
        tile[ty * TILE_SIZE + tx] = input[row * cols + col];
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col < rows) {
        // output[output_row][output_col] = input[tx][ty]
        // note: number of output columns is rows
        output[out_row * rows + out_col] = tile[tx * TILE_SIZE + ty];
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **2.61 ms**, at the 66.9th percentile.

## Iteration 3: Memory Swizzling

To be honest, the main reason I wanted to play around with transpose optimization is to explore implementing memory swizzling ([good introduction](https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/)) in order to avoid memory bank collisions. In the implementations above, since we are reading column-by-column across the shared memory tile, each read is a `TILE_SIZE`-way memory bank conflict. There are multiple ways to completely remove this conflict, but here I want to try implementing XOR swizzling.

The core idea is that we can change where each element lives in shared memory by XOR-ing its column index with its row index. We store the logical element `tile[row][col]` at `tile[row][col ^ row]` and use the same mapping to find it when reading the tile back. Since XOR is self-inverse, applying it twice with the same value recovers the original:
```
(col ^ row) ^ row = col ^ (row ^ row) = col ^ 0 = col
```

![XOR Swizzling Diagram](/assets/transpose/XOR_swizzling_diagram.png)

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

const int TILE_SIZE = 32;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && col < cols) {
        // tile[ty][tx] = input[row][col]
        // swizzle column
        tile[ty * TILE_SIZE + (tx ^ ty)] = input[row * cols + col];
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col < rows) {
        // output[output_row][output_col] = input[tx][ty]
        // note: number of output columns is rows
        // swizzle column back
        output[out_row * rows + out_col] = tile[tx * TILE_SIZE + (ty ^ tx)];
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **1.90 ms**, at the 90.3rd percentile. SM throughput is 21.7% and DRAM throughput 64.3%.

While the above solution works well to avoid memory bank conflicts, there is actually an alternative that is much simpler to understand -- we can just add an extra column to the shared tile. This works because the extra column changes the stride between rows, in our example from 32 to 33. So when a warp reads down a column, its 32 lanes now hit 32 distinct banks. Note that the extra column is just padding, and the logical tile still remains `32 × 32`.

![Tile Padding Swizzling Diagram](/assets/transpose/tile_padding_swizzling_diagram.png)

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

const int TILE_SIZE = 32;
const int TILE_SWIZZLED_COLS = TILE_SIZE + 1;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SWIZZLED_COLS];

    // step 1: global -> shared memory
    if (row < rows && col < cols) {
        // tile[ty][tx] = input[row][col]
        tile[ty * TILE_SWIZZLED_COLS + tx] = input[row * cols + col];
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col < rows) {
        // output[output_row][output_col] = tile[tx][ty]
        // note: number of output columns is rows
        output[out_row * rows + out_col] = tile[tx * TILE_SWIZZLED_COLS + ty];
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

This runs for **1.94 ms**, at the 87.5th percentile. The performance for both implementations are similar, but here I am more inclined to iterate on top of the XOR swizzling implementation for two reasons:

1. The extra column uses additional shared memory, which could affect performance if we increase the shared tile size during tuning
2. The extra column also causes consecutive rows to not align to 16-byte boundaries, so I'm not sure if this will affect shared memory access performance.

Therefore, the next iterations all are built on top of our earlier XOR swizzling version.

## Iteration 4: Thread Coarsening (1D)

Similar to our previous [matmul optimization](https://jiajiunn.github.io/projects/mmgpuoptimization), let's increase the amount of work each thread handles:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

const int TILE_SIZE = 32;
const int ROW_COARSENING_FACTOR = 8;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    // repeat by thread coarsening factor
    for (int i = 0; i < TILE_SIZE; i += ROW_COARSENING_FACTOR) {
        if (row + i < rows && col < cols) {
            // tile[ty+i][tx] = input[row+i][col]
            // swizzle column
            tile[(ty+i) * TILE_SIZE + (tx ^ (ty+i))] = input[(row+i) * cols + col];
        }
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    for (int i = 0; i < TILE_SIZE; i += ROW_COARSENING_FACTOR) {
        if (out_row+i < cols && out_col < rows) {
            // output[output_row+i][output_col] = tile[tx][ty+i]
            // read across tile col, write across output row for transpose
            // note: number of output columns is rows
            // swizzle column back
            output[(out_row+i) * rows + out_col] = tile[tx * TILE_SIZE + ((ty+i) ^ tx)];
        }
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    // reduce this for coarsened threads
    dim3 threadsPerBlock(TILE_SIZE, ROW_COARSENING_FACTOR);
    // note: blocks must be based on tile size, but ROW_COARSENING_FACTOR changed threadsPerBlock.y, so need to compensate
    dim3 blocksPerGrid((cols + TILE_SIZE - 1) / TILE_SIZE,
                       (rows + TILE_SIZE - 1) / TILE_SIZE);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

Note that one difference from matmul is that, with XOR swizzling, it would be more beneficial to only do 1D thread coarsening. 2D tiling is not worth it because coarsening along the `y`-axis already reduces thread count while keeping each warp on consecutive `x` positions. Coarsening along the `x`-axis as well won't offer additional input reuse, but instead could affect our current coalesced global accesses set-up.

After tuning `ROW_COARSENING_FACTOR`, the above code runs for **2.0 ms** at the 84.7th percentile. SM throughput is 17.2% and DRAM throughput 65.6%.

With loop unrolling:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

const int TILE_SIZE = 32;
const int ROW_COARSENING_FACTOR = 8;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    // repeat by thread coarsening factor
    #pragma unroll
    for (int i = 0; i < TILE_SIZE; i += ROW_COARSENING_FACTOR) {
        if (row + i < rows && col < cols) {
            // tile[ty+i][tx] = input[row+i][col]
            // swizzle column
            tile[(ty+i) * TILE_SIZE + (tx ^ (ty+i))] = input[(row+i) * cols + col];
        }
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    #pragma unroll
    for (int i = 0; i < TILE_SIZE; i += ROW_COARSENING_FACTOR) {
        if (out_row+i < cols && out_col < rows) {
            // output[output_row+i][output_col] = tile[tx][ty+i]
            // read across tile col, write across output row for transpose
            // note: number of output columns is rows
            // swizzle column back
            output[(out_row+i) * rows + out_col] = tile[tx * TILE_SIZE + ((ty+i) ^ tx)];
        }
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    // reduce this for coarsened threads
    dim3 threadsPerBlock(TILE_SIZE, ROW_COARSENING_FACTOR);
    // note: blocks must be based on tile size, but ROW_COARSENING_FACTOR changed threadsPerBlock.y, so need to compensate
    dim3 blocksPerGrid((cols + TILE_SIZE - 1) / TILE_SIZE,
                       (rows + TILE_SIZE - 1) / TILE_SIZE);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```

</details>

It still runs for **1.99 ms** at the 85.1st percentile, which is slower than our previous iteration. My understanding is that thread coarsening only really helps with amortizing thread-level overhead, but unlike matmul, matrix transpose does not have much register-level data re-use opportunities. We can see this in the results: SM throughput reducing from 21.7% to 17.2% while DRAM throughput not change, suggesting SM-side overhead wins, but since the current transpose implementation is possibly memory-bound, it does not improve end-to-end performance. In fact, since thread coarsening could affect instruction dependencies and memory request scheduling, it could even lead to worse performance.

With that in mind, I reverted to the previous non-thread coarsened implementation to continue our optimization.

## Iteration 5: Load Vectorization

Similar to our [matmul optimization](https://jiajiunn.github.io/projects/mmgpuoptimization), we also try vectorizing the float32 load operations with float4 loads instead. This requires several changes:
1. Updating the memory loading/writing to operate on groups of four consecutive fp32 values
2. Updating XOR swizzling to operate on _groups_ of four elements, by clearing the lowest two bits

Check the code comments below for details:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint>

const int TILE_SIZE = 32;
const int VECTORIZATION_FACTOR = 4;

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    // make each thread process 4x as many elements
    const int tx = threadIdx.x * VECTORIZATION_FACTOR;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    // explicit 16-byte alignment for float4 accesses
    __shared__ __align__(16) float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && (col+VECTORIZATION_FACTOR-1) < cols) {
        // tile[ty][tx] = input[row][col]
        // swizzle column tx -> tx^ty
        // tile[ty * TILE_SIZE + (tx ^ ty)] = input[row * cols + col];

        // vectorized read // same read but with float4
        const float4 tmp = *reinterpret_cast<const float4*>(&input[row * cols + col]);

        // vector-compatible XOR swizzling
        const int swizzled_col = tx ^ (ty & ~3);
        *reinterpret_cast<float4*>(&tile[ty * TILE_SIZE + swizzled_col]) = tmp;   
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col + VECTORIZATION_FACTOR - 1 < rows) {
        // output[output_row][output_col] = tile[tx][ty]
        // note: number of output columns is rows
        // swizzle column back
        // output[out_row * rows + out_col] = tile[tx * TILE_SIZE + (ty ^ tx)];

        // tile[tx+i][ty^tx] for consecutive
        const int swizzled_col_x = ty ^ ((tx + 0) & ~3);
        const int swizzled_col_y = ty ^ ((tx + 1) & ~3);
        const int swizzled_col_z = ty ^ ((tx + 2) & ~3);
        const int swizzled_col_w = ty ^ ((tx + 3) & ~3);

        float4 tmp;
        tmp.x = tile[(tx+0) * TILE_SIZE + swizzled_col_x];
        tmp.y = tile[(tx+1) * TILE_SIZE + swizzled_col_y];
        tmp.z = tile[(tx+2) * TILE_SIZE + swizzled_col_z];
        tmp.w = tile[(tx+3) * TILE_SIZE + swizzled_col_w];

        *reinterpret_cast<float4*>(&output[out_row * rows + out_col]) = tmp;
    }
}

__global__ void matrix_transpose_kernel_scalar_fallback(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && col < cols) {
        // tile[ty][tx] = input[row][col]
        // swizzle column
        tile[ty * TILE_SIZE + (tx ^ ty)] = input[row * cols + col];
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col < rows) {
        // output[output_row][output_col] = input[tx][ty]
        // note: number of output columns is rows
        // swizzle column back
        output[out_row * rows + out_col] = tile[tx * TILE_SIZE + (ty ^ tx)];
    }
}


// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {

    const bool can_vectorize = (
        rows % VECTORIZATION_FACTOR == 0 &&
        cols % VECTORIZATION_FACTOR == 0 &&
        reinterpret_cast<std::uintptr_t>(input) % 16 == 0 && // 16-byte alignment
        reinterpret_cast<std::uintptr_t>(output) % 16 == 0 // 16-byte alignment
    );

    if (can_vectorize) {
        dim3 threadsPerBlock(TILE_SIZE / VECTORIZATION_FACTOR, TILE_SIZE);
        dim3 blocksPerGrid((cols + TILE_SIZE - 1) / TILE_SIZE,
                        (rows + TILE_SIZE - 1) / TILE_SIZE);

        matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    } else {
        dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
        dim3 blocksPerGrid((cols + TILE_SIZE - 1) / TILE_SIZE,
                        (rows + TILE_SIZE - 1) / TILE_SIZE);
        matrix_transpose_kernel_scalar_fallback<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    }
    cudaDeviceSynchronize();
}
```

</details>

This runs for **1.98 ms** at the 85.7th percentile. SM throughput is 8.1% and DRAM throughput 67.8%. This is not a large improvement either; my understanding is that in most applications, load vectorization helps by reducing memory instruction count (in this instance, 4 load instructions become 1). But vectorization does not inherently change the amount of data transferred, so the fact that we get roughly on-par runtime just suggests that the performance bottleneck does not lie in memory instruction issue throughput. Regardless, it should be helpful to keep this optimization, since vectorization can still reduce pressure on the instruction scheduler and memory instruction issue pipelines. This can still create potential headroom for subsequent optimizations.

## Fine-Tuning & Final Touch-Ups

After fine-tuning the tile size and adding the `__restrict__` type qualifier to enable further compiler optimizations, we finally get a run of **1.80 ms** at the 99.4th percentile. SM throughput is 21.3% and DRAM throughput is 69.1%.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint>

const int TILE_SIZE = 8;
const int VECTORIZATION_FACTOR = 4;

__global__ void matrix_transpose_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    // make each thread process 4x as many elements
    const int tx = threadIdx.x * VECTORIZATION_FACTOR;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    // explicit 16-byte alignment for float4 accesses
    __shared__ __align__(16) float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && (col+VECTORIZATION_FACTOR-1) < cols) {
        // tile[ty][tx] = input[row][col]
        // swizzle column tx -> tx^ty
        // tile[ty * TILE_SIZE + (tx ^ ty)] = input[row * cols + col];

        // vectorized read // same read but with float4
        const float4 tmp = *reinterpret_cast<const float4*>(&input[row * cols + col]);

        // vector-compatible XOR swizzling
        const int swizzled_col = tx ^ (ty & ~3);
        *reinterpret_cast<float4*>(&tile[ty * TILE_SIZE + swizzled_col]) = tmp;   
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col + VECTORIZATION_FACTOR - 1 < rows) {
        // output[output_row][output_col] = tile[tx][ty]
        // note: number of output columns is rows
        // swizzle column back
        // output[out_row * rows + out_col] = tile[tx * TILE_SIZE + (ty ^ tx)];

        // tile[tx+i][ty^tx] for consecutive
        const int swizzled_col_x = ty ^ ((tx + 0) & ~3);
        const int swizzled_col_y = ty ^ ((tx + 1) & ~3);
        const int swizzled_col_z = ty ^ ((tx + 2) & ~3);
        const int swizzled_col_w = ty ^ ((tx + 3) & ~3);

        float4 tmp;
        tmp.x = tile[(tx+0) * TILE_SIZE + swizzled_col_x];
        tmp.y = tile[(tx+1) * TILE_SIZE + swizzled_col_y];
        tmp.z = tile[(tx+2) * TILE_SIZE + swizzled_col_z];
        tmp.w = tile[(tx+3) * TILE_SIZE + swizzled_col_w];

        *reinterpret_cast<float4*>(&output[out_row * rows + out_col]) = tmp;
    }
}

__global__ void matrix_transpose_kernel_scalar_fallback(const float* input, float* output, int rows, int cols) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx; // for memory coalesced read
    const int row = blockIdx.y * TILE_SIZE + ty;

    __shared__ float tile[TILE_SIZE * TILE_SIZE];

    // step 1: global -> shared memory
    if (row < rows && col < cols) {
        // tile[ty][tx] = input[row][col]
        // swizzle column
        tile[ty * TILE_SIZE + (tx ^ ty)] = input[row * cols + col];
    }

    // remember to sync threads
    __syncthreads();

    // step 2: shared memory -> global
    // transpose blocks without changing thread index
    const int out_col = blockIdx.y * TILE_SIZE + tx;
    const int out_row = blockIdx.x * TILE_SIZE + ty;
    // within blocks, transpose again thread index for memory coalesced write
    // note: number of output rows and cols are swapped
    if (out_row < cols && out_col < rows) {
        // output[output_row][output_col] = input[tx][ty]
        // note: number of output columns is rows
        // swizzle column back
        output[out_row * rows + out_col] = tile[tx * TILE_SIZE + (ty ^ tx)];
    }
}


// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {

    const bool can_vectorize = (
        rows % VECTORIZATION_FACTOR == 0 &&
        cols % VECTORIZATION_FACTOR == 0 &&
        reinterpret_cast<std::uintptr_t>(input) % 16 == 0 && // 16-byte alignment
        reinterpret_cast<std::uintptr_t>(output) % 16 == 0 // 16-byte alignment
    );

    if (can_vectorize) {
        dim3 threadsPerBlock(TILE_SIZE / VECTORIZATION_FACTOR, TILE_SIZE);
        dim3 blocksPerGrid((cols + TILE_SIZE - 1) / TILE_SIZE,
                        (rows + TILE_SIZE - 1) / TILE_SIZE);

        matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    } else {
        dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
        dim3 blocksPerGrid((cols + TILE_SIZE - 1) / TILE_SIZE,
                        (rows + TILE_SIZE - 1) / TILE_SIZE);
        matrix_transpose_kernel_scalar_fallback<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    }
    cudaDeviceSynchronize();
}
```

</details>

![Results](/assets/transpose/results.png)

To further boost the performance, I suspect we would need to focus the next optimizations on the memory subsystem. For instance, we could do a warp-level transpose on the registers (instead of using shared memory), with a 2D register tile to transpose. Obviously, the tile would be much smaller and likely needs to be fine-tuned to not cause any memory spillage, but I'll explore that in a future post.