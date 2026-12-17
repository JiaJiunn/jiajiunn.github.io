---
name: Histogram GPU Optimization
order: 3
tools: [CUDA]
image: /assets/histogram/histogram_cover.png
description: Parallel Histogramming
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

# Optimizing Histogramming on GPU

GPU histogramming is another interesting optimization problem because unlike our previous [matmul](https://jiajiunn.github.io/projects/mmgpuoptimization) and [transpose](https://jiajiunn.github.io/projects/transposegpuoptimization) optimizations, histogramming performance depends heavily on the distribution of input data, not just input size.

## Baseline Code

Let's start with LeetGPU’s histogramming problem: given an input array of `N` integers, where each integer lies within the range `[0, num_bins)`, we want to count the number of occurrences of each integer value.

A basic CPU implementation would be:
```cpp
void histogram_cpu(const int* input, int* histogram, int N, int num_bins) {
    // Initialize histogram bins
    for (int bin = 0; bin < num_bins; bin++) {
        histogram[bin] = 0;
    }

    // Accumulate occurrences
    for (int i = 0; i < N; i++) {
        histogram[input[i]]++;
    }
}
```

Now, let's move this logic onto GPU device and iterate on a few optimizations.

## Iteration 1: Naive GPU with Atomics

As a starting point, we naively move the histogram logic above onto GPU, and assign one thread to process each element. Since multiple threads can access the same bin simultaneously, we need to use `atomicAdd`:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        const int bin = input[idx];
        atomicAdd(&histogram[bin], 1);
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;

    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

This runs for **28.67 ms**, at the 6.4th percentile.

The bottleneck is that this implementation's performance depends heavily on the input value distribution -- if many threads attempt to update the same bin, the `atomicAdd` would contend for the same global memory access heavily.

## Iteration 2: Thread Block Privatization

To reduce contention on our global histogram, below we allocate a private copy of the histogram for each thread block. Each block accumulates into its own histogram before merging its results into the final global histogram.

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32

__global__ void histogram_kernel(const int* input, int* histogram, int* private_histograms, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;

    // accumulate into private histogram instead
    if (idx < N) {
        const int bin = input[idx];
        atomicAdd(&private_histogram[bin], 1);
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;

    // allocate private copies of the histogram
    int* private_histograms;
    const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // note this needs to be address
    cudaMalloc(&private_histograms, private_histogram_bytes);
    cudaMemset(private_histograms, 0, private_histogram_bytes);

    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE>>>(
        input,
        histogram,
        private_histograms,
        N,
        num_bins
    );
}
```

</details>

This runs for **6.67 ms**, at the 30.7th percentile. Even though we still perform atomic operations on global memory, we have eliminated contention between thread blocks during the accumulation phase. 

## Iteration 3: Thread Block Privatization + Shared Memory

Since each private histogram is only accessed by threads in the same block, we can introduce speed-up by moving these private histograms to shared memory instead. Shared memory access will not only support faster atomic operations, but we can also avoid allocating and initializing the private histograms in shared memory:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();

    // accumulate into private histogram instead
    if (idx < N) {
        const int bin = input[idx];
        atomicAdd(&private_histogram[bin], 1);
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

This runs for **3.90 ms**, at the 40.5th percentile.

## Iteration 4: Thread Coarsening

We can follow our previous [matmul](https://jiajiunn.github.io/projects/mmgpuoptimization) and [transpose](https://jiajiunn.github.io/projects/transposegpuoptimization) optimization efforts, and introduce thread coarsening. 

Taking another page from [PMPP](https://books.google.com.my/books/about/Programming_Massively_Parallel_Processor.html?id=96-vswEACAAJ&source=kp_book_description&redir_esc=y), we can distribute our element processing among threads in two ways: contiguous vs interleaved partitioning. Below is an implementation using contiguous partitioning:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();

    // accumulate into private histogram instead
    // if (idx < N) {
    //     const int bin = input[idx];
    //     atomicAdd(&private_histogram[bin], 1);
    // }
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;
    for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
        const int processing_idx = start_idx + stride;
        if (processing_idx < N) {
             const int bin = input[processing_idx];
            atomicAdd(&private_histogram[bin], 1);
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

This runs for **0.80 ms**, at the 97th percentile.

Below is an implementation using interleaved partitioning:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    // not sure why but it is much faster when run before sync threads
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();

    // accumulate into private histogram instead
    // if (idx < N) {
    //     const int bin = input[idx];
    //     atomicAdd(&private_histogram[bin], 1);
    // }
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    // directly stride across ALL THREADS IN GRID (across thread blocks)
    for (int64_t cur_idx = idx; cur_idx < N; cur_idx += stride) {
        const int bin = input[cur_idx];
        atomicAdd(&private_histogram[bin], 1);
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

This runs for **0.83 ms**, at the 96th percentile. Interestingly, contiguous partitioning performs slightly better despite supposedly having less efficient memory coalescing. One possible explanation is that in the contiguous partitioning implementation, subsequent loads by the same warp can reuse the memory sectors fetched by earlier loads. In contrast, the grid-stride interleaved implementation jumps across a much larger memory region between iterations, which might have introduced additional loop-control and indexing overhead.

Therefore, we revert back to the previous contiguous memory implementation. With `#pragma unroll`, it now runs for **0.73 ms** at the 99.6th percentile:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();

    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;
    #pragma unroll
    for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
        const int processing_idx = start_idx + stride;
        if (processing_idx < N) {
             const int bin = input[processing_idx];
            atomicAdd(&private_histogram[bin], 1);
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use interleaved partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

## Iteration 5: Aggregation

Above, we have modified each thread to process multiple input elements. Following suggestions in [PMPP](https://books.google.com.my/books/about/Programming_Massively_Parallel_Processor.html?id=96-vswEACAAJ&source=kp_book_description&redir_esc=y), we can take this a step further by aggregating consecutive occurrences of the same bin in registers, in order to further minimize `atomicAdd` operations. 

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();

    // accumulate into private histogram instead
    // if (idx < N) {
    //     const int bin = input[idx];
    //     atomicAdd(&private_histogram[bin], 1);
    // }
    
    int prev_bin = -1;
    int accum = 0;
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    #pragma unroll
    const int start_idx = idx * THREAD_COARSENING_FACTOR;
    for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
        const int processing_idx = start_idx + stride;
        if (processing_idx < N) {
            const int bin = input[processing_idx];

            if (bin == prev_bin) {
                accum++;
            } else {
                // flush accumulator
                if (accum > 0) {
                    // note: should add prev bin
                    atomicAdd(&private_histogram[prev_bin], accum);
                }
                // reset accumulator
                prev_bin = bin;
                accum = 1; // need to be 1 since we just seen one
            }
        }
    }
    // remember to flush the final accumulator
    if (accum > 0) {
        atomicAdd(&private_histogram[prev_bin], accum);
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

This runs for **1.28 ms** at the 64.4th percentile. On the T4, shared memory atomics are quite fast, so likely the `atomicAdd` for every element is faster than trying to manage register-level accumulation overhead; for example, if neighboring input elements rarely belong to the same bin, we might end up performing almost the same number of atomic operations while introducing additional instructions. This optimization could be more beneficial for inputs with high spatial correlation, such as sorted data, or inputs heavily skewed towards a small number of bins.

As such, we will revert to the earlier implementation for our next iteration.

## Iteration 6: Vectorized Memory Loads

Inspired again by our earlier [matmul](https://jiajiunn.github.io/projects/mmgpuoptimization) and [transpose](https://jiajiunn.github.io/projects/transposegpuoptimization) optimizations, we can vectorize our memory loads such that instead of performing eight individual 32-bit loads, we can use two 128-bit `int4` loads, assuming the input pointer is appropriately aligned. 

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint> // for uintptr_t (reinterpret_cast)

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

// for vectorization
constexpr int VECTOR_SIZE = 4;
constexpr int VECTORS_PER_THREAD = THREAD_COARSENING_FACTOR / VECTOR_SIZE;
static_assert(THREAD_COARSENING_FACTOR % VECTOR_SIZE == 0);

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;

    // check if able to vectorize mem load
    const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    if (aligned && (start_idx + THREAD_COARSENING_FACTOR <= N)) {
        // load the whole vector with int4 load
        const int4* processing_vec = reinterpret_cast<const int4*>(input + start_idx);
        // get all 8 values
        #pragma unroll
        for (int vec_idx = 0; vec_idx < VECTORS_PER_THREAD; vec_idx++) {
            const int4 vec_values = processing_vec[vec_idx];
            atomicAdd(&private_histogram[vec_values.x], 1);
            atomicAdd(&private_histogram[vec_values.y], 1);
            atomicAdd(&private_histogram[vec_values.z], 1);
            atomicAdd(&private_histogram[vec_values.w], 1);
        }
    } else {
        // fallback
        #pragma unroll
        for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
            const int processing_idx = start_idx + stride;
            if (processing_idx < N) {
                const int bin = input[processing_idx];
                atomicAdd(&private_histogram[bin], 1);
            }
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

This similarly runs for **0.73 ms** at the 99.7th percentile. The lack of significant performance improvement suggests that global memory load instructions may no longer be our primary bottleneck; vectorization would only be beneficial if global memory load throughput or instruction issue bandwidth were limiting performance. 

## Iteration 7: Instruction-level Parallelism

Building on top of iteration 6, notice that in each thread, we load one `int4` vector and accumulate its values before proceeding to the next vector. Since these two vector loads are independent, we can explicitly issue both loads before performing any atomic operations, allowing the GPU to potentially overlap their latencies.

Here is an implementation with explicitly unrolled loops, assuming `THREAD_COARSENING_FACTOR == 8`:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint> // for uintptr_t (reinterpret_cast)

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

// for vectorization
constexpr int VECTOR_SIZE = 4;
constexpr int VECTORS_PER_THREAD = THREAD_COARSENING_FACTOR / VECTOR_SIZE;
static_assert(THREAD_COARSENING_FACTOR % VECTOR_SIZE == 0);

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;

    // check if able to vectorize mem load
    const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    if (aligned && (start_idx + THREAD_COARSENING_FACTOR <= N)) {
        // load the whole vector with int4 load
        const int4* processing_vec = reinterpret_cast<const int4*>(input + start_idx);

        // TODO: can wrap into a loop
        static_assert(THREAD_COARSENING_FACTOR == 8);
        
        // explicitly write two loads first (slow + parallel) before atomicAdds
        const int4 values0 = processing_vec[0];
        const int4 values1 = processing_vec[1];

        // accum vector 0
        atomicAdd(&private_histogram[values0.x], 1);
        atomicAdd(&private_histogram[values0.y], 1);
        atomicAdd(&private_histogram[values0.z], 1);
        atomicAdd(&private_histogram[values0.w], 1);

        // accum vector 1
        atomicAdd(&private_histogram[values1.x], 1);
        atomicAdd(&private_histogram[values1.y], 1);
        atomicAdd(&private_histogram[values1.z], 1);
        atomicAdd(&private_histogram[values1.w], 1);
    } else {
        // fallback
        #pragma unroll
        for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
            const int processing_idx = start_idx + stride;
            if (processing_idx < N) {
                const int bin = input[processing_idx];
                atomicAdd(&private_histogram[bin], 1);
            }
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

The following implementation now generalizes `THREAD_COARSENING_FACTOR`:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint> // for uintptr_t (reinterpret_cast)

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

// for vectorization
constexpr int VECTOR_SIZE = 4;
constexpr int VECTORS_PER_THREAD = THREAD_COARSENING_FACTOR / VECTOR_SIZE;
static_assert(THREAD_COARSENING_FACTOR % VECTOR_SIZE == 0);

// for readability, used to get next vector for each thread
constexpr int VECTOR_STRIDE = THREAD_BLOCK_SIZE;
constexpr int ELEMENT_STRIDE = THREAD_BLOCK_SIZE * VECTOR_SIZE;

__global__ void histogram_kernel(const int* __restrict__ input, int* __restrict__ histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();

    // NEW: we achieved interleaved partitioning by getting the range owned by each thread block
    const int block_start = blockIdx.x * ELEMENTS_PER_BLOCK;
    const int start_idx = block_start + tid * VECTOR_SIZE; // each thread loads VECTOR_SIZE

    // check if able to vectorize mem load
    const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    const bool within_bounds = (VECTORS_PER_THREAD - 1) * ELEMENT_STRIDE + VECTOR_SIZE + start_idx <= N;
    if (aligned && within_bounds) {
        // load the whole vector with int4 load
        const int4* processing_vec = reinterpret_cast<const int4*>(input + start_idx);

        // load vectors first (slow + parallel)
        int4 values[VECTORS_PER_THREAD];
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            values[v] = processing_vec[v * VECTOR_STRIDE];
        }

        // accum vectors
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            atomicAdd(&private_histogram[values[v].x], 1);
            atomicAdd(&private_histogram[values[v].y], 1);
            atomicAdd(&private_histogram[values[v].z], 1);
            atomicAdd(&private_histogram[values[v].w], 1);
        }
    } else {
        // fallback
        // first iterate over vectors assigned to this thread
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            const int vector_start = start_idx + v * ELEMENT_STRIDE;

            // next iterate over integers within each vector
            #pragma unroll
            for (int k = 0; k < VECTOR_SIZE; k++) {
                const int processing_idx = vector_start + k;
                if (processing_idx < N) {
                    const int bin = input[processing_idx];
                    atomicAdd(&private_histogram[bin], 1);
                }
            }
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

However, this implementation runs for **1.12 ms** at the 73.3rd percentile, performing worse on the LeetGPU benchmark. Even though these changes increase opportunities for instruction-level parallelism and memory coalescing, they also potentially increase register pressure. If the GPU already has sufficient active warps to hide global memory latency, or if shared memory `atomicAdd` throughput is the primary bottleneck, issuing additional loads in parallel may not provide much benefit.

## Iteration 8: Warp-Level Aggregation

For this iteration, to be completely frank, it is unlikely to speeed up performance -- we are just taking a step further from _Iteration 5_ (register-level aggregation), but now doing warp-level aggregation. As seen from our results in _Itearation 5_, we have already confirmed that shared memory atomics are sufficiently fast such that adding aggregation on lower levels will only worsen performance due to the overhead required. However, I primarily wanted to use this as an opportunity to explore using CUDA intrinsics for warp-level coordination operations :)

Below, we use several CUDA intrinsics such as `__match_any_sync()`, `__popc()`, and `__ffs()` to essentially perform atomic operations among threads in the same warp. For further detail, I annotated the implementation below:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint> // for uintptr_t (reinterpret_cast)

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 16;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

// for vectorization
constexpr int VECTOR_SIZE = 4;
constexpr int VECTORS_PER_THREAD = THREAD_COARSENING_FACTOR / VECTOR_SIZE;
static_assert(THREAD_COARSENING_FACTOR % VECTOR_SIZE == 0);

// for warp-level aggregation
constexpr int WARP_SIZE = 32;
constexpr uint32_t FULL_MASK = 0xffffffffu;

// helper func for aggregating atomic add within a warp using CUDA intrinsics
__device__ __forceinline__ void warp_atomic_add(int* private_histogram, int bin, uint32_t mask) {
    // find threads updating the same bin
    const uint32_t peer_mask = __match_any_sync(mask, bin);

    // count num threads with the same bin update
    const int count = __popc(peer_mask);

    // get a leader thread to perform the update
    // need -1 because it is 1-indexed
    const int leader = __ffs(peer_mask) - 1;
    const int cur_warp_lane_id = threadIdx.x % WARP_SIZE;
    if (cur_warp_lane_id == leader) {
        atomicAdd(&private_histogram[bin], count);
    }
}

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;

    // NOTE: cant use this anymore, because it is required that all participating lanes to execute warp intrinsics with the same mask
    // so start_idx must be the same for all threads in the same warp/block
    // const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    // if (aligned && (start_idx + THREAD_COARSENING_FACTOR <= N)) {

    // new decide if the full thread block is valid
    const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    const int block_start = blockIdx.x * ELEMENTS_PER_BLOCK;
    const bool block_within_range = block_start + ELEMENTS_PER_BLOCK <= N;
    if (aligned && block_within_range) {
        // load the whole vector with int4 load
        const int4* processing_vec = reinterpret_cast<const int4*>(input + start_idx);

        // load vectors first (slow + parallel)
        int4 values[VECTORS_PER_THREAD ];
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            values[v] = processing_vec[v];
        }

        // accum vectors
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            warp_atomic_add(private_histogram, values[v].x, FULL_MASK);
            warp_atomic_add(private_histogram, values[v].y, FULL_MASK);
            warp_atomic_add(private_histogram, values[v].z, FULL_MASK);
            warp_atomic_add(private_histogram, values[v].w, FULL_MASK);
        }
    } else {
        // fallback
        #pragma unroll
        for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
            const int processing_idx = start_idx + stride;
            const bool within_range = processing_idx < N;
            // filter invalid threads, return true/false bitmask, all threads need to reach this
            const uint32_t within_range_mask = __ballot_sync(FULL_MASK, within_range);
            if (within_range) {
                const int bin = input[processing_idx];
                warp_atomic_add(private_histogram, bin, within_range_mask);
            }
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        const int count = private_histogram[bin];
        if (count > 0) {
            atomicAdd(&histogram[bin], count);
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    // int* private_histograms;
    // const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    // cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        histogram,
        N,
        num_bins
    );
}
```

</details>

As expected, this runs much worse for **2.18 ms** at the 52.7th percentile. This implementation unfortunately also introduces too much warp-level communication and conditional execution for every group of input values; for inputs that allow threads within a warp to mostly update different bins, the number of atomic operations eliminated may not justify the additional overhead. However, this optimization would be considerably more beneficial for highly skewed inputs or histograms with a small number of bins, where multiple threads within a warp are more likely to update the same bin simultaneously.

We will again revert to the earlier implementation for our next iteration.

## Iteration 9: Two-step reduction kernel

So far, even though each thread block accumulates into its own private histogram in shared memory, all blocks still need to merge their results into the same global histogram using atomic operations.

To eliminate the global atomic operations, one idea is that we can separate our implementation into two kernels. The first kernel writes each block's partial histogram into a separate region of global memory, while the second kernel reduces these partial histograms along the block dimension to produce the final histogram. 

![Two-Step Diagram](/assets/histogram/two_step_diagram.png)

Here is an implementation with a naive reduction implementation:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint> // for uintptr_t (reinterpret_cast)

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

// for vectorization
constexpr int VECTOR_SIZE = 4;
constexpr int VECTORS_PER_THREAD = THREAD_COARSENING_FACTOR / VECTOR_SIZE;
static_assert(THREAD_COARSENING_FACTOR % VECTOR_SIZE == 0);

__global__ void histogram_kernel(const int* input, int* partial_histogram, int N, int num_bins) {
    // note: partial_histogram contains one partial histogram per thread block

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;

    // check if able to vectorize mem load
    const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    if (aligned && (start_idx + THREAD_COARSENING_FACTOR <= N)) {
        // load the whole vector with int4 load
        const int4* processing_vec = reinterpret_cast<const int4*>(input + start_idx);

        // static_assert(THREAD_COARSENING_FACTOR == 8);

        // load vectors first (slow + parallel)
        int4 values[VECTORS_PER_THREAD ];
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            values[v] = processing_vec[v];
        }

        // accum vectors
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            atomicAdd(&private_histogram[values[v].x], 1);
            atomicAdd(&private_histogram[values[v].y], 1);
            atomicAdd(&private_histogram[values[v].z], 1);
            atomicAdd(&private_histogram[values[v].w], 1);
        }
    } else {
        // fallback
        #pragma unroll
        for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
            const int processing_idx = start_idx + stride;
            if (processing_idx < N) {
                const int bin = input[processing_idx];
                atomicAdd(&private_histogram[bin], 1);
            }
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    // for (int bin = tid; bin < num_bins; bin += blockDim.x) {
    //     const int count = private_histogram[bin];
    //     if (count > 0) {
    //         atomicAdd(&histogram[bin], count);
    //     }
    // }

    // find where to write for this thread block
    int* cur_thread_block_histogram = partial_histogram + blockIdx.x * num_bins;
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        cur_thread_block_histogram[bin] = private_histogram[bin];
    }
}

__global__ void reduce_histogram_kernel(const int* partial_histograms, int* histogram, int num_blocks, int num_bins) {
    const int bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin < num_bins) {
        int count = 0;
        for (int b = 0; b < num_blocks; b++) {
            count += partial_histograms[bin + num_bins * b];
        }
        histogram[bin] = count;
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    int* private_histograms;
    const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        private_histograms, // now returns thread block x partial histograms
        N,
        num_bins
    );

    reduce_histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE>>>(
        private_histograms,
        histogram,
        num_thread_blocks,
        num_bins
    );

    // remember to free temp memory!!!
    cudaFree(private_histograms);
}
```

</details>

This runs for **3.65 ms** at the 41.7th percentile. It is rather slow since we are essentially using only one thread to reduce each bin, so if the number of bins is relatively small compared to the number of partial histograms, the second kernel's performance would be sub-optimal. Let's try to improve the second kernel's performance by introducing additional threads per partial histogram, and combining the partial sums at the end:

<details markdown="1" style="margin-bottom: 0.5rem;">
<summary class="code-toggle">Show code</summary>

```cpp
#include <cuda_runtime.h>
#include <cstdint> // for uintptr_t (reinterpret_cast)

constexpr int THREAD_BLOCK_SIZE = 256; // must be multiple of 32
constexpr int THREAD_COARSENING_FACTOR = 8;
constexpr int ELEMENTS_PER_BLOCK = THREAD_BLOCK_SIZE * THREAD_COARSENING_FACTOR;

// for vectorization
constexpr int VECTOR_SIZE = 4;
constexpr int VECTORS_PER_THREAD = THREAD_COARSENING_FACTOR / VECTOR_SIZE;
static_assert(THREAD_COARSENING_FACTOR % VECTOR_SIZE == 0);

// for second kernel
constexpr int REDUCTION_BINS = 8;
constexpr int REDUCTION_ROWS = 32;

__global__ void histogram_kernel(const int* input, int* partial_histogram, int N, int num_bins) {
    // note: partial_histogram contains one partial histogram per thread block

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    // find private histogram
    // int* private_histogram = private_histograms + (size_t)blockIdx.x * num_bins;
    // need to use extern because size (num_bins) is a runtime arg
    extern __shared__ int private_histogram[];
    // init memory same as accum
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        private_histogram[bin] = 0;
    }

    // remember to sync threads
    __syncthreads();
    
    // for accumulation, each thread accumulates THREAD_COARSENING_FACTOR hist values
    const int start_idx = idx * THREAD_COARSENING_FACTOR;

    // check if able to vectorize mem load
    const bool aligned = reinterpret_cast<std::uintptr_t>(input) % 16 == 0;
    if (aligned && (start_idx + THREAD_COARSENING_FACTOR <= N)) {
        // load the whole vector with int4 load
        const int4* processing_vec = reinterpret_cast<const int4*>(input + start_idx);

        // static_assert(THREAD_COARSENING_FACTOR == 8);

        // load vectors first (slow + parallel)
        int4 values[VECTORS_PER_THREAD ];
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            values[v] = processing_vec[v];
        }

        // accum vectors
        #pragma unroll
        for (int v = 0; v < VECTORS_PER_THREAD; v++) {
            atomicAdd(&private_histogram[values[v].x], 1);
            atomicAdd(&private_histogram[values[v].y], 1);
            atomicAdd(&private_histogram[values[v].z], 1);
            atomicAdd(&private_histogram[values[v].w], 1);
        }
    } else {
        // fallback
        #pragma unroll
        for (int stride = 0; stride < THREAD_COARSENING_FACTOR; ++stride) {
            const int processing_idx = start_idx + stride;
            if (processing_idx < N) {
                const int bin = input[processing_idx];
                atomicAdd(&private_histogram[bin], 1);
            }
        }
    }

    // remember to sync threads
    __syncthreads();

    // update global histogram with private histogram (this block should only access its own private histogram)
    // use contiguous partitioning
    // for (int bin = tid; bin < num_bins; bin += blockDim.x) {
    //     const int count = private_histogram[bin];
    //     if (count > 0) {
    //         atomicAdd(&histogram[bin], count);
    //     }
    // }

    // find where to write for this thread block
    int* cur_thread_block_histogram = partial_histogram + blockIdx.x * num_bins;
    for (int bin = tid; bin < num_bins; bin += blockDim.x) {
        cur_thread_block_histogram[bin] = private_histogram[bin];
    }
}

__global__ void reduce_histogram_kernel(const int* partial_histograms, int* histogram, int num_blocks, int num_bins) {
    const int tx = threadIdx.x; // which bin to process
    const int ty = threadIdx.y; // which subset of partial_histograms to process

    const int bin = blockIdx.x * REDUCTION_BINS + threadIdx.x;

    __shared__ int partial_sums[REDUCTION_ROWS][REDUCTION_BINS];

    // step 1: accumulate partial sums for each bin
    int count = 0;
    if (bin < num_bins) {
        // #pragma unroll
        for (int b = ty; b < num_blocks; b += REDUCTION_ROWS) {
            count += partial_histograms[bin + num_bins * b];
        }
    }
    partial_sums[ty][tx] = count;

    // remember to sync threads
    __syncthreads();

    // step 2: combine partial sums with a leader thread
    if (ty == 0 && bin < num_bins) {
        int total = 0;
        #pragma unroll
        for (int y = 0; y < REDUCTION_ROWS; y++) {
            total += partial_sums[y][tx];
        }
        histogram[bin] = total;
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // zero out counts
    // cudaMemset(histogram, 0, num_bins * sizeof(int));

    // const int num_thread_blocks = (N - 1) / THREAD_BLOCK_SIZE + 1;
    const int num_thread_blocks = (N - 1) / ELEMENTS_PER_BLOCK + 1;

    // allocate private copies of the histogram
    int* private_histograms;
    const size_t private_histogram_bytes = (size_t)num_thread_blocks * num_bins * sizeof(int);
    cudaMalloc(&private_histograms, private_histogram_bytes);
    // cudaMemset(private_histograms, 0, private_histogram_bytes);

    // sharedMemBytes within each thread block
    const size_t shared_mem_bytes = num_bins * sizeof(int);

    // note: accepts 4 params, 2 optional: kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
    histogram_kernel<<<num_thread_blocks, THREAD_BLOCK_SIZE, shared_mem_bytes>>>(
        input,
        private_histograms, // now returns thread block x partial histograms
        N,
        num_bins
    );

    // bin * rows
    dim3 reduction_threads(REDUCTION_BINS, REDUCTION_ROWS);
    const int reduction_thread_blocks = (num_bins - 1) / REDUCTION_BINS + 1; // round up reduction bins


    reduce_histogram_kernel<<<reduction_thread_blocks, reduction_threads>>>(
        private_histograms,
        histogram,
        num_thread_blocks,
        num_bins
    );

    // remember to free temp memory!!!
    cudaFree(private_histograms);
}
```
</details>

This still runs for **2.46 ms** at the 49.2nd percentile, which is slower than our earlier implementations. Unfortunately for this approach, we have effectively traded global atomic operations for additional global memory reads and writes, temporary memory allocation, and an additional kernel launch. This approach would only be more beneficial when global atomic contention is a significant bottleneck, particularly if we can limit the number of partial histograms by having each thread block process more input elements + reuse the allocated temporary memory across kernel invocations.

## Final Thoughts & Next Steps

![Results](/assets/histogram/results.png)

I personally thought this whole exercise was quite fun -- unlike earlier [matmul](https://jiajiunn.github.io/projects/mmgpuoptimization) and [transpose](https://jiajiunn.github.io/projects/transposegpuoptimization) optimizations, the effectiveness of an optimization heavily depends on the characteristic of the input data (in this case, the LeetGPU benchmark input). Even though we tried a lot of interesting concepts in this article, at the end, thread block privatization, shared memory, and thread coarsening already account for most of our performance gains. There are still a few optimizations that I would like to try in the future, including:

* Warp-level privatization: a combination of _Iteration 2_ and _Iteration 8_, where we maintain separate shared memory histograms for individual warps. This will reduce inter-warp atomic contention at the expense of more shared memory usage and reduction overhead.
* Reduce shared memory bank conflict: I didn't really go into too much detail in this article, but the shared memory histograms above could receive high memory bank conflict if the many threads attempt to access similar shared memory addresses due to repeating input values. Thus, the above implementations could likely benefit from alternative histogram memory layouts, in order to reduce bank conflicts during shared memory atomic operations.

But these will wait for another day, in another future post.