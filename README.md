# CUDA Neural Network Inference

Compares CPU and GPU inference times for a simple neural network using CUDA. The goal is to study how GPU parallelism can improve the inference phase when processing large datasets.

![C++](https://img.shields.io/badge/C%2B%2B-language-00599C) ![CUDA](https://img.shields.io/badge/CUDA-GPU_computing-76B900) ![Neural Network](https://img.shields.io/badge/Neural_Network-inference-E67E22)

![GPU inference speedup](img/speedup.svg)

## Overview

This project implements a simple neural network classifier and compares its inference performance on CPU and GPU.

The problem consists of predicting whether a student will pass a subject based on two input values: attendance hours and hours dedicated to a final project. The goal is not to build a realistic predictive model, but to use a small neural network as a case study for GPU parallelization.

The neural network follows a `2-8-1` architecture:

* 2 input neurons.
* 8 hidden neurons.
* 1 output neuron.

The two input values are normalized before being processed by the network. The hidden layer uses the ReLU activation function, while the output layer uses the sigmoid function to produce a value between `0` and `1`.

The training phase is performed on the CPU using a basic backpropagation implementation. Once the network has been trained, the inference phase is executed both sequentially on the CPU and in parallel on the GPU.

The inference stage is a good candidate for CUDA parallelization because each sample can be processed independently. The prediction for one student does not depend on the prediction for any other student, so each sample can be assigned to a different GPU thread.

This project also measures and compares:

* CPU inference time.
* Total GPU inference time, including memory transfers.
* GPU kernel execution time.
* CPU and GPU accuracy.
* GPU memory usage.

The results are used to analyze when GPU execution becomes worthwhile and how the cost of memory transfers affects the total execution time.

## Implementation

- **CPU inference:** sequential forward passes over the inference dataset ([cpu_inference.cpp](src/cpu_inference.cpp)).
- **GPU inference:** one CUDA thread per sample, with 256 threads per block ([cuda_inference.cu](src/cuda_inference.cu)).
- **Memory management:** trained parameters are stored in CUDA constant memory; input and output buffers reside in device global memory.
- **Benchmarking:** `std::chrono` measures CPU and total GPU inference time, while CUDA events measure kernel execution separately ([test.cpp](test.cpp)).

The same trained network and inference dataset are used for both implementations. The benchmark reports classification accuracy against synthetic labels and estimated GPU memory requirements.

## Quick start

Requirements: NVIDIA CUDA-capable GPU, compatible NVIDIA driver, CUDA Toolkit (`nvcc`). Also C++ compiler, Make, Bash and gnuplot.

To download and compile the project:

```bash
git clone https://github.com/PVelascoSantana/cuda-neural-inference.git
cd cuda-neural-inference
make
```

The makefile is configured to do a bunch of things:

```bash
make              # Compile the project
make run          # Compile and run the benchmark script
make plots        # Generate performance graphs using gnuplot
make experiment   # Run benchmarks and generate graphs
make clean        # Remove the compiled executable
make clean-results # Remove generated data and graph files
make clean-all    # Remove executable, data files and graph files
```

Benchmark data are saved to `data/results.dat` and plots to `graph/`.

## Testing and benchmark

![CPU and GPU inference times](img/inference-times.svg)

These results were obtained using the following hardware:

- CPU: Intel Core i7-9700F
- GPU: NVIDIA GeForce RTX 2080 Ti

The following table shows a summary of the benchmark results. Only some representative dataset sizes are included to keep the table readable.

| Samples | CPU time (ms) | GPU total time (ms) | GPU kernel time (ms) | Total GPU speedup | Kernel speedup | Accuracy | GPU memory (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.009 | 75.379 | 0.023 | 0.0001x | 0.39x | 94.00% | 0.001 |
| 10,000 | 0.775 | 74.926 | 0.023 | 0.01x | 33.48x | 92.07% | 0.115 |
| 1,000,000 | 84.102 | 67.056 | 0.043 | 1.25x | 1942.51x | 91.83% | 11.444 |
| 10,000,000 | 812.631 | 87.003 | 0.233 | 9.34x | 3489.25x | 91.87% | 114.441 |
| 50,000,000 | 4084.100 | 188.194 | 1.096 | 21.70x | 3725.74x | 91.90% | 572.205 |
| 100,000,000 | 8432.720 | 276.044 | 2.174 | 30.55x | 3878.75x | 91.89% | 1144.410 |
| 200,000,000 | 16507.000 | 483.276 | 4.329 | 34.16x | 3813.13x | 91.90% | 2288.820 |

Speedup is calculated as:

```text
Speedup = CPU time / GPU time
```

## References used

- [Neural network implementation from scratch](https://www.geeksforgeeks.org/machine-learning/ml-neural-network-implementation-in-c-from-scratch/)
- [CUDA constant memory — NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/constant-use/4117/2)
- [CUDA device and constant qualifiers](https://stackoverflow.com/questions/7961792/device-constant-const)
- [C++ random number generation](https://cplusplus.com/reference/random/)
- [C++ chrono](https://en.cppreference.com/cpp/chrono) and [chrono functions](https://learn.microsoft.com/es-es/cpp/standard-library/chrono-functions?view=msvc-170)
- [C++ exponential function](https://en.cppreference.com/cpp/numeric/math/exp)