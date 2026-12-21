# Batched Cached-Cholesky Implicit Differentiation in Pure PyTorch (`torch.func.vmap` + `cholesky_ex`)

A self-contained, zero-C++-extension PyTorch benchmark and reference implementation showing how to differentiate through batched nonlinear equilibrium / optimization layers on GPU with **0.002% gradient error** and **2.26 ms backward latency**, compared against **Matrix-Free CG** and **Truncated Unrolled Backpropagation**.

## Why This Repo Exists

When embedding a nonlinear solver (physics equilibrium, optimal control, bilevel optimization, or DEQ fixed points) inside a PyTorch training loop, standard **unrolled backpropagation** suffers from two compounding failures on stiff / ill-conditioned problems:
1. **Severe truncation bias**: Even when initialized *at* the exact equilibrium and equipped with exact diagonal Jacobi preconditioning + momentum, differentiating through 10–45 unrolled first-order steps still exhibits **90.0%–98.4% relative gradient error** against high-precision finite differences.
2. **Linear memory growth**: Storing $T$ solver iterations inflates autograd graph memory linearly ($O(T)$).

By contrast, solving equilibrium under `torch.no_grad()` via batched GPU Cholesky–Newton (with exact element Hessians assembled via `torch.func.vmap(torch.func.hessian(...))`) and **reusing the cached Cholesky factor $L^*$** inside a custom `torch.autograd.Function` yields:
- **$O(1)$ solver-depth memory** (no iteration graph stored),
- **Exact implicit gradients** matching `float64` central finite differences to **0.002%**,
- **~2.3 ms backward pass** for a 16-sample batch ($450$ DOFs per sample), **11.9x–43.3x faster backward** than Matrix-Free CG.

## Verified GPU Benchmark (PyTorch 2.11.0 + CUDA 12.8, NVIDIA RTX 5060 Ti 16 GB)

### 1. Gradient Accuracy, Latency & Peak VRAM (`15x15` 2D Neo-Hookean Mesh, 450 DOFs, Batch $B=16$)

- `vmap` global Hessian vs. `torch.autograd` HVP relative error: **`7.62e-08`** (`float32` machine precision)

| Method | Rel. Grad Error vs. `float64` FD | Cosine Sim. | Fwd+Bwd (ms) | Bwd Only (ms) | Peak VRAM Delta (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CholeskyAdjoint (Warm, N=2)** | **0.002%** | **1.0000** | **50.34** | **2.26** | 75.05 |
| **CholeskyAdjoint (Cold, N=5)** | **0.009%** | **1.0000** | 110.66 | **2.26** | 75.05 |
| MatrixFreeCG (15 iters, Bwd) | 26.236% | 0.9869 | 27.16* | 26.91 | **1.76** |
| MatrixFreeCG (35 iters, Bwd) | 11.899% | 0.9962 | 59.23* | 58.98 | **1.76** |
| MatrixFreeCG (60 iters, Bwd) | 1.945% | 0.9999 | 98.06* | 97.88 | **1.76** |
| UnrolledBP (10 steps) | 98.422% | 0.7684 | 25.19 | 16.11 | 5.59 |
| UnrolledBP (25 steps) | 94.742% | 0.9002 | 62.25 | 40.32 | 13.26 |
| UnrolledBP (45 steps) | 90.004% | 0.9511 | 113.73 | 73.88 | 23.48 |

*\*MatrixFreeCG rows time backward adjoint differentiation given a converged equilibrium state $x^*$ to isolate matrix-free memory/latency.*

![Gradient Accuracy vs Latency](results/fig1_grad_vs_latency.png)

### 2. End-to-End Inverse Elasticity Recovery (60 Adam Steps, 16 Deformed States)

Recovering a spatially heterogeneous Young's modulus field (stiff top-left inclusion + soft bottom-right region) from noisy equilibrium displacements:

| Method | Final Disp. RMSE | Stiffness Pearson $r$ | Rel. Modulus MAE | Total Wall Time |
| :--- | :---: | :---: | :---: | :---: |
| **Cached Cholesky Adjoint** | **0.00135** | **0.9932** | **2.77%** | **2.35 s** |
| Matrix-Free CG (15 iters) | 0.00038 | 0.9991 | 0.96% | 3.87 s |
| Unrolled BP (25 steps) | 0.00565 | 0.9890 | 8.62% | 11.33 s |

![Inverse Elasticity Recovery](results/fig2_stiffness_inversion.png)

### 3. Mesh DOF Scaling Trade-Off ($B=16$)

Dense batched Cholesky dominates medium-scale systems (up to ~1,000–1,500 DOFs per instance, delivering 2.2–5.1 ms exact backward). Beyond that, dense $O(B \cdot \text{DOF}^2)$ cache memory grows rapidly and Matrix-Free CG or sparse GPU Cholesky (`cuDSS`) should take over.

![Mesh Scaling Trade-off](results/fig3_mesh_scaling.png)

## Quick Start

```bash
pip install -r requirements.txt
python benchmark.py
```

All structured metrics and high-resolution plots are written to `results/`.

## License

MIT
