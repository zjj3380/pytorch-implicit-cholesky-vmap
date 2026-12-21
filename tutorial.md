# Differentiating Through Nonlinear Equilibrium Layers in PyTorch: Why I Replaced Unrolled Backprop with `torch.func.vmap` + Cached Cholesky

When a PyTorch module contains an inner optimization or equilibrium solve,

$$x^{\ast}(\theta) = \arg\min_x \Psi(x, \theta),$$

the fastest prototype is almost always unrolled backpropagation: run $T$ steps of gradient descent inside a `for` loop and let autograd trace straight through the loop.

That works fine on well-conditioned toy layers. As soon as the system becomes stiff — elastic meshes, penalty-enforced boundary constraints, or coupled physics — unrolling breaks down on two fronts at once. Memory grows linearly as $O(T)$ with solver depth, and the truncated gradients lose most of their accuracy. In the benchmark below on an NVIDIA RTX 5060 Ti, **even when initialized at the exact equilibrium and paired with the exact diagonal Jacobi preconditioner plus momentum, 45 unrolled steps still had 90.0% relative gradient error** against `float64` finite differences.

Switching to implicit differentiation fixed both issues without writing a single line of C++ or CUDA. Using nested `torch.func.vmap(hessian)` to assemble exact batched Hessians, `torch.linalg.cholesky_ex` for damped Newton solves, and a 25-line custom `torch.autograd.Function` that caches the forward Cholesky factor $L^{\ast}$, the 16-sample backward pass dropped to **2.26 ms** with **0.002% gradient error**.

Below is the full implementation, head-to-head benchmarks against Matrix-Free Conjugate Gradient (CG) and Unrolled BP, and the exact DOF scaling point where dense Cholesky stops paying off.

---

## 1. Implicit Differentiation and Reusing the Forward Factor $L^{\ast}$

At convergence, the equilibrium state $x^{\ast}(\theta)$ satisfies the first-order optimality condition:

$$g(x^{\ast}(\theta), \theta) \equiv \nabla_x \Psi(x^{\ast}, \theta) = 0$$

Differentiating both sides with respect to $\theta$ via the Implicit Function Theorem gives:

$$H \frac{\mathrm{d}x^{\ast}}{\mathrm{d}\theta} = -\frac{\partial g}{\partial \theta}, \qquad H = \frac{\partial g}{\partial x} = \nabla_{xx}^2 \Psi(x^{\ast}, \theta)$$

Inside `backward`, we receive the upstream gradient $v = \frac{\partial \mathcal{L}}{\partial x^{\ast}}$. Instead of materializing the full Jacobian $\frac{\mathrm{d}x^{\ast}}{\mathrm{d}\theta}$, we run two steps:

1. Solve the linear adjoint system $H \lambda = v$ for $\lambda$.
2. Compute one standard vector-Jacobian product (VJP):

$$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\theta} = -\lambda^\top \frac{\partial g(x^{\ast}, \theta)}{\partial \theta}$$

Here is the practical shortcut: if your forward pass already uses a Cholesky–Newton solver to find $x^{\ast}$, you already paid for the $O(B \cdot D^3)$ factorization $H = L^{\ast} (L^{\ast})^\top$ at equilibrium. Saving `L_star` in `ctx.save_for_backward` turns the adjoint solve into a single batched triangular solve (`torch.cholesky_solve`) in $O(B \cdot D^2)$ time — no iterative CG loop and no truncation drift.

---

## 2. Benchmark Setup: 2D Planar Neo-Hookean Membrane

To test stiff conditioning cleanly in pure PyTorch, I built a 2D plane-stress Neo-Hookean membrane on the unit square $[0, 1]^2$:

- Discretized on an $N \times N$ triangular mesh (default $15 \times 15$: $V = 225$ vertices, $D = 450$ DOFs, 392 triangles).
- Left boundary ($x = 0$) anchored with a stiff penalty $k_{\text{pin}} = 400$, raising the Hessian condition number realistically.
- Batched across $B = 16$ simultaneous tension, shear, cantilever bending, and interior indentation load cases.
- Parameterized by $\eta \in \mathbb{R}^{25}$ (a $5 \times 5$ Gaussian RBF grid interpolated onto triangles to define spatially varying log-Young's modulus $\log(E_f / E_0)$).

---

## 3. Core Implementation in Pure PyTorch

### 3.1 Batched Exact Hessian Assembly with `torch.func.vmap(hessian)`

Hand-deriving $6 \times 6$ local element Hessians for nonlinear continuum energies is slow and easy to get wrong by a sign. With `torch.func`, you only write the 12-line scalar energy for a single triangle, then wrap `hessian` inside two `vmap` calls (over triangles, then over the batch) and scatter-add into `[B, 2V, 2V]`:

```python
import torch
from torch.func import hessian, vmap

def _single_tri_energy(x_tri_flat, dm_inv, area, youngs_e, nu: float):
    """Polyconvex 2D plane-stress Neo-Hookean energy for one triangle (6 DOFs)."""
    p = x_tri_flat.view(3, 2)
    ds = torch.stack([p[1] - p[0], p[2] - p[0]], dim=-1)  # [2, 2]
    F = ds @ dm_inv
    I1 = (F * F).sum()
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    log_J = torch.log(torch.clamp(J, min=1e-4))

    mu = youngs_e / (2.0 * (1.0 + nu))
    lam = youngs_e * nu / (1.0 - nu * nu)
    return area * (0.5 * mu * (I1 - 2.0) - mu * log_J + 0.5 * lam * (log_J * log_J))

per_tri_hess = hessian(lambda x_t, dm_i, a, e: _single_tri_energy(x_t, dm_i, a, e, nu), argnums=0)
batch_tri_hess = vmap(vmap(per_tri_hess, in_dims=(0, 0, 0, 0)), in_dims=(0, None, None, None))

def assemble_global_hessian_vmap(x, eta, mesh, tri_hess_fn):
    B, D = x.shape[0], mesh.num_dofs
    E_tri = compute_triangle_youngs(eta, mesh)                      # [F]
    x_tri = x[:, mesh.tris, :].reshape(B, mesh.num_tris, 6)         # [B, F, 6]
    H_elem = tri_hess_fn(x_tri, mesh.dm_inv, mesh.areas, E_tri)     # [B, F, 6, 6]

    H_flat = torch.zeros(B, D * D, device=x.device, dtype=x.dtype)
    H_flat.scatter_add_(1, mesh.hess_flat_idx.unsqueeze(0).expand(B, -1), H_elem.reshape(B, -1))
    H = H_flat.view(B, D, D)

    diag_idx = torch.arange(D, device=x.device)
    H[:, diag_idx, diag_idx] += (mesh.k_pin * mesh.pin_mask.repeat_interleave(2)).unsqueeze(0)
    return H
```

Checking `H @ v` against PyTorch's `autograd.grad` Hessian-vector product gives a relative error of **`7.62e-08`** — right at `float32` machine precision.

### 3.2 Per-Sample LM Damping via `torch.linalg.cholesky_ex`

Never call plain `torch.linalg.cholesky` inside a batched nonlinear Newton loop. If even one sample out of 16 becomes transiently indefinite under large strain, it throws a `RuntimeError` and aborts the entire batch.

`torch.linalg.cholesky_ex` returns `(L, info)` without raising. You can selectively damp only the samples with `info > 0` using `torch.where`, then guard the backtracking Armijo line search against inverted triangles ($\min_f \det(F_f) \ge 0.05$):

```python
for _ in range(8):
    L_try, info = torch.linalg.cholesky_ex(H + lm_reg.view(B, 1, 1) * eye)
    bad = info > 0
    if not bool(bad.any()):
        L = L_try
        break
    lm_reg = torch.where(bad, (lm_reg * 10.0).clamp(max=1e4), lm_reg)

dx = -torch.cholesky_solve(g.reshape(B, D, 1), L).view(B, mesh.num_verts, 2)
```

### 3.3 The 25-Line Custom `torch.autograd.Function`

Forward runs completely under `@torch.no_grad()`, storing only `x_star` and `L_star`:

```python
class CachedCholeskyEquilibriumFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eta, f_ext, x_init, mesh, max_iters, tol, tri_hess_fn):
        x_star, L_star, _, _ = solve_equilibrium_cholesky_newton(
            eta, f_ext, mesh, x_init=x_init, max_iters=max_iters, tol=tol, tri_hess_fn=tri_hess_fn
        )
        ctx.mesh = mesh
        ctx.save_for_backward(eta.detach(), f_ext.detach(), x_star, L_star)
        return x_star

    @staticmethod
    def backward(ctx, grad_x_star):
        eta, f_ext, x_star, L_star = ctx.saved_tensors
        mesh = ctx.mesh
        B, D = x_star.shape[0], mesh.num_dofs

        # Reuse cached Cholesky factor L* to solve H * lam = dL/dx* (~2.26 ms)
        lam = torch.cholesky_solve(grad_x_star.reshape(B, D, 1), L_star).view(B, mesh.num_verts, 2)

        # Implicit Function Theorem VJP: dL/d(eta) = -sum_b lam_b^T * (dg_b / d(eta))
        with torch.enable_grad():
            eta_req = eta.detach().requires_grad_(True)
            g = compute_gradient_analytic(x_star, eta_req, f_ext, mesh)
            (grad_eta,) = torch.autograd.grad(
                outputs=g, inputs=(eta_req,), grad_outputs=-lam, create_graph=False
            )
        return grad_eta, None, None, None, None, None, None
```

---

## 4. GPU Benchmarks (PyTorch 2.11.0 + CUDA 12.8, RTX 5060 Ti 16 GB)

All timings are synchronized `torch.cuda.Event` medians after warmup; peak VRAM measures `torch.cuda.max_memory_allocated` above baseline; reference gradients come from `float64` central finite differences converged to $10^{-11}$.

To keep the baseline fair, `UnrolledBP` is given the exact inverse Hessian diagonal as a Jacobi preconditioner, momentum `0.82`, and starts directly at the converged equilibrium $x^{\ast}$ (fixed-point unrolling).

### Experiment 1: Single-Step Gradient Accuracy, Latency & VRAM (`15x15`, 450 DOFs, $B=16$)

| Method | Rel. Grad Error vs. `float64` FD (↓) | Cosine Sim. (↑) | Fwd+Bwd (ms ↓) | Bwd Only (ms ↓) | Peak VRAM Delta (MB ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CholeskyAdjoint (Warm, N=2)** | **0.002%** | **1.0000** | **50.34** | **2.26** | 75.05 |
| **CholeskyAdjoint (Cold, N=5)** | **0.009%** | **1.0000** | 110.66 | **2.26** | 75.05 |
| MatrixFreeCG (15 iters, Bwd) | 26.236% | 0.9869 | 27.16* | 26.91 | **1.76** |
| MatrixFreeCG (35 iters, Bwd) | 11.899% | 0.9962 | 59.23* | 58.98 | **1.76** |
| MatrixFreeCG (60 iters, Bwd) | 1.945% | 0.9999 | 98.06* | 97.88 | **1.76** |
| UnrolledBP (10 steps) | 98.422% | 0.7684 | 25.19 | 16.11 | 5.59 |
| UnrolledBP (25 steps) | 94.742% | 0.9002 | 62.25 | 40.32 | 13.26 |
| UnrolledBP (45 steps) | 90.004% | 0.9511 | 113.73 | 73.88 | 23.48 |

_Note: MatrixFreeCG isolates pure matrix-free backward differentiation given a pre-converged state $x^{\ast}$._

![Gradient Accuracy vs Latency](results/fig1_grad_vs_latency.png)

Warm-started Cholesky finishes forward and backward in **50.34 ms** (**2.26 ms** backward) at **0.002%** relative error. Meanwhile, 45-step preconditioned Unrolled BP takes **113.73 ms** — over 2.2x slower — while still sitting at **90.0%** gradient error and scaling VRAM linearly (`5.59 -> 13.26 -> 23.48 MB`). Matrix-Free CG keeps memory minimal (`1.76 MB`), but 60 HVP iterations take **97.88 ms** (43x slower backward) and still leave `1.95%` error.

### Experiment 2: End-to-End 2D Stiffness Field Inversion (60 Adam Steps)

Next, I inverted a heterogeneous elastic sheet (triangle relative Young's modulus $E / E_0$ spanning `0.613` in the soft bottom-right corner to `1.687` in the stiff top-left corner after RBF interpolation) from 16 noisy equilibrium observations ($\sigma = 0.0005$):

| Optimizer Driver | Final Disp. RMSE (↓) | Stiffness Pearson $r$ (↑) | Rel. Modulus MAE (↓) | Total Time (s ↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Cached Cholesky Adjoint** | **0.00135** | **0.9932** | **2.77%** | **2.35 s** |
| Matrix-Free CG (15 iters) | 0.00038 | 0.9991 | 0.96% | 3.87 s |
| Unrolled BP (25 steps, end-to-end) | 0.00565 | 0.9890 | 8.62% | 11.33 s |

![Inverse Elasticity Recovery](results/fig2_stiffness_inversion.png)

Cached Cholesky finishes all 60 steps in **2.35 s** — **4.82x faster** than end-to-end 25-step Unrolled BP (`11.33 s`) with **4.2x lower displacement RMSE** and **3.1x lower modulus MAE**. Interestingly, CG-15 (though 65% slower) lands at a slightly lower final RMSE (`0.00038`) because 15 CG steps mildly under-relax noisy high-frequency modes under Adam. Either way, implicit differentiation clearly outperforms truncated unrolling.

### Experiment 3: DOF Scaling Trade-Off ($B = 16$)

Dense Cholesky caches $O(B \cdot D^2)$ floats and factorizes in $O(B \cdot D^3)$ flops, so it eventually hits a wall. Sweeping $11 \times 11$ (242 DOFs) up to $27 \times 27$ (1,458 DOFs) maps out the exact crossover:

| Grid (DOFs) | Cholesky Fwd+Bwd (ms) | Cholesky Bwd Only (ms) | Cholesky VRAM (MB) | CG-35 Bwd Only (ms) | CG-35 VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `11x11` (242) | **52.9** | **2.2** | 21.9 | 58.6 | 0.9 |
| `15x15` (450) | **54.1** | **2.2** | 75.0 | 62.5 | 1.8 |
| `19x19` (722) | **58.6** | **2.9** | 194.2 | 61.1 | 2.9 |
| `23x23` (1058) | 81.5 | **3.8** | 414.5 | 57.4 | 4.3 |
| `27x27` (1458) | 141.9 | **5.1** | 788.5 | 57.1 | 6.0 |

![Mesh Scaling Trade-off](results/fig3_mesh_scaling.png)

- **$\le 800$ DOFs**: Dense batched Cholesky's entire forward + backward pass beats Matrix-Free CG's backward pass alone, while using under 200 MB.
- **$800\text{–}1,500$ DOFs**: Backward stays under 5.1 ms, though forward factorization and cache memory rise toward ~788 MB.
- **$> 2,000$ DOFs**: Switch to sparse GPU Cholesky (`cuDSS` / `CHOLMOD`) or preconditioned Matrix-Free CG.

---

## Reproducing Locally

Everything in this post runs from [`implicit_fem_2d.py`](implicit_fem_2d.py) and [`benchmark.py`](benchmark.py) with only `torch`, `numpy`, and `matplotlib`:

```bash
git clone https://github.com/zjj3380/pytorch-implicit-cholesky-vmap.git
cd pytorch-implicit-cholesky-vmap
pip install -r requirements.txt
python benchmark.py
```

For the three subtle `float32` and Adam debugging pitfalls I ran into while building this benchmark, see [`debugging_notes.md`](debugging_notes.md).
