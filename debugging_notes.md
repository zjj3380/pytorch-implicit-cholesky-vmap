# Why Unrolled Backprop Fails Silently Under Adam (And Two `float32` Traps in PyTorch Newton Solvers)

While benchmarking implicit differentiation against unrolled backpropagation on a stiff 2D Neo-Hookean equilibrium layer in PyTorch ([`pytorch-implicit-cholesky-vmap`](https://github.com/zjj3380/pytorch-implicit-cholesky-vmap)), I ran into three failures that don't show up in textbook derivations — and two of them cost me hours before printing the right diagnostics.

If you embed iterative solvers inside PyTorch training loops (differentiable physics, Deep Equilibrium Models, or bilevel optimization), these three patterns are worth checking before trusting your gradients.

---

## 1. Why Adam Makes 95%-Wrong Unrolled Gradients Look "Mostly Fine"

When I ran the finite-difference gradient check on 25-step Jacobi-preconditioned Unrolled BP (`15x15` mesh, 450 DOFs, $B = 16$), the numbers looked contradictory at first glance:

- **Relative L2 gradient error vs. `float64` FD**: **`94.74%`**
- **Cosine similarity vs. `float64` FD**: **`0.9002`**

How can a gradient be off by 95% in L2 norm while still pointing roughly in the right direction?

Because truncated unrolling attenuates the *magnitude* of low-frequency (stiffly coupled) gradient modes by more than an order of magnitude long before the direction completely collapses. If your outer optimizer is **Adam**, each coordinate gets divided by its running RMS gradient magnitude (`v_t.sqrt()`). Adam silently rescales a 15x-shrunk gradient right back up to the configured learning rate — masking severe truncation bias on simple inverse tasks.

That illusion breaks down quickly in two real situations:
1. Once you run true end-to-end unrolling (without an exact forward solver feeding `x*` into the unrolled loop), forward non-convergence compounds with directional drift — in my 60-step stiffness inversion benchmark, 25-step Unrolled BP ran **4.8x slower** (`11.33 s` vs. `2.35 s`) and ended with **4.2x worse RMSE** (`0.00565` vs. `0.00135`).
2. If you swap Adam for **SGD** or **L-BFGS**, or mix an unrolled physics layer with standard neural network layers whose gradients aren't attenuated, the 10x–20x scale mismatch starves the solver branch of updates completely.

**Takeaway**: Never judge a differentiable solver solely by whether Adam decreases the loss on a small test. Always run a single-point `float64` central finite-difference check on **both L2 relative error and cosine similarity**.

---

## 2. The `float32` Residual Floor That Made Newton Spin 10 Wasted Steps

On my very first RTX 5060 Ti benchmark run, warm-started Batched Cholesky–Newton took **577 ms** for 16 samples — slower than cold-start Matrix-Free CG. Printing `iters_used` exposed the culprit immediately: every single call hit `max_iters = 12`.

Logging `g.abs().max()` per Newton step showed why:
- Iteration 1: `1.4e-2`
- Iteration 2: `2.2e-5`
- Iterations 3–12: oscillating around `2.1e-5` – `2.4e-5`

With boundary penalty stiffness $k_{\text{pin}} = 400$ and $O(1)$ vertex coordinates, `float32` floating-point round-off in `k_pin * (x - x_rest)` already sits near $400 \times 10^{-7} \approx 4 \times 10^{-5}$. My stopping threshold `tol = 1e-5` was literally below the `float32` noise floor, so Newton burned 10 full $450 \times 450$ Cholesky factorizations chasing rounding bits.

Relaxing the residual cutoff to `1e-4` (scaled to the stiffest term) and adding a step-size guard `||dx||_inf < 1e-5` dropped warm-start Newton from **12 steps (`577 ms`)** straight down to **2 steps (`50.3 ms`)** — an **11.5x speedup** with `0.002%` gradient error.

---

## 3. Warm-Start Silent Stalling Under Cosine Learning-Rate Decay

Fixing Trap #2 introduced Trap #3.

Once `tol` sat at `1e-4`, the 60-step Adam inversion curve converged rapidly for the first 30 steps and then mysteriously flatlined. Stepping through iteration 35 showed what happened: as cosine annealing shrank the Adam learning rate, each parameter update $\Delta \eta$ became small enough that evaluating the residual at the cached previous equilibrium `x_cache` immediately gave `||g||_inf = 8e-5 < 1e-4`.

My Newton loop checked `if max_res < tol: break` at `it == 0`, broke immediately without doing a single step, and returned the stale `x_cache` unchanged — silently freezing the forward pass during late-stage refinement.

The fix was a one-line change in the Newton loop:

```python
stop_tol = tol * 0.25 if it == 0 else tol
if float(res_inf.max().item()) < stop_tol:
    break
```

Tightening the exit check on iteration `0` forces at least one cheap warm-start Newton polish whenever the outer parameters move, keeping total 60-step runtime at **2.35 s** while restoring clean late-stage convergence.

---

All diagnostics and runnable code behind these notes live in [zjj3380/pytorch-implicit-cholesky-vmap](https://github.com/zjj3380/pytorch-implicit-cholesky-vmap).
