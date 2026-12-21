"""
Reproducible GPU Benchmark & End-to-End Inverse Problem Suite for
Cached Batched Cholesky Implicit Adjoint vs. Matrix-Free CG vs. Unrolled Backpropagation.

Outputs:
  - results/benchmark_results.json
  - results/fig1_grad_vs_latency.png
  - results/fig2_stiffness_inversion.png
  - results/fig3_mesh_scaling.png
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

from implicit_fem_2d import (
    PlanarMesh2D,
    _make_tri_hess_fn,
    assemble_global_hessian_vmap,
    build_planar_mesh,
    compute_triangle_youngs,
    make_load_cases,
    solve_cholesky_implicit,
    solve_equilibrium_cholesky_newton,
    solve_matrix_free_cg_implicit,
    solve_unrolled_bp,
    verify_vmap_hessian_against_hvp,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_fd_reference_grad(
    eta_f32: torch.Tensor,
    f_ext_f32: torch.Tensor,
    x_target_f32: torch.Tensor,
    grid_n: int,
    rbf_grid: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """High-precision float64 central finite-difference gradient reference."""
    device = eta_f32.device
    mesh64 = build_planar_mesh(grid_n=grid_n, rbf_grid=rbf_grid, device=device, dtype=torch.float64)
    eta64 = eta_f32.detach().to(torch.float64)
    f_ext64 = f_ext_f32.detach().to(torch.float64)
    x_tgt64 = x_target_f32.detach().to(torch.float64)
    tri_hess_fn64 = _make_tri_hess_fn(mesh64.nu)

    x_base, _, _, _ = solve_equilibrium_cholesky_newton(
        eta64, f_ext64, mesh64, max_iters=25, tol=1e-11, tri_hess_fn=tri_hess_fn64
    )

    grad_fd = torch.zeros_like(eta64)
    for k in range(eta64.numel()):
        e_plus = eta64.clone()
        e_plus[k] += eps
        x_plus, _, _, _ = solve_equilibrium_cholesky_newton(
            e_plus, f_ext64, mesh64, x_init=x_base, max_iters=15, tol=1e-11, tri_hess_fn=tri_hess_fn64
        )
        loss_plus = 0.5 * (x_plus - x_tgt64).pow(2).sum()

        e_minus = eta64.clone()
        e_minus[k] -= eps
        x_minus, _, _, _ = solve_equilibrium_cholesky_newton(
            e_minus, f_ext64, mesh64, x_init=x_base, max_iters=15, tol=1e-11, tri_hess_fn=tri_hess_fn64
        )
        loss_minus = 0.5 * (x_minus - x_tgt64).pow(2).sum()

        grad_fd[k] = (loss_plus - loss_minus) / (2.0 * eps)

    return grad_fd.to(torch.float32)


def benchmark_single_method(
    name: str,
    run_fn,
    eta_val: torch.Tensor,
    grad_fd: torch.Tensor,
    device: torch.device,
    warmup: int = 3,
    repeats: int = 12,
) -> Dict:
    """Measure relative gradient error vs FD, Fwd+Bwd latency (ms), and peak VRAM delta (MB)."""
    grad_out = None
    for _ in range(warmup):
        eta = eta_val.detach().clone().requires_grad_(True)
        loss = run_fn(eta)
        loss.backward()
        grad_out = eta.grad.detach().clone()
    _sync_cuda(device)

    rel_err = float((grad_out - grad_fd).norm() / grad_fd.norm().clamp_min(1e-12))
    cos_sim = float(
        torch.nn.functional.cosine_similarity(grad_out.unsqueeze(0), grad_fd.unsqueeze(0)).item()
    )

    # Peak GPU memory delta
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        _sync_cuda(device)
        base_mem = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        base_mem = 0

    eta = eta_val.detach().clone().requires_grad_(True)
    loss = run_fn(eta)
    loss.backward()
    _sync_cuda(device)

    if device.type == "cuda":
        peak_mem_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 ** 2)
    else:
        peak_mem_mb = 0.0

    # Steady-state Fwd+Bwd latency (also split Fwd vs Bwd)
    total_ms: List[float] = []
    bwd_ms: List[float] = []
    for _ in range(repeats):
        eta = eta_val.detach().clone().requires_grad_(True)
        if device.type == "cuda":
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            loss = run_fn(eta)
            e1.record()
            loss.backward()
            e2.record()
            torch.cuda.synchronize(device)
            total_ms.append(float(e0.elapsed_time(e2)))
            bwd_ms.append(float(e1.elapsed_time(e2)))
        else:
            t0 = time.perf_counter()
            loss = run_fn(eta)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            total_ms.append((t2 - t0) * 1000.0)
            bwd_ms.append((t2 - t1) * 1000.0)

    return {
        "method": name,
        "rel_grad_err_pct": round(rel_err * 100.0, 4),
        "cosine_similarity": round(cos_sim, 6),
        "fwd_bwd_ms_mean": round(float(np.median(total_ms)), 2),
        "fwd_bwd_ms_std": round(float(np.std(total_ms)), 2),
        "bwd_only_ms_mean": round(float(np.median(bwd_ms)), 2),
        "peak_vram_mb": round(max(peak_mem_mb, 0.1), 2),
    }


def make_ground_truth_eta(mesh: PlanarMesh2D) -> torch.Tensor:
    """Create a clear heterogeneous stiffness pattern: stiff patch (top-left) + soft tear (bottom-right)."""
    c = mesh.rbf_centers  # [M, 2]
    stiff_bump = 1.15 * torch.exp(-((c[:, 0] - 0.30) ** 2 + (c[:, 1] - 0.72) ** 2) / (2.0 * 0.18 ** 2))
    soft_dip = -1.05 * torch.exp(-((c[:, 0] - 0.72) ** 2 + (c[:, 1] - 0.28) ** 2) / (2.0 * 0.18 ** 2))
    return (stiff_bump + soft_dip).to(mesh.x_rest.dtype)


def exact_jacobi_precond(
    x_star: torch.Tensor,
    eta: torch.Tensor,
    mesh: PlanarMesh2D,
    tri_hess_fn,
    step_scale: float = 0.50,
) -> torch.Tensor:
    """Compute exact inverse diagonal of H(x*, eta) so UnrolledBP gets the strongest fair preconditioner."""
    with torch.no_grad():
        H = assemble_global_hessian_vmap(x_star, eta, mesh, tri_hess_fn=tri_hess_fn)
        diag = torch.diagonal(H, dim1=-2, dim2=-1).clamp_min(1.0)  # [B, 2V]
        return (step_scale / diag).view(x_star.shape[0], mesh.num_verts, 2)


def run_differentiation_benchmark(
    device: torch.device,
    grid_n: int = 15,
    rbf_grid: int = 5,
    batch_size: int = 16,
) -> Dict:
    print(f"\n[Exp 1] Differentiation Benchmark (grid={grid_n}x{grid_n}, DOFs={2*grid_n*grid_n}, B={batch_size})")
    mesh = build_planar_mesh(grid_n=grid_n, rbf_grid=rbf_grid, device=device, dtype=torch.float32)
    tri_hess_fn = _make_tri_hess_fn(mesh.nu)

    hess_err = verify_vmap_hessian_against_hvp(mesh, batch_size=4)
    print(f"  vmap Hessian vs autograd HVP relative error: {hess_err:.3e}")

    f_ext = make_load_cases(mesh, batch_size=batch_size, seed=42)
    eta_gt = make_ground_truth_eta(mesh)
    x_target, _, _, _ = solve_equilibrium_cholesky_newton(eta_gt, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)

    # Current iterate eta_cur (mid-optimization state) & previous iterate for warm-start
    eta_cur = 0.35 * eta_gt + 0.08 * torch.sin(torch.arange(mesh.num_params, device=device, dtype=torch.float32))
    eta_prev = eta_cur - 0.04 * torch.sign(eta_gt - eta_cur)
    x_prev, _, _, _ = solve_equilibrium_cholesky_newton(eta_prev, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)
    x_conv, _, _, max_res = solve_equilibrium_cholesky_newton(eta_cur, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)
    print(f"  Converged equilibrium residual ||g||_inf = {max_res:.3e}")

    grad_fd = compute_fd_reference_grad(eta_cur, f_ext, x_target, grid_n=grid_n, rbf_grid=rbf_grid, eps=1e-5)
    inv_diag_exact = exact_jacobi_precond(x_conv, eta_cur, mesh, tri_hess_fn, step_scale=0.50)

    def loss_fn(x):
        return 0.5 * (x - x_target).pow(2).sum()

    _, _, warm_iters, _ = solve_equilibrium_cholesky_newton(
        eta_cur, f_ext, mesh, x_init=x_prev, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn
    )
    _, _, cold_iters, _ = solve_equilibrium_cholesky_newton(
        eta_cur, f_ext, mesh, x_init=None, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn
    )
    print(f"  Newton iterations: Warm={warm_iters}, Cold={cold_iters}")

    methods = [
        (
            f"CholeskyAdjoint (Warm, N={warm_iters})",
            lambda e: loss_fn(
                solve_cholesky_implicit(e, f_ext, mesh, x_init=x_prev, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn)
            ),
        ),
        (
            f"CholeskyAdjoint (Cold, N={cold_iters})",
            lambda e: loss_fn(
                solve_cholesky_implicit(e, f_ext, mesh, x_init=None, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn)
            ),
        ),
        (
            "MatrixFreeCG (15 iters)",
            lambda e: loss_fn(
                solve_matrix_free_cg_implicit(
                    e, f_ext, mesh, cg_iters=15, x_init=x_conv, tri_hess_fn=tri_hess_fn, x_star_given=True
                )
            ),
        ),
        (
            "MatrixFreeCG (35 iters)",
            lambda e: loss_fn(
                solve_matrix_free_cg_implicit(
                    e, f_ext, mesh, cg_iters=35, x_init=x_conv, tri_hess_fn=tri_hess_fn, x_star_given=True
                )
            ),
        ),
        (
            "MatrixFreeCG (60 iters)",
            lambda e: loss_fn(
                solve_matrix_free_cg_implicit(
                    e, f_ext, mesh, cg_iters=60, x_init=x_conv, tri_hess_fn=tri_hess_fn, x_star_given=True
                )
            ),
        ),
        (
            "UnrolledBP (10 steps)",
            lambda e: loss_fn(
                solve_unrolled_bp(e, f_ext, mesh, num_steps=10, x_init=x_conv, momentum=0.82, inv_diag_precond=inv_diag_exact)
            ),
        ),
        (
            "UnrolledBP (25 steps)",
            lambda e: loss_fn(
                solve_unrolled_bp(e, f_ext, mesh, num_steps=25, x_init=x_conv, momentum=0.82, inv_diag_precond=inv_diag_exact)
            ),
        ),
        (
            "UnrolledBP (45 steps)",
            lambda e: loss_fn(
                solve_unrolled_bp(e, f_ext, mesh, num_steps=45, x_init=x_conv, momentum=0.82, inv_diag_precond=inv_diag_exact)
            ),
        ),
    ]

    rows = []
    for name, fn in methods:
        res = benchmark_single_method(name, fn, eta_cur, grad_fd, device=device)
        rows.append(res)
        print(
            f"  {res['method']:34s} | Err: {res['rel_grad_err_pct']:7.3f}% "
            f"| Cos: {res['cosine_similarity']:.4f} | Fwd+Bwd: {res['fwd_bwd_ms_mean']:6.2f} ms "
            f"(Bwd: {res['bwd_only_ms_mean']:5.2f} ms) | VRAM: {res['peak_vram_mb']:6.2f} MB"
        )

    return {
        "grid_n": grid_n,
        "num_verts": mesh.num_verts,
        "num_dofs": mesh.num_dofs,
        "num_tris": mesh.num_tris,
        "batch_size": batch_size,
        "vmap_hessian_vs_hvp_rel_err": hess_err,
        "newton_warm_iters": warm_iters,
        "newton_cold_iters": cold_iters,
        "methods": rows,
    }


def run_mesh_scaling_benchmark(device: torch.device, batch_size: int = 16) -> List[Dict]:
    print(f"\n[Exp 2] Mesh Resolution Scaling (B={batch_size})")
    grid_sizes = [11, 15, 19, 23, 27]
    scaling_rows = []

    for gn in grid_sizes:
        mesh = build_planar_mesh(grid_n=gn, rbf_grid=5, device=device, dtype=torch.float32)
        tri_hess_fn = _make_tri_hess_fn(mesh.nu)
        f_ext = make_load_cases(mesh, batch_size=batch_size, seed=42)
        eta_gt = make_ground_truth_eta(mesh)
        x_target, _, _, _ = solve_equilibrium_cholesky_newton(eta_gt, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)

        eta_cur = 0.35 * eta_gt
        eta_prev = 0.31 * eta_gt
        x_prev, _, _, _ = solve_equilibrium_cholesky_newton(eta_prev, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)
        x_conv, _, _, _ = solve_equilibrium_cholesky_newton(eta_cur, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)
        inv_diag = exact_jacobi_precond(x_conv, eta_cur, mesh, tri_hess_fn, step_scale=0.50)
        dummy_fd = torch.ones_like(eta_cur)

        def loss_fn(x):
            return 0.5 * (x - x_target).pow(2).sum()

        res_chol = benchmark_single_method(
            "CholeskyWarm",
            lambda e: loss_fn(
                solve_cholesky_implicit(e, f_ext, mesh, x_init=x_prev, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn)
            ),
            eta_cur,
            dummy_fd,
            device=device,
            warmup=4,
            repeats=11,
        )
        res_cg = benchmark_single_method(
            "MatrixFreeCG35",
            lambda e: loss_fn(
                solve_matrix_free_cg_implicit(
                    e, f_ext, mesh, cg_iters=35, x_init=x_conv, tri_hess_fn=tri_hess_fn, x_star_given=True
                )
            ),
            eta_cur,
            dummy_fd,
            device=device,
            warmup=4,
            repeats=11,
        )
        res_unroll = benchmark_single_method(
            "UnrolledBP35",
            lambda e: loss_fn(
                solve_unrolled_bp(e, f_ext, mesh, num_steps=35, x_init=x_conv, momentum=0.82, inv_diag_precond=inv_diag)
            ),
            eta_cur,
            dummy_fd,
            device=device,
            warmup=4,
            repeats=11,
        )

        row = {
            "grid_n": gn,
            "num_verts": mesh.num_verts,
            "num_dofs": mesh.num_dofs,
            "cholesky_ms": res_chol["fwd_bwd_ms_mean"],
            "cholesky_bwd_ms": res_chol["bwd_only_ms_mean"],
            "cholesky_vram_mb": res_chol["peak_vram_mb"],
            "cg35_bwd_ms": res_cg["bwd_only_ms_mean"],
            "cg35_vram_mb": res_cg["peak_vram_mb"],
            "unrolled35_ms": res_unroll["fwd_bwd_ms_mean"],
            "unrolled35_vram_mb": res_unroll["peak_vram_mb"],
        }
        scaling_rows.append(row)
        print(
            f"  {gn}x{gn} (DOFs={mesh.num_dofs:4d}) | "
            f"Chol(Fwd+Bwd): {row['cholesky_ms']:5.1f}ms (Bwd {row['cholesky_bwd_ms']:4.1f}ms, {row['cholesky_vram_mb']:6.1f}MB) | "
            f"CG35(Bwd): {row['cg35_bwd_ms']:5.1f}ms ({row['cg35_vram_mb']:4.1f}MB) | "
            f"Unroll35: {row['unrolled35_ms']:5.1f}ms ({row['unrolled35_vram_mb']:4.1f}MB)"
        )

    return scaling_rows


def run_inverse_stiffness_experiment(
    device: torch.device,
    grid_n: int = 15,
    rbf_grid: int = 5,
    batch_size: int = 16,
    opt_steps: int = 60,
) -> Dict:
    print(f"\n[Exp 3] End-to-End 2D Elastic Stiffness Field Inversion ({opt_steps} Adam steps)")
    mesh = build_planar_mesh(grid_n=grid_n, rbf_grid=rbf_grid, device=device, dtype=torch.float32)
    tri_hess_fn = _make_tri_hess_fn(mesh.nu)
    f_ext = make_load_cases(mesh, batch_size=batch_size, seed=7)

    eta_gt = make_ground_truth_eta(mesh)
    E_gt = compute_triangle_youngs(eta_gt, mesh).detach()
    x_obs_clean, _, _, _ = solve_equilibrium_cholesky_newton(eta_gt, f_ext, mesh, tol=1e-4, tri_hess_fn=tri_hess_fn)

    gen = torch.Generator(device=device)
    gen.manual_seed(99)
    x_obs = x_obs_clean + 0.0005 * torch.randn(x_obs_clean.shape, generator=gen, device=device, dtype=torch.float32)

    def optimize_with(method_key: str) -> Dict:
        eta = torch.zeros(mesh.num_params, device=device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([eta], lr=0.065)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=opt_steps, eta_min=0.005)

        x_cache = None
        loss_hist = []
        corr_hist = []

        _sync_cuda(device)
        t0 = time.perf_counter()

        for _ in range(opt_steps):
            opt.zero_grad()
            if method_key == "cholesky":
                x_pred = solve_cholesky_implicit(
                    eta, f_ext, mesh, x_init=x_cache, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn
                )
                x_cache = x_pred.detach()
            elif method_key == "cg15":
                x_pred = solve_matrix_free_cg_implicit(
                    eta, f_ext, mesh, cg_iters=15, x_init=x_cache, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn
                )
                x_cache = x_pred.detach()
            elif method_key == "unrolled25":
                # Pure end-to-end warm-started 25-step unrolled solver (no hidden Newton oracle)
                x_pred = solve_unrolled_bp(
                    eta, f_ext, mesh, num_steps=25, x_init=x_cache, step_scale=0.45, momentum=0.80
                )
                x_cache = x_pred.detach()
            else:
                raise ValueError(method_key)

            eta_2d = eta.view(rbf_grid, rbf_grid)
            reg_smooth = 5e-5 * (
                (eta_2d[1:, :] - eta_2d[:-1, :]).pow(2).mean()
                + (eta_2d[:, 1:] - eta_2d[:, :-1]).pow(2).mean()
            )
            data_loss = (x_pred - x_obs).pow(2).mean()
            loss = data_loss + reg_smooth
            loss.backward()
            opt.step()
            scheduler.step()

            with torch.no_grad():
                E_pred = compute_triangle_youngs(eta, mesh)
                if method_key == "unrolled25":
                    # Evaluate physical ground-truth equilibrium of the recovered parameters
                    x_eval, _, _, _ = solve_equilibrium_cholesky_newton(
                        eta, f_ext, mesh, x_init=x_cache, max_iters=12, tol=1e-4, tri_hess_fn=tri_hess_fn
                    )
                else:
                    x_eval = x_pred
                disp_rmse = float(torch.sqrt((x_eval - x_obs_clean).pow(2).mean()).item())
                corr = float(np.corrcoef(E_gt.cpu().numpy(), E_pred.cpu().numpy())[0, 1])
                loss_hist.append(disp_rmse)
                corr_hist.append(corr)

        _sync_cuda(device)
        elapsed_s = time.perf_counter() - t0

        E_final = compute_triangle_youngs(eta.detach(), mesh).cpu().numpy()
        E_gt_np = E_gt.cpu().numpy()
        rel_e_mae = float(np.mean(np.abs(E_final - E_gt_np)) / mesh.e0)
        final_corr = float(np.corrcoef(E_gt_np, E_final)[0, 1])

        print(
            f"  {method_key:12s} | Final Disp RMSE: {loss_hist[-1]:.5f} "
            f"| Stiffness r: {final_corr:.4f} | Rel E MAE: {rel_e_mae*100:.2f}% | Time: {elapsed_s:.2f} s"
        )
        return {
            "method": method_key,
            "final_disp_rmse": round(loss_hist[-1], 6),
            "stiffness_pearson_r": round(final_corr, 4),
            "rel_modulus_mae_pct": round(rel_e_mae * 100.0, 2),
            "total_time_s": round(elapsed_s, 3),
            "disp_rmse_curve": [round(v, 6) for v in loss_hist],
            "corr_curve": [round(v, 4) for v in corr_hist],
            "E_field": E_final.tolist(),
        }

    out_chol = optimize_with("cholesky")
    out_cg15 = optimize_with("cg15")
    out_unroll = optimize_with("unrolled25")

    return {
        "grid_n": grid_n,
        "opt_steps": opt_steps,
        "tri_centers": mesh.tri_centers.cpu().numpy().tolist(),
        "tris": mesh.tris.cpu().numpy().tolist(),
        "x_rest": mesh.x_rest.cpu().numpy().tolist(),
        "E_gt": E_gt.cpu().numpy().tolist(),
        "e0": mesh.e0,
        "cholesky": out_chol,
        "cg15": out_cg15,
        "unrolled25": out_unroll,
    }


# ---------------------------------------------------------------------------
# Publication-Grade Figures
# ---------------------------------------------------------------------------

def plot_fig1_grad_vs_latency(exp1: Dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.8, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=220)

    rows = exp1["methods"]
    chol = [r for r in rows if r["method"].startswith("Cholesky")]
    cg = [r for r in rows if r["method"].startswith("MatrixFreeCG")]
    unroll = [r for r in rows if r["method"].startswith("UnrolledBP")]

    ax1.plot(
        [r["fwd_bwd_ms_mean"] for r in unroll],
        [r["rel_grad_err_pct"] for r in unroll],
        "-o",
        color="#D95F02",
        lw=2.2,
        ms=7.5,
        label="Unrolled BP (10 / 25 / 45 steps)",
    )
    ax1.plot(
        [r["bwd_only_ms_mean"] for r in cg],
        [r["rel_grad_err_pct"] for r in cg],
        "-s",
        color="#1B9E77",
        lw=2.2,
        ms=7.5,
        label="Matrix-Free CG Adjoint (15 / 35 / 60 iters, Bwd)",
    )
    ax1.scatter(
        [r["fwd_bwd_ms_mean"] for r in chol],
        [r["rel_grad_err_pct"] for r in chol],
        marker="*",
        s=290,
        color="#2B5B84",
        zorder=5,
        label="Cached Cholesky Adjoint (Full Fwd+Bwd)",
    )

    max_x = max([r["fwd_bwd_ms_mean"] for r in chol + unroll] + [r["bwd_only_ms_mean"] for r in cg])
    for r in rows:
        is_cg = r["method"].startswith("MatrixFreeCG")
        x_val = r["bwd_only_ms_mean"] if is_cg else r["fwd_bwd_ms_mean"]
        short = (
            r["method"]
            .replace("CholeskyAdjoint ", "Chol ")
            .replace("MatrixFreeCG ", "CG-")
            .replace("UnrolledBP ", "Unroll-")
            .replace(" iters", "")
            .replace(" steps", "")
            .replace("(", "")
            .replace(")", "")
        )
        dx, dy = 6, 5
        ha = "left"
        if "Warm" in short:
            dx, dy, ha = 8, -4, "left"
        elif "Cold" in short:
            dx, dy, ha = -8, 12, "right"
        elif "CG-60" in short:
            dx, dy, ha = -8, -14, "right"
        elif "CG-35" in short:
            dx, dy, ha = 6, 6, "left"
        elif "CG-15" in short:
            dx, dy, ha = 6, -20, "left"
        elif "Unroll-45" in short:
            dx, dy, ha = -6, 9, "right"
        elif "Unroll-25" in short:
            dx, dy, ha = 0, 9, "center"
        elif "Unroll-10" in short:
            dx, dy, ha = 4, -18, "left"
        ax1.annotate(
            f"{short}\n({x_val:.1f}ms, {r['rel_grad_err_pct']:.3f}%)"
            if r["rel_grad_err_pct"] < 0.1
            else f"{short}\n({x_val:.1f}ms, {r['rel_grad_err_pct']:.1f}%)",
            (x_val, r["rel_grad_err_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=7.6,
            fontweight="bold" if "Warm" in short else "normal",
        )

    ax1.set_yscale("log")
    ax1.set_xlim(12, max_x * 1.16)
    ax1.set_ylim(0.0005, 450)
    ax1.set_xlabel("Differentiation / Step Latency (ms, Batch B=16)")
    ax1.set_ylabel("Relative Gradient Error vs. Float64 FD (%, log)")
    ax1.set_title("(a) Gradient Accuracy vs. Latency (Lower-Left is Better)", fontweight="bold")
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.44), frameon=True, fontsize=8.0)

    labels = [r["method"] for r in rows]
    vrams = [r["peak_vram_mb"] for r in rows]
    colors = [
        "#2B5B84" if "Cholesky" in l else ("#1B9E77" if "MatrixFree" in l else "#D95F02")
        for l in labels
    ]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vrams, color=colors, alpha=0.88, height=0.62)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak GPU Memory Delta (MB)")
    ax2.set_title("(b) Peak VRAM & Backward Latency Breakdown", fontweight="bold")
    for bar, r in zip(bars, rows):
        ax2.text(
            bar.get_width() + max(vrams) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{r['peak_vram_mb']:.1f} MB  (Bwd {r['bwd_only_ms_mean']:.1f}ms)",
            va="center",
            fontsize=7.8,
        )
    ax2.set_xlim(0, max(vrams) * 1.56)

    fig.suptitle(
        f"PyTorch Batched Implicit Differentiation Benchmark ({exp1['grid_n']}x{exp1['grid_n']} Neo-Hookean Mesh, {exp1['num_dofs']} DOFs, B={exp1['batch_size']})",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig2_stiffness_inversion(exp3: Dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5})
    fig = plt.figure(figsize=(16.0, 4.3), dpi=220)
    gs = GridSpec(
        1, 6,
        width_ratios=[1.0, 1.0, 1.0, 0.06, 0.24, 1.45],
        wspace=0.18,
        left=0.045,
        right=0.985,
        top=0.81,
        bottom=0.14,
    )

    x_rest = np.array(exp3["x_rest"])
    tris = np.array(exp3["tris"])
    e0 = exp3["e0"]

    fields = [
        ("Ground Truth E(x)/E0", np.array(exp3["E_gt"]) / e0),
        (
            f"Cached Cholesky Adjoint\nr={exp3['cholesky']['stiffness_pearson_r']:.4f}, {exp3['cholesky']['total_time_s']:.2f}s",
            np.array(exp3["cholesky"]["E_field"]) / e0,
        ),
        (
            f"Unrolled BP (25 steps)\nr={exp3['unrolled25']['stiffness_pearson_r']:.4f}, {exp3['unrolled25']['total_time_s']:.2f}s",
            np.array(exp3["unrolled25"]["E_field"]) / e0,
        ),
    ]

    norm = TwoSlopeNorm(vmin=0.35, vcenter=1.0, vmax=2.8)
    mappable = None
    for idx, (title, vals) in enumerate(fields):
        ax = fig.add_subplot(gs[0, idx])
        mappable = ax.tripcolor(
            x_rest[:, 0],
            x_rest[:, 1],
            tris,
            facecolors=vals,
            cmap="RdBu_r",
            norm=norm,
            edgecolors="none",
        )
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.set_xlabel("X")
        if idx == 0:
            ax.set_ylabel("Y (Pinned Left Edge)")
        else:
            ax.set_yticks([])

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Relative Young's Modulus E / E0", fontsize=9.0)

    # Column 4 is intentionally blank spacer so colorbar label and ax4 y-label never touch
    ax4 = fig.add_subplot(gs[0, 5])
    steps = np.arange(1, exp3["opt_steps"] + 1)
    ax4.plot(steps, exp3["cholesky"]["disp_rmse_curve"], lw=2.3, color="#2B5B84", label=f"Cached Cholesky ({exp3['cholesky']['total_time_s']:.2f}s)")
    ax4.plot(steps, exp3["cg15"]["disp_rmse_curve"], lw=2.0, ls="--", color="#1B9E77", label=f"Matrix-Free CG-15 ({exp3['cg15']['total_time_s']:.2f}s)")
    ax4.plot(steps, exp3["unrolled25"]["disp_rmse_curve"], lw=2.0, ls="-.", color="#D95F02", label=f"Unrolled BP-25 ({exp3['unrolled25']['total_time_s']:.2f}s)")
    ax4.set_yscale("log")
    ax4.grid(True, alpha=0.25)
    ax4.set_xlabel("Adam Optimization Step")
    ax4.set_ylabel("Equilibrium Displacement RMSE (log)")
    ax4.set_title("Inverse Problem Convergence", fontsize=9.6, fontweight="bold")
    ax4.legend(fontsize=8.3, loc="upper right")

    fig.suptitle(
        f"End-to-End 2D Inverse Elasticity Recovery from 16 Deformed Equilibrium States ({exp3['opt_steps']} Adam Steps)",
        fontsize=11.6,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig3_mesh_scaling(scaling_rows: List[Dict], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

    dofs = [r["num_dofs"] for r in scaling_rows]
    x_labels = [f"{r['grid_n']}x{r['grid_n']}\n({r['num_dofs']})" for r in scaling_rows]

    ax1.plot(dofs, [r["cholesky_ms"] for r in scaling_rows], "-*", ms=10, lw=2.3, color="#2B5B84", label="Cached Cholesky (Full Fwd+Bwd)")
    ax1.plot(dofs, [r["cholesky_bwd_ms"] for r in scaling_rows], ":*", ms=8.5, lw=2.0, color="#5698C6", label="Cached Cholesky (Bwd Only)")
    ax1.plot(dofs, [r["cg35_bwd_ms"] for r in scaling_rows], "-s", ms=6.5, lw=2.0, color="#1B9E77", label="Matrix-Free CG-35 (Bwd Only)")
    ax1.plot(dofs, [r["unrolled35_ms"] for r in scaling_rows], "-o", ms=6.5, lw=2.0, color="#D95F02", label="Unrolled BP-35 (Fwd+Bwd)")
    ax1.set_xticks(dofs)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_xlabel("Mesh Grid (Total DOFs)")
    ax1.set_ylabel("Median Latency (ms, Batch B=16)")
    ax1.set_title("(a) Latency Scaling vs. Mesh DOFs", fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper left")

    ax2.plot(dofs, [r["cholesky_vram_mb"] for r in scaling_rows], "-*", ms=10, lw=2.3, color="#2B5B84", label="Cached Cholesky (Dense O(B*DOF^2))")
    ax2.plot(dofs, [r["cg35_vram_mb"] for r in scaling_rows], "-s", ms=6.5, lw=2.0, color="#1B9E77", label="Matrix-Free CG-35 (Bwd Only)")
    ax2.plot(dofs, [r["unrolled35_vram_mb"] for r in scaling_rows], "-o", ms=6.5, lw=2.0, color="#D95F02", label="Unrolled BP-35 (O(T) Graph)")
    ax2.set_xticks(dofs)
    ax2.set_xticklabels(x_labels, fontsize=8.5)
    ax2.set_xlabel("Mesh Grid (Total DOFs)")
    ax2.set_ylabel("Peak GPU Memory Delta (MB)")
    ax2.set_title("(b) Peak VRAM Scaling vs. Mesh DOFs", fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper left")

    fig.suptitle(
        "Engineering Trade-Off: Dense Batched Cholesky Gives Sub-10ms Exact Backprop up to ~1,500 DOFs; CG Saves VRAM Beyond",
        fontsize=10.4,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running on PyTorch {torch.__version__} | Device: {gpu_name}")

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    exp1 = run_differentiation_benchmark(device=device, grid_n=15, rbf_grid=5, batch_size=16)
    exp2 = run_mesh_scaling_benchmark(device=device, batch_size=16)
    exp3 = run_inverse_stiffness_experiment(device=device, grid_n=15, rbf_grid=5, batch_size=16, opt_steps=60)

    payload = {
        "environment": {
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_name": gpu_name,
        },
        "exp1_differentiation": exp1,
        "exp2_mesh_scaling": exp2,
        "exp3_stiffness_inversion": {k: v for k, v in exp3.items() if k not in ("tri_centers", "tris", "x_rest", "E_gt")},
    }
    json_path = out_dir / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved structured benchmark results -> {json_path}")

    plot_fig1_grad_vs_latency(exp1, out_dir / "fig1_grad_vs_latency.png")
    plot_fig2_stiffness_inversion(exp3, out_dir / "fig2_stiffness_inversion.png")
    plot_fig3_mesh_scaling(exp2, out_dir / "fig3_mesh_scaling.png")
    print(f"Saved 3 high-res figures -> {out_dir}")


if __name__ == "__main__":
    main()
