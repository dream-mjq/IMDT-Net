"""Hierarchical gradient surgery for five NPC segmentation tasks.

    The private parameters use the total loss. Tumor decoder parameters use
    MGDA, and shared encoder parameters first use MGDA across tumor tasks before
    CAGrad combines the tumor result with the organ gradient.
The function assigns gradients only; the caller performs optimizer.step().
"""

from collections.abc import Mapping

import numpy as np
import torch
from scipy.optimize import minimize


def _mgda_coefficients(gram):
    """Solve the constrained MGDA quadratic program on the CPU."""
    gram = np.asarray(gram, dtype=np.float64)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or not len(gram):
        raise ValueError("MGDA requires a nonempty square Gram matrix")
    if not np.isfinite(gram).all():
        raise ValueError("MGDA Gram matrix contains NaN or Inf")

    k = len(gram)
    initial = np.full(k, 1.0 / k)
    scale = np.max(np.abs(gram))
    if k == 1 or scale == 0:
        return initial

                                     
    H = (gram / scale + gram.T / scale) / 2.0
    result = minimize(
        fun=lambda a: float(a @ H @ a),
        x0=initial,
        jac=lambda a: 2.0 * H @ a,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{
            "type": "eq",
            "fun": lambda a: float(a.sum() - 1.0),
            "jac": lambda a: np.ones(k),
        }],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"MGDA optimization failed: {result.message}")
    if np.min(result.x) < -1e-8 or abs(result.x.sum() - 1.0) > 1e-8:
        raise RuntimeError("MGDA solver returned infeasible weights")

                                    
    alpha = np.maximum(result.x, 0.0)
    return alpha / alpha.sum()


@torch.no_grad()
def solve_mgda(G):
    """Return MGDA weights for a gradient matrix shaped [tasks, parameters]."""
    if (not isinstance(G, torch.Tensor) or G.ndim != 2
            or min(G.shape) == 0 or not G.is_floating_point()):
        raise ValueError("G must be a nonempty floating-point 2D tensor")

    with torch.autocast(device_type=G.device.type, enabled=False):
                                             
        rows = G.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(rows).all()):
            raise FloatingPointError("MGDA gradients contain NaN or Inf")
        scale = rows.abs().max()
        if scale.item() == 0:
            return G.new_full((G.shape[0],), 1.0 / G.shape[0])
        rows = rows / scale
        gram = (rows @ rows.T).cpu().numpy()
        alpha = _mgda_coefficients(gram)
        return torch.as_tensor(alpha, device=G.device, dtype=G.dtype)


def _cagrad_coefficients(gram, c=0.4):
    """Solve the CAGrad problem in the span of the task gradients."""
    k = len(gram)
    mean_weights = np.full(k, 1.0 / k)
    eigenvalues, eigenvectors = np.linalg.eigh((gram + gram.T) / 2)
    cutoff = max(float(eigenvalues[-1]), 0.0) * np.finfo(float).eps * k
    keep = eigenvalues > cutoff
    if not np.any(keep) or c == 0:
        return mean_weights

    values = eigenvalues[keep]
    vectors = eigenvectors[:, keep]
    B = vectors * np.sqrt(values)
    center = B.mean(axis=0)
    radius = c * np.linalg.norm(center)
    if radius == 0:
        return mean_weights

                                                             
    base = B @ center
    linear = np.column_stack((radius * B, -np.ones(k)))
    initial = np.r_[np.zeros(len(values)), base.min()]
    objective_jac = np.r_[np.zeros(len(values)), -1.0]
    constraints = [
        {"type": "ineq", "fun": lambda z: base + linear @ z,
         "jac": lambda z: linear},
        {"type": "ineq", "fun": lambda z: 1.0 - z[:-1] @ z[:-1],
         "jac": lambda z: np.r_[-2.0 * z[:-1], 0.0]},
    ]
    for _ in range(2):
        result = minimize(
            lambda z: -z[-1], initial, jac=lambda z: objective_jac,
            method="SLSQP", constraints=constraints,
            bounds=[(-1.0, 1.0)] * len(values) + [(None, None)],
            options={"ftol": 1e-9, "maxiter": 300},
        )
        if result.success or not np.isfinite(result.x).all():
            break
        u = result.x[:-1] / max(1.0, np.linalg.norm(result.x[:-1]))
        initial = np.r_[u, np.min(base + radius * B @ u)]
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"CAGrad optimization failed: {result.message}")
    if (np.min(base + linear @ result.x) < -1e-8
            or np.linalg.norm(result.x[:-1]) > 1.0 + 1e-8):
        raise RuntimeError("CAGrad solver returned an infeasible solution")

    u = result.x[:-1]
    u = u / max(1.0, np.linalg.norm(u))
    return mean_weights + radius * (vectors @ (u / np.sqrt(values)))


@torch.no_grad()
def cagrad_solve(grads, device, c=0.4):
    """Merge equal-length gradients under the CAGrad trust-region constraint."""
    if not grads:
        raise ValueError("grads must not be empty")
    c = float(c)
    if not 0.0 <= c < 1.0:
        raise ValueError("c must satisfy 0 <= c < 1")
    first = grads[0]
    if (not isinstance(first, torch.Tensor) or first.ndim != 1
            or first.numel() == 0 or not first.is_floating_point()):
        raise ValueError("Each gradient must be a nonempty floating-point 1D tensor")
    for g in grads:
        if (not isinstance(g, torch.Tensor) or g.shape != first.shape
                or g.dtype != first.dtype or g.device != first.device):
            raise ValueError("All gradients must have the same shape, dtype and device")

    target = torch.device(device)
    with torch.autocast(device_type=target.type, enabled=False):
        G = torch.stack([
            g.detach().to(device=target, dtype=torch.float64) for g in grads
        ])
        if not bool(torch.isfinite(G).all()):
            raise FloatingPointError("CAGrad gradients contain NaN or Inf")
        scale = G.abs().max()
        if scale.item() == 0.0:
            return torch.zeros_like(first, device=target)
        G = G / scale
        norm_scale = torch.linalg.vector_norm(G, dim=1).max()
        G = G / norm_scale
        g0 = G.mean(dim=0)
        radius = c * torch.linalg.vector_norm(g0)
        if radius.item() == 0.0:
            direction = g0
        else:
            gram = (G @ G.T).cpu().numpy()
            coefficients = _cagrad_coefficients(gram, c)
            weights = torch.as_tensor(coefficients, device=target, dtype=G.dtype)
            delta = weights @ G - g0
            delta_norm = torch.linalg.vector_norm(delta)
            if delta_norm > radius:
                delta = delta * (radius / delta_norm)
            direction = g0 + delta
        output = (direction * norm_scale * scale).to(dtype=first.dtype)
        if not bool(torch.isfinite(output).all()):
            raise FloatingPointError("CAGrad output overflows the input dtype")
        return output


def _collect_trainable(model, module_names):
    """Collect trainable parameters and remove duplicates by object identity."""
    params, seen = [], set()
    for name in module_names:
        module = getattr(model, name, None)
        if not isinstance(module, torch.nn.Module):
            raise AttributeError(f"model.{name} must exist and be a torch.nn.Module")
        for p in module.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params


def _flatten_gradients(grads, params):
    return torch.cat([
        (g.detach() if g is not None else torch.zeros_like(p)).reshape(-1)
        for g, p in zip(grads, params)
    ])


@torch.no_grad()
def _assign_flat_gradient(params, flat, used):
    if flat.ndim != 1 or flat.numel() != sum(p.numel() for p in params):
        raise ValueError("The merged gradient length does not match the parameter group")
    if not bool(torch.isfinite(flat).all()):
        raise FloatingPointError("The merged gradient contains NaN or Inf")
    offset = 0
    for p, is_used in zip(params, used):
        n = p.numel()
                                                     
        p.grad = flat[offset:offset + n].reshape_as(p).clone() if is_used else None
        offset += n


def robust_hierarchical_surgery(
    model, loss_organ, loss_tumor_dict, optimizer, *, c=0.5,
    tumor_inter_mode="sum",
):
    """Assign hierarchical gradients without calling optimizer.step().

    tumor_inter_mode:
        "sum": use the sum of tumor losses for the inter-task gradient.
        "mgda": run a separate tumor-task MGDA solve for the inter-task
        encoder/adapter gradients before applying OAR-vs-tumor CAGrad.

    Returns a mapping from tumor task name to the decoder-group MGDA weight.
    Losses must remain connected scalar tensors. Do not call backward or
    zero_grad between this function and optimizer.step().
    """
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        raise NotImplementedError("This implementation does not support DDP")
    if not torch.is_grad_enabled():
        raise RuntimeError("Call gradient surgery with autograd enabled")
    if not isinstance(loss_tumor_dict, Mapping) or not loss_tumor_dict:
        raise ValueError("loss_tumor_dict must be a nonempty mapping")
    if tumor_inter_mode not in {"sum", "mgda"}:
        raise ValueError("tumor_inter_mode must be 'sum' or 'mgda'")
    if not 0.0 <= float(c) < 1.0:
        raise ValueError("c must satisfy 0 <= c < 1")

    names = list(loss_tumor_dict)
    tumor_losses = list(loss_tumor_dict.values())
    all_losses = [loss_organ, *tumor_losses]
    for loss in all_losses:
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("Every loss must be a scalar tensor; reduce it first if needed")
        if not loss.requires_grad:
            raise ValueError("Every loss must remain connected to its autograd graph")
        if loss.device != loss_organ.device:
            raise ValueError("All losses must be on the same device")
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError("A loss contains NaN or Inf")

                                
    params_inter = _collect_trainable(model, ("encoders", "adapters"))
    params_intra = _collect_trainable(model, (
        "moe_tumor_blocks", "dec_primary_up3", "dec_primary_up2", "dec_primary_up1",
    ))
    inter_ids = {id(p) for p in params_inter}
    intra_ids = {id(p) for p in params_intra}
    if inter_ids & intra_ids:
        raise ValueError("The inter and intra parameter groups must not overlap")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("The model has no trainable parameters")
    shared_ids = inter_ids | intra_ids
    params_private = [p for p in trainable if id(p) not in shared_ids]
    dtype = trainable[0].dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("This implementation expects FP32 or FP64 model parameters")
    if any(p.device != loss_organ.device or p.dtype != dtype for p in trainable):
        raise ValueError("Trainable parameters must share the losses' device and one dtype")
    optimized_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if any(id(p) not in optimized_ids for p in trainable):
        raise ValueError("The optimizer must contain every trainable model parameter")

    optimizer.zero_grad(set_to_none=True)
                                          
    inter_calls = (len(tumor_losses) + 1 if tumor_inter_mode == "mgda" else 2)
    calls_left = (int(bool(params_private))
                  + len(tumor_losses) * int(bool(params_intra))
                  + inter_calls * int(bool(params_inter)))

    def gradients(loss, params):
        nonlocal calls_left
        calls_left -= 1
        return torch.autograd.grad(
            loss, params, retain_graph=calls_left > 0,
            create_graph=False, allow_unused=True,
        )

                                                         
    if params_private:
        total_loss = loss_organ + sum(tumor_losses)
        grads = gradients(total_loss, params_private)
        for p, g in zip(params_private, grads):
            if g is not None and not bool(torch.isfinite(g).all()):
                raise FloatingPointError("A private parameter gradient contains NaN or Inf")
            p.grad = None if g is None else g.detach().clone()

                                          
    alpha = torch.full(
        (len(tumor_losses),), 1.0 / len(tumor_losses),
        device=loss_organ.device, dtype=dtype,
    )
    if params_intra:
        rows = []
        used = [False] * len(params_intra)
        for loss in tumor_losses:
            grads = gradients(loss, params_intra)
            used = [old or g is not None for old, g in zip(used, grads)]
            rows.append(_flatten_gradients(grads, params_intra))
        G_intra = torch.stack(rows)
        alpha = solve_mgda(G_intra)
        with torch.autocast(device_type=G_intra.device.type, enabled=False):
            g_intra_final = alpha @ G_intra
        _assign_flat_gradient(params_intra, g_intra_final, used)
        del rows, G_intra, g_intra_final, grads

                                         
    if params_inter:
        # The shared encoder/adapter group has its own tumor MGDA solve. This
        # avoids reusing decoder-group weights for a different gradient space.
        rows_inter = []
        used_inter = [False] * len(params_inter)
        if tumor_inter_mode == "mgda":
            for loss in tumor_losses:
                grads = gradients(loss, params_inter)
                used_inter = [old or g is not None for old, g in zip(used_inter, grads)]
                rows_inter.append(_flatten_gradients(grads, params_inter))
            G_inter_tumor = torch.stack(rows_inter)
            alpha_inter = solve_mgda(G_inter_tumor)
            with torch.autocast(device_type=G_inter_tumor.device.type, enabled=False):
                g_tumor = alpha_inter @ G_inter_tumor
            del rows_inter, G_inter_tumor, alpha_inter
        else:
            grads_tumor = gradients(sum(tumor_losses), params_inter)
            used_inter = [g is not None for g in grads_tumor]
            g_tumor = _flatten_gradients(grads_tumor, params_inter)
            del grads_tumor

        grads_organ = gradients(loss_organ, params_inter)
        used_inter = [old or g is not None for old, g in zip(used_inter, grads_organ)]
        g_organ = _flatten_gradients(grads_organ, params_inter)
        del grads_organ

        # Combine the organ gradient and the MGDA-balanced tumor gradient only
        # after the tumor task conflict has been resolved in this parameter group.
        g_inter_final = cagrad_solve([g_organ, g_tumor], loss_organ.device, c=c)
        _assign_flat_gradient(params_inter, g_inter_final, used_inter)

                               
    return dict(zip(names, alpha.detach().cpu().tolist()))
