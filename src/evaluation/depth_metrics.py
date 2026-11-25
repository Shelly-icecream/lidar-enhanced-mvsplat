"""Metrics for pre-anchor context Z-depth at valid sparse LiDAR pixels."""

import math

import torch


def sparse_depth_statistics(raw_inverse_depth, lidar_depth, near, far):
    """Clamp the raw visual inverse depth exactly as in the refined depth path.

    Current protocol uses one Gaussian depth per pixel. LiDAR is evaluation
    ground truth here; a renderer's hard-replaced depths must not be passed in.
    Returns sums as well as means so aggregation can explicitly weight pixels.
    """
    if raw_inverse_depth is None:
        raise ValueError("Depth evaluation requires raw_context_inverse_depth.")
    if raw_inverse_depth.ndim != 5 or raw_inverse_depth.shape[-1] != 1:
        raise ValueError("Depth evaluation currently requires one depth per pixel.")
    if raw_inverse_depth.shape[:-1] != lidar_depth.shape:
        raise ValueError("Prediction and LiDAR shapes must agree.")
    if near.shape != lidar_depth.shape[:2] or far.shape != near.shape:
        raise ValueError("Near/far must have shape [batch, context_view].")

    raw = raw_inverse_depth.detach().float().squeeze(-1)
    target = lidar_depth.detach().to(device=raw.device, dtype=torch.float32)
    near = near.detach().to(device=raw.device, dtype=torch.float32)[..., None, None]
    far = far.detach().to(device=raw.device, dtype=torch.float32)[..., None, None]
    if not bool((torch.isfinite(near) & torch.isfinite(far) & (near > 0) & (far > near)).all()):
        raise ValueError("Depth bounds must be finite and satisfy 0 < near < far.")
    valid = torch.isfinite(target) & (target > 0) & (target >= near) & (target <= far)
    count = int(valid.sum().item())
    if not bool(torch.isfinite(raw[valid]).all()):
        raise ValueError("Non-finite visual prediction at a valid depth evaluation pixel.")
    if count == 0:
        return {"valid_points": 0, "absrel_sum": 0.0,
                "squared_error_sum_m2": 0.0, "absrel": None, "rmse_m": None}

    depth = raw.clamp(min=far.reciprocal(), max=near.reciprocal()).reciprocal()
    truth = target[valid].double()
    error = depth[valid].double() - truth
    relative_sum = float((error.abs() / truth).sum().item())
    squared_sum = float(error.square().sum().item())
    return {"valid_points": count, "absrel_sum": relative_sum,
            "squared_error_sum_m2": squared_sum,
            "absrel": relative_sum / count, "rmse_m": math.sqrt(squared_sum / count)}
