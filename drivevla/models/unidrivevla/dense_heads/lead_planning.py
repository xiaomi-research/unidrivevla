"""LEAD planning head: upstream regression parity and Joint Coupled Flow Matching, without MMCV."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from drivevla.models.losses.flow_planning_loss import _detached_integral
from drivevla.models.unidrivevla.dense_heads.utils import create_sinusoidal_pos_embedding


SPEED_CLASSES = (0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0)
N_STATUS, N_ROUTE, N_WAYPOINT = 5, 10, 8
N_STABLE = N_STATUS + N_ROUTE + N_WAYPOINT + 1
N_FLOW_STABLE = N_STATUS + 1
N_FLOW_JOINT = N_ROUTE + N_WAYPOINT
N_FLOW_SUFFIX = N_FLOW_STABLE + N_FLOW_JOINT

LEAD_ROUTE_MODES = ("regression", "flow_matching")
# Real LEAD spatial routes are strictly constant arc-length: 2.5 m first step, then 1.0 m increments.
DEFAULT_ROUTE_ARC_LENGTHS = (2.5,) + (1.0,) * (N_ROUTE - 1)
# Unwrapped step heading angle stats (radians), calibrated to real LEAD v15 train/val distributions
# (step 0 std ~0.08-0.11 rad, steps 1..9 std ~0.16-0.26 rad, symmetric zero mean).
DEFAULT_ROUTE_ANGLE_MEAN = (0.0,) * N_ROUTE
DEFAULT_ROUTE_ANGLE_STD = (0.15,) + (0.25,) * (N_ROUTE - 1)


def _resolve_route_1d(values, default, name, *, positive=False):
    raw = default if values is None else values
    tensor = torch.as_tensor(raw, dtype=torch.float32)
    if tensor.ndim == 0:
        tensor = tensor.expand(N_ROUTE).clone()
    elif tensor.shape == (1,):
        tensor = tensor.expand(N_ROUTE).clone()
    elif tensor.shape != (N_ROUTE,):
        raise ValueError(f"{name} must be a scalar or shape [{N_ROUTE}], got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if positive and bool((tensor <= 0).any()):
        raise ValueError(f"{name} must be strictly positive")
    return tensor


class LeadPlanningMixin:
    """LEAD-only parameters on the shared head.

    Supports two mutually exclusive route modes:
      - ``regression``: exact upstream (5fce121) parameter names, token layout, losses, and outputs.
      - ``flow_matching``: Joint Coupled Flow Matching ([Status(5), TargetSpeed(1)] cached once,
        then [RouteFlow(10) + TrajFlow(8)] jointly denoised at a shared timestep t on the exact
        constant-arc-length heading-angle manifold) with zero regression heads, zero exposure bias,
        upstream inference latency (11 action-expert forwards), deterministic closed-loop ODE noise,
        and bidirectional overlap-masked lateral consistency between route and trajectory.
    """

    def _init_lead_planning(self, hidden, dtype):
        if self.action_dim != 2 or self.action_horizon != N_WAYPOINT or self.num_commands != 6:
            raise ValueError("LEAD requires 8 two-dimensional actions and six commands")
        mode = getattr(self, "lead_route_mode", "regression")
        if mode not in LEAD_ROUTE_MODES:
            raise ValueError(f"lead_route_mode must be one of {LEAD_ROUTE_MODES}, got {mode!r}")
        self.lead_route_mode = mode
        self.lead_route_flow = mode == "flow_matching"

        self.register_buffer("target_points_normalization_constants",
                             torch.tensor([200.0, 50.0]).view(1, 1, 2), persistent=False)
        self.register_buffer("target_speed_classes", torch.tensor(SPEED_CLASSES), persistent=False)
        self.velocity_encoder = nn.Linear(1, hidden).to(dtype)
        self.command_encoder = nn.Linear(6, hidden).to(dtype)
        self.tp_encoder = nn.Linear(2, hidden).to(dtype)
        # Allocate tp_null_token ONLY when lead_tp_empty_prob > 0 so legacy 66aaedb checkpoints keep strict=True parity.
        if float(getattr(self, "lead_tp_empty_prob", 0.0)) > 0.0:
            self.tp_null_token = nn.Parameter(
                nn.init.uniform_(torch.empty(1, 1, hidden, dtype=dtype), -0.02, 0.02))
        self.status_position_embedding = nn.Parameter(nn.init.uniform_(torch.empty(1, N_STATUS, hidden, dtype=dtype)))
        self.target_speed_query = nn.Parameter(nn.init.uniform_(torch.empty(1, 1, hidden, dtype=dtype)))
        self.target_speed_out_proj = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, len(SPEED_CLASSES))).to(dtype)

        if self.lead_route_flow:
            arc_lengths = _resolve_route_1d(
                getattr(self, "lead_route_arc_lengths", None), DEFAULT_ROUTE_ARC_LENGTHS,
                "lead_route_arc_lengths", positive=True)
            angle_mean = _resolve_route_1d(
                getattr(self, "lead_route_angle_mean", None), DEFAULT_ROUTE_ANGLE_MEAN, "lead_route_angle_mean")
            angle_std = _resolve_route_1d(
                getattr(self, "lead_route_angle_std", None), DEFAULT_ROUTE_ANGLE_STD,
                "lead_route_angle_std", positive=True)
            self.register_buffer("route_arc_lengths", arc_lengths, persistent=False)
            self.register_buffer("route_angle_mean", angle_mean, persistent=False)
            self.register_buffer("route_angle_std", angle_std, persistent=False)
            self.route_in_proj = nn.Linear(1, hidden).to(dtype)
            self.route_time_mlp_in = nn.Linear(2 * hidden, hidden).to(dtype)
            self.route_time_mlp_out = nn.Linear(hidden, hidden).to(dtype)
            self.route_step_embedding = nn.Parameter(
                nn.init.uniform_(torch.empty(1, N_ROUTE, hidden, dtype=dtype), -0.02, 0.02))
            # Mirror action_out_proj: keep flow velocity projection in FP32 by default.
            self.route_out_proj = nn.Linear(hidden, 1)
        else:
            self.route_query = nn.Parameter(nn.init.uniform_(torch.empty(1, N_ROUTE, hidden, dtype=dtype)))
            self.deterministic_waypoint_query = nn.Parameter(
                nn.init.uniform_(torch.empty(1, N_WAYPOINT, hidden, dtype=dtype)))
            self.route_out_proj = nn.Linear(hidden, 2).to(dtype)
            self.deterministic_waypoint_out_proj = nn.Linear(hidden, 2).to(dtype)

    def _lead_status_tokens(self, batch, dtype):
        command = batch.command
        points = batch.target_points
        if command is None or points is None or batch.ego_status is None:
            raise ValueError("LEAD requires measured ego speed, a command, and three target points")
        if points.ndim != 3 or points.shape[1:] != (3, 2):
            raise ValueError("LEAD target points must be [B, 3, 2] in previous/current/next order")
        if command.ndim == 1 or command.shape[-1] == 1:
            command = F.one_hot(command.long().reshape(-1), num_classes=6)
        if command.shape != (points.shape[0], 6):
            raise ValueError("LEAD command must be an index or a six-way one-hot vector")
        weight = self.velocity_encoder.weight
        if bool(getattr(self, "lead_fp32_speed_proj", False)):
            # Opt-in: keep scalar ego speed normalization and linear projection in fp32 to avoid ~0.1 m/s bf16 quantization error.
            speed_fp32 = batch.ego_status[:, :1].to(device=weight.device, dtype=torch.float32) / 25.0
            vel_bias = None if self.velocity_encoder.bias is None else self.velocity_encoder.bias.float()
            vel_token = F.linear(speed_fp32, weight.float(), vel_bias).to(dtype=dtype).unsqueeze(1)
        else:
            # Default: bit-exact velocity projection in weight.dtype.
            speed = batch.ego_status[:, :1].to(weight) / 25.0
            vel_token = self.velocity_encoder(speed).to(dtype=dtype).unsqueeze(1)
        point_tokens = self.tp_encoder(
            points.to(weight) / self.target_points_normalization_constants.to(weight)
        ).to(dtype=dtype)
        empty_prob = float(getattr(self, "lead_tp_empty_prob", 0.0))
        if empty_prob > 0.0 and hasattr(self, "tp_null_token") and getattr(self, "training", False):
            # Independent per-TP drop probability p = empty_prob^(1/3) yields exact P(all 3 dropped) = empty_prob.
            per_tp_drop = empty_prob ** (1.0 / 3.0)
            drop_mask = torch.rand((point_tokens.shape[0], 3, 1), device=point_tokens.device) < per_tp_drop
            null_tok = self.tp_null_token.to(device=point_tokens.device, dtype=dtype).expand_as(point_tokens)
            point_tokens = torch.where(drop_mask, null_tok, point_tokens)
        tokens = torch.cat((vel_token,
                            self.command_encoder(command.to(weight)).to(dtype=dtype).unsqueeze(1),
                            point_tokens[:, 1:2], point_tokens[:, :1], point_tokens[:, 2:3]), dim=1)
        return tokens + self.status_position_embedding.to(dtype=dtype)

    def _lead_stable_tokens(self, batch, dtype):
        status = self._lead_status_tokens(batch, dtype)
        queries = (self.route_query, self.deterministic_waypoint_query, self.target_speed_query)
        return torch.cat((status, *(query.expand(status.shape[0], -1, -1).to(status) for query in queries)), dim=1)

    def _lead_suffix_masks(self, tokens):
        pad = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        marks = torch.zeros_like(pad)
        marks[:, 0] = marks[:, N_STATUS] = True
        if tokens.shape[1] > N_STABLE:
            marks[:, N_STABLE] = True
        return pad, marks

    def _decode_lead_stable(self, tokens):
        if tokens.shape[1] != N_STABLE:
            raise ValueError(f"expected {N_STABLE} stable LEAD tokens, got {tokens.shape[1]}")
        dtype = self.route_out_proj.weight.dtype
        route_end = N_STATUS + N_ROUTE
        route = torch.cumsum(self.route_out_proj(tokens[:, N_STATUS:route_end].to(dtype)).float(), dim=1)
        waypoints = torch.cumsum(self.deterministic_waypoint_out_proj(tokens[:, route_end:-1].to(dtype)).float(), dim=1)
        logits = self.target_speed_out_proj(tokens[:, -1].to(dtype)).float()
        return route, waypoints, logits

    def _lead_speed_labels(self, speed, brake):
        classes = self.target_speed_classes.to(speed)
        scalar = speed.reshape(-1).clamp(classes[0], classes[-1])
        upper = torch.searchsorted(classes, scalar).clamp(max=len(SPEED_CLASSES) - 1)
        lower = (upper - 1).clamp(min=0)
        fraction = ((scalar - classes[lower]) / (classes[upper] - classes[lower]).clamp(min=1e-6)).clamp(0, 1)
        labels = (F.one_hot(lower, len(SPEED_CLASSES)) * (1 - fraction[:, None])
                  + F.one_hot(upper, len(SPEED_CLASSES)) * fraction[:, None])
        brake = brake.reshape(-1).bool()
        labels[brake] = 0
        labels[brake, 0] = 1
        return labels

    def _lead_planning_losses(self, route, waypoints, logits, route_gt, trajectory_deltas, speed, brake):
        if route_gt is None or speed is None or brake is None:
            raise ValueError("LEAD training requires gt_route, gt_target_speed, and gt_brake")
        if route_gt.shape != route.shape or trajectory_deltas.shape != waypoints.shape:
            raise ValueError("LEAD requires 10 route points and 8 temporal waypoints")
        return dict(
            loss_spatial_route=F.l1_loss(route, route_gt) + F.l1_loss(route[:, -1], route_gt[:, -1]),
            loss_spatio_temporal_waypoints=F.l1_loss(waypoints, trajectory_deltas.float().cumsum(dim=1)),
            loss_target_speed=F.cross_entropy(logits, self._lead_speed_labels(speed.float(), brake)),
        )

    def _lead_speed_dict(self, logits):
        distribution = torch.softmax(logits, dim=-1)
        return dict(
            pred_target_speed_logits=logits,
            pred_target_speed_distribution=distribution,
            pred_target_speed_scalar=(distribution * self.target_speed_classes.to(distribution)).sum(dim=-1),
        )

    def _lead_predictions(self, stable_tokens):
        route, waypoints, logits = self._decode_lead_stable(stable_tokens)
        return dict(pred_route=route, pred_waypoints=waypoints, **self._lead_speed_dict(logits),
                    plan_speed_5hz=None, plan_spat_2m=None)

    # ------------------------------------------------------------------ Joint Coupled Flow Matching helpers

    @staticmethod
    def _lead_route_angles(gt_route):
        """Extract continuous unwrapped step heading angles [B, 10, 1] in radians from [B, 10, 2] gt_route."""
        if gt_route is None or gt_route.ndim != 3 or gt_route.shape[1:] != (N_ROUTE, 2):
            shape = None if gt_route is None else tuple(gt_route.shape)
            raise ValueError(f"LEAD route flow requires gt_route of shape [B, {N_ROUTE}, 2], got {shape}")
        gt_route = gt_route.float()
        deltas = torch.cat((gt_route[:, :1], gt_route[:, 1:] - gt_route[:, :-1]), dim=1)
        raw = torch.atan2(deltas[..., 1], deltas[..., 0])
        diff = torch.remainder(raw[:, 1:] - raw[:, :-1] + math.pi, 2.0 * math.pi) - math.pi
        unwrapped = torch.cat((raw[:, :1], raw[:, :1] + torch.cumsum(diff, dim=1)), dim=1)
        return unwrapped.unsqueeze(-1)

    def _norm_route_angle(self, angle_rad):
        mu = self.route_angle_mean.to(device=angle_rad.device, dtype=angle_rad.dtype).view(1, N_ROUTE, 1)
        std = self.route_angle_std.to(device=angle_rad.device, dtype=angle_rad.dtype).view(1, N_ROUTE, 1)
        return (angle_rad - mu) / (std + 1e-6)

    def _denorm_route_angle(self, angle_norm):
        mu = self.route_angle_mean.to(device=angle_norm.device, dtype=angle_norm.dtype).view(1, N_ROUTE, 1)
        std = self.route_angle_std.to(device=angle_norm.device, dtype=angle_norm.dtype).view(1, N_ROUTE, 1)
        return angle_norm * (std + 1e-6) + mu

    def _route_deltas_from_angles(self, angles_rad):
        theta = angles_rad.float().squeeze(-1)
        lens = self.route_arc_lengths.to(device=theta.device, dtype=torch.float32).view(1, N_ROUTE)
        return torch.stack((lens * torch.cos(theta), lens * torch.sin(theta)), dim=-1)

    def _route_points_from_angles(self, angles_rad, *, detach_window=None):
        deltas = self._route_deltas_from_angles(angles_rad)
        if detach_window is None:
            return torch.cumsum(deltas, dim=1)
        return _detached_integral(deltas, int(detach_window))

    def _lead_flow_sample_noise(self, shape, device, *, seed_offset=0):
        """Deterministic typical-set N(0, I) noise (or zeros at temperature=0) for jitter-free closed-loop ODE."""
        temp = float(getattr(self, "flow_noise_temperature", 1.0))
        if temp == 0.0:
            return torch.zeros(shape, dtype=torch.float32, device=device)
        seed = getattr(self, "lead_inference_seed", None)
        if seed is None:
            noise = self.sample_noise(shape, device)
        else:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))
            single = torch.normal(mean=0.0, std=1.0, size=(1, *shape[1:]), generator=gen, dtype=torch.float32)
            noise = single.to(device=device).expand(shape).contiguous()
        return noise if temp == 1.0 else noise * temp

    def _project_route_output(self, route_out):
        projection = self.route_out_proj
        bias = projection.bias
        return F.linear(route_out.float(), projection.weight.float(), None if bias is None else bias.float())

    def _embed_route_flow_tokens(self, route_x_t, timestep, dtype):
        device = route_x_t.device
        proj_dtype = self.route_in_proj.weight.dtype
        route_emb = self.route_in_proj(route_x_t.to(dtype=proj_dtype))
        route_emb = route_emb.to(dtype=dtype) + self.route_step_embedding.to(dtype=dtype)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.route_in_proj.out_features, self.min_period, self.max_period, device=device)
        fused = torch.cat((route_emb, time_emb.unsqueeze(1).expand_as(route_emb).to(dtype=dtype)), dim=-1)
        hidden = F.silu(self.route_time_mlp_in(fused.to(self.route_time_mlp_in.weight.dtype)))
        return self.route_time_mlp_out(hidden).to(dtype=dtype)

    def _lead_flow_stable_tokens(self, batch, dtype):
        status = self._lead_status_tokens(batch, dtype)
        speed = self.target_speed_query.expand(status.shape[0], -1, -1).to(dtype=dtype)
        return torch.cat((status, speed), dim=1)

    def _lead_flow_joint_tokens(self, route_x_t, traj_x_t, timestep, dtype):
        route_flow = self._embed_route_flow_tokens(route_x_t, timestep, dtype)
        traj_flow = self._embed_flow_tokens(traj_x_t, timestep, dtype)
        return torch.cat((route_flow, traj_flow), dim=1)

    @staticmethod
    def _lead_flow_suffix_masks(tokens):
        """Standard block-causal attention marks for Joint Coupled Flow Matching.

        Token layout (24 tokens):
          [0:5]   Status       mark=1,0,0,0,0 -> attends to Prefix, Perception, Status
          [5]     TargetSpeed  mark=1         -> attends to Prefix, Perception, Status, TargetSpeed
          [6:24]  Route+Traj   mark=1,0,...,0 -> attends to Prefix, Perception, Status, TargetSpeed, and
                                                 bidirectionally between RouteFlow (10) and TrajFlow (8)
        """
        pad = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        marks = torch.zeros_like(pad)
        marks[:, 0] = marks[:, N_STATUS] = True
        if tokens.shape[1] > N_FLOW_STABLE:
            marks[:, N_FLOW_STABLE] = True
        return pad, marks

    def _lead_flow_train_suffix(self, batch, route_x_t, traj_x_t, timestep, dtype):
        stable = self._lead_flow_stable_tokens(batch, dtype)
        joint = self._lead_flow_joint_tokens(route_x_t, traj_x_t, timestep, dtype)
        suffix = torch.cat((stable, joint), dim=1)
        pad, marks = self._lead_flow_suffix_masks(suffix)
        return suffix, pad, marks

    def _lead_route_traj_consistency_loss(self, pred_traj_meter, pred_route_meter, gt_traj_meter,
                                          gt_traj_mask, gt_route, time):
        """Bidirectional overlap-masked lateral alignment between predicted trajectory and predicted route.

        Projects each GT waypoint onto its nearest GT route polyline segment (k, alpha) to define the local
        arc-length correspondence and normal vector; evaluates pred_route at the same (k, alpha) so BOTH
        pred_traj_meter and pred_route_meter receive strictly perpendicular lateral consistency gradients,
        with exact zero loss at ground truth and out-of-range waypoints masked out.
        """
        bsz, steps, _ = gt_traj_meter.shape
        device = pred_traj_meter.device
        route = gt_route.float()
        origin = torch.zeros((bsz, 1, 2), device=device, dtype=torch.float32)
        poly = torch.cat((origin, route), dim=1)
        seg_a = poly[:, :-1]
        seg_b = poly[:, 1:]
        seg_v = seg_b - seg_a
        seg_len_sq = (seg_v * seg_v).sum(dim=-1)
        seg_len = seg_len_sq.clamp_min(1e-8).sqrt()

        gt_w = torch.nan_to_num(gt_traj_meter.float(), nan=0.0, posinf=0.0, neginf=0.0)
        rel = gt_w[:, :, None, :] - seg_a[:, None, :, :]
        proj_raw = (rel * seg_v[:, None, :, :]).sum(dim=-1) / seg_len_sq[:, None, :].clamp_min(1e-6)
        alpha = proj_raw.clamp(0.0, 1.0)
        closest = seg_a[:, None, :, :] + alpha[..., None] * seg_v[:, None, :, :]
        dist_sq = ((gt_w[:, :, None, :] - closest) ** 2).sum(dim=-1)
        best_seg = dist_sq.argmin(dim=-1)

        batch_idx = torch.arange(bsz, device=device)[:, None].expand(bsz, steps)
        step_idx = torch.arange(steps, device=device)[None, :].expand(bsz, steps)
        gt_closest_star = closest[batch_idx, step_idx, best_seg]
        v_star = seg_v[batch_idx, best_seg]
        len_star = seg_len[batch_idx, best_seg]
        raw_star = proj_raw[batch_idx, step_idx, best_seg]
        alpha_star = alpha[batch_idx, step_idx, best_seg]

        pred_poly = torch.cat((origin, pred_route_meter.float()), dim=1)
        pred_a = pred_poly[:, :-1][batch_idx, best_seg]
        pred_b = pred_poly[:, 1:][batch_idx, best_seg]
        pred_route_at_w = pred_a + alpha_star.unsqueeze(-1) * (pred_b - pred_a)

        tangent = v_star / len_star.clamp_min(1e-4).unsqueeze(-1)
        normal = torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)

        lat_gt = ((gt_w - gt_closest_star) * normal).sum(dim=-1)
        lat_pred = ((pred_traj_meter.float() - pred_route_at_w) * normal).sum(dim=-1)

        overlap = (len_star > 0.1) & ~((best_seg == (N_ROUTE - 1)) & (raw_star > 1.0)) & ~((best_seg == 0) & (raw_star < 0.0))
        if gt_traj_mask is not None:
            mask = gt_traj_mask.squeeze(1) if gt_traj_mask.dim() == 3 and gt_traj_mask.shape[1] == 1 else gt_traj_mask
            overlap = overlap & (mask.to(device=device) > 0.5)

        clean_weight = (1.0 - time.float()).clamp(0.0, 1.0)[:, None]
        # Replace masked-out lat_gt before smooth_l1_loss so autograd never sees 0 * NaN on invalid GT steps.
        lat_gt_safe = torch.where(overlap, lat_gt, lat_pred.detach())
        per_point = F.smooth_l1_loss(lat_pred, lat_gt_safe, beta=0.25, reduction="none") * clean_weight
        # Branchless & NaN-safe (no GPU-CPU bool(overlap.any()) sync); returns exact 0 with zero grad when empty.
        mask_f = overlap.float()
        return (per_point * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    @staticmethod
    def _lead_flow_decoupled_joint_mask(batch_size, cached_pad_masks, device):
        """Decoupled inference mask for [RouteFlow(10), TrajFlow(8)] attending to cached prefix+percep+stable(6).

        Cached tail layout (last 6 tokens):
          [cached_len - 6]: velocity, [cached_len - 5]: command,
          [cached_len - 4 : cached_len - 1]: 3 target points (tp_curr, tp_prev, tp_next),
          [cached_len - 1]: target_speed.
        RouteFlow attends to all cached tokens (incl. TP) + RouteFlow (NOT TrajFlow).
        TrajFlow attends to cached tokens EXCEPT the 3 TP tokens + RouteFlow + TrajFlow.
        """
        cached_len = cached_pad_masks.shape[1]
        if cached_len < N_FLOW_STABLE:
            raise ValueError(f"LEAD decoupled inference mask requires at least {N_FLOW_STABLE} cached tokens")
        prefix_mask = cached_pad_masks[:, None, :].expand(batch_size, N_FLOW_JOINT, cached_len).clone()
        tp_start = cached_len - N_FLOW_STABLE + 2
        tp_end = tp_start + 3
        prefix_mask[:, N_ROUTE:, tp_start:tp_end] = False
        self_mask = torch.ones((batch_size, N_FLOW_JOINT, N_FLOW_JOINT), dtype=torch.bool, device=device)
        self_mask[:, :N_ROUTE, N_ROUTE:] = False
        return torch.cat((prefix_mask, self_mask), dim=2)

    def _lead_flow_route_and_consistency_losses(
        self, route_hidden, route_x_t, route_u_t, time, gt_route, pred_traj_x0_norm, traj_deltas_raw, traj_mask,
    ):
        route_v_pred = self._project_route_output(route_hidden)
        t = time.float()
        alpha_t = 1.0 - t
        snr = (alpha_t ** 2) / (t ** 2 + 1e-8)
        min_snr_w = torch.minimum(snr, torch.full_like(snr, 5.0)) / (snr + 1e-8)
        loss_route_vel = (F.mse_loss(route_v_pred, route_u_t.float(), reduction="none") * min_snr_w[:, None, None]).mean()

        pred_route_x0_norm = route_x_t.float() - t[:, None, None] * route_v_pred
        pred_route_angles = self._denorm_route_angle(pred_route_x0_norm)
        pred_route_meter = self._route_points_from_angles(pred_route_angles, detach_window=3)
        clean_w = alpha_t.clamp(0.0, 1.0)
        gt_route_f = gt_route.float()
        route_meter_err = F.mse_loss(pred_route_meter, gt_route_f, reduction="none").mean(dim=(1, 2))
        route_end_err = F.l1_loss(pred_route_meter[:, -1], gt_route_f[:, -1], reduction="none").mean(dim=-1)
        loss_spatial_route = loss_route_vel + 0.5 * (clean_w * route_meter_err).mean() + 0.5 * (clean_w * route_end_err).mean()

        loss_consistency = None
        weight = float(getattr(self, "lead_route_consistency_weight", 0.1))
        if weight > 0.0:
            pred_traj_deltas = self.denorm_delta(pred_traj_x0_norm.float())
            pred_traj_meter = _detached_integral(pred_traj_deltas, 3)
            gt_traj_meter = traj_deltas_raw.float().cumsum(dim=1)
            loss_consistency = weight * self._lead_route_traj_consistency_loss(
                pred_traj_meter, pred_route_meter, gt_traj_meter, traj_mask, gt_route_f, t)
        return loss_spatial_route, loss_consistency

    def _lead_flow_losses(self, suffix_out, route_actions, route_x_t, route_u_t, time, gt_route,
                          pred_traj_x0_norm, traj_deltas_raw, traj_mask, speed, brake):
        if gt_route is None or speed is None or brake is None:
            raise ValueError("LEAD flow training requires gt_route, gt_target_speed, and gt_brake")
        if suffix_out.shape[1] != N_FLOW_SUFFIX:
            raise ValueError(f"expected {N_FLOW_SUFFIX} LEAD flow suffix tokens, got {suffix_out.shape[1]}")
        speed_hidden = suffix_out[:, N_STATUS]
        route_hidden = suffix_out[:, N_FLOW_STABLE:N_FLOW_STABLE + N_ROUTE]
        loss_spatial_route, loss_consistency = self._lead_flow_route_and_consistency_losses(
            route_hidden, route_x_t, route_u_t, time, gt_route, pred_traj_x0_norm, traj_deltas_raw, traj_mask,
        )
        speed_dtype = self.target_speed_out_proj[0].weight.dtype
        speed_logits = self.target_speed_out_proj(speed_hidden.to(speed_dtype)).float()
        loss_target_speed = F.cross_entropy(speed_logits, self._lead_speed_labels(speed.float(), brake))

        losses = dict(
            loss_spatial_route=loss_spatial_route,
            loss_target_speed=loss_target_speed,
        )
        if loss_consistency is not None:
            losses["loss_route_traj_consistency"] = loss_consistency
        return losses

    def _lead_flow_zero_losses(self, suffix_out):
        route_v = self._project_route_output(suffix_out[:, N_FLOW_STABLE:N_FLOW_STABLE + N_ROUTE])
        speed_dtype = self.target_speed_out_proj[0].weight.dtype
        speed_logits = self.target_speed_out_proj(suffix_out[:, N_STATUS].to(speed_dtype)).float()
        zero = route_v.sum() * 0.0 + speed_logits.sum() * 0.0
        losses = dict(loss_spatial_route=zero, loss_target_speed=zero)
        if float(getattr(self, "lead_route_consistency_weight", 0.1)) > 0.0:
            losses["loss_route_traj_consistency"] = zero
        return losses

    def _lead_flow_predictions(self, pred_route, traj, speed_logits):
        return dict(
            pred_route=pred_route,
            pred_waypoints=traj,
            **self._lead_speed_dict(speed_logits),
            plan_speed_5hz=None,
            plan_spat_2m=None,
        )
