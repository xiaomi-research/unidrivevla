"""LEAD planning head: PR #10 regression parity and Cascaded Route Flow Matching, without MMCV."""

import torch
from torch import nn
from torch.nn import functional as F

from unidrivevla.models.losses.flow_planning_loss import FlowPlanningLoss, _detached_integral
from unidrivevla.models.unidrivevla.dense_heads.utils import create_sinusoidal_pos_embedding


SPEED_CLASSES = (0.0, 4.0, 8.0, 10.0, 13.88888888, 16.0, 17.77777777, 20.0)
N_STATUS, N_ROUTE, N_WAYPOINT = 5, 10, 8
N_STABLE = N_STATUS + N_ROUTE + N_WAYPOINT + 1
N_FLOW_ROUTE_COND = N_ROUTE + 1
N_FLOW_SUFFIX = N_STATUS + N_ROUTE + N_ROUTE + 1 + N_WAYPOINT

LEAD_ROUTE_MODES = ("regression", "flow_matching")
# Physical LEAD spatial route checkpoints: first checkpoint ~2.5 m ahead, then ~1.0 m arc-length increments.
DEFAULT_ROUTE_DELTA_MEAN = [[2.5, 0.0]] + [[1.0, 0.0]] * (N_ROUTE - 1)
DEFAULT_ROUTE_DELTA_STD = [[1.0, 0.5]] + [[0.5, 0.5]] * (N_ROUTE - 1)


def _resolve_route_stats(values, default, name):
    tensor = torch.as_tensor(default if values is None else values, dtype=torch.float32)
    if tensor.shape == (2,):
        tensor = tensor.unsqueeze(0).expand(N_ROUTE, 2).clone()
    elif tensor.shape != (N_ROUTE, 2):
        raise ValueError(f"{name} must have shape [2] or [{N_ROUTE}, 2], got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


class LeadPR10Planning:
    """LEAD-only parameters on the shared head.

    Supports two mutually exclusive route modes:
      - ``regression``: exact PR #10 (5fce121) parameter names, token layout, losses, and outputs.
      - ``flow_matching``: Cascaded Route Flow Matching (Status -> Route Flow -> Clean Route Condition +
        Target Speed -> Trajectory Flow) with zero deterministic regression heads and overlap-masked
        lateral consistency between spatial route and temporal trajectory.
    """

    def _init_lead_planning(self, hidden, dtype):
        if self.action_dim != 2 or self.action_horizon != N_WAYPOINT or self.num_commands != 6:
            raise ValueError("PR10 LEAD requires 8 two-dimensional actions and six commands")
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
        self.status_position_embedding = nn.Parameter(nn.init.uniform_(torch.empty(1, N_STATUS, hidden, dtype=dtype)))
        self.target_speed_query = nn.Parameter(nn.init.uniform_(torch.empty(1, 1, hidden, dtype=dtype)))
        self.target_speed_out_proj = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, len(SPEED_CLASSES))).to(dtype)

        if self.lead_route_flow:
            route_mean = _resolve_route_stats(
                getattr(self, "lead_route_delta_mean", None), DEFAULT_ROUTE_DELTA_MEAN, "lead_route_delta_mean")
            route_std = _resolve_route_stats(
                getattr(self, "lead_route_delta_std", None), DEFAULT_ROUTE_DELTA_STD, "lead_route_delta_std")
            if bool((route_std <= 0).any()):
                raise ValueError("lead_route_delta_std must be strictly positive")
            self.register_buffer("route_delta_mean", route_mean, persistent=False)
            self.register_buffer("route_delta_std", route_std, persistent=False)
            self.route_in_proj = nn.Linear(2, hidden).to(dtype)
            self.route_time_mlp_in = nn.Linear(2 * hidden, hidden).to(dtype)
            self.route_time_mlp_out = nn.Linear(hidden, hidden).to(dtype)
            self.route_step_embedding = nn.Parameter(
                nn.init.uniform_(torch.empty(1, N_ROUTE, hidden, dtype=dtype), -0.02, 0.02))
            self.route_cond_proj = nn.Linear(2, hidden).to(dtype)
            # Mirror action_out_proj: keep flow velocity projection in FP32 by default.
            self.route_out_proj = nn.Linear(hidden, 2)
            self.loss_route_flow = FlowPlanningLoss(
                use_min_snr_loss=True, min_snr_gamma=5.0, loss_weight=1.0,
                hybrid_loss_weight=0.5, detach_window_size=3,
                delta_mu=route_mean.tolist(), delta_std=route_std.tolist(),
            )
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
            raise ValueError("PR10 LEAD requires measured ego speed, a command, and three target points")
        if points.ndim != 3 or points.shape[1:] != (3, 2):
            raise ValueError("PR10 LEAD target points must be [B, 3, 2] in previous/current/next order")
        if command.ndim == 1 or command.shape[-1] == 1:
            command = F.one_hot(command.long().reshape(-1), num_classes=6)
        if command.shape != (points.shape[0], 6):
            raise ValueError("PR10 LEAD command must be an index or a six-way one-hot vector")
        weight = self.velocity_encoder.weight
        speed = batch.ego_status[:, :1].to(weight) / 25.0
        point_tokens = self.tp_encoder(points.to(weight) / self.target_points_normalization_constants.to(weight))
        tokens = torch.cat((self.velocity_encoder(speed).unsqueeze(1),
                            self.command_encoder(command.to(weight)).unsqueeze(1),
                            point_tokens[:, 1:2], point_tokens[:, :1], point_tokens[:, 2:3]), dim=1)
        return tokens.to(dtype=dtype) + self.status_position_embedding.to(dtype=dtype)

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
            raise ValueError(f"expected {N_STABLE} stable PR10 LEAD tokens, got {tokens.shape[1]}")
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
            raise ValueError("PR10 LEAD training requires gt_route, gt_target_speed, and gt_brake")
        if route_gt.shape != route.shape or trajectory_deltas.shape != waypoints.shape:
            raise ValueError("PR10 LEAD requires 10 route points and 8 temporal waypoints")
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

    # ------------------------------------------------------------------ Cascaded Route Flow Matching helpers

    @staticmethod
    def _lead_route_deltas(gt_route):
        if gt_route is None or gt_route.ndim != 3 or gt_route.shape[1:] != (N_ROUTE, 2):
            shape = None if gt_route is None else tuple(gt_route.shape)
            raise ValueError(f"LEAD route flow requires gt_route of shape [B, {N_ROUTE}, 2], got {shape}")
        gt_route = gt_route.float()
        return torch.cat((gt_route[:, :1], gt_route[:, 1:] - gt_route[:, :-1]), dim=1)

    def _norm_route_delta(self, delta_meter):
        mu = self.route_delta_mean.to(device=delta_meter.device, dtype=delta_meter.dtype)
        std = self.route_delta_std.to(device=delta_meter.device, dtype=delta_meter.dtype)
        return (delta_meter - mu) / (std + 1e-6)

    def _denorm_route_delta(self, delta_norm):
        mu = self.route_delta_mean.to(device=delta_norm.device, dtype=delta_norm.dtype)
        std = self.route_delta_std.to(device=delta_norm.device, dtype=delta_norm.dtype)
        return delta_norm * (std + 1e-6) + mu

    def _project_route_output(self, route_out):
        projection = self.route_out_proj
        bias = projection.bias
        return F.linear(route_out.float(), projection.weight.float(), None if bias is None else bias.float())

    def _embed_route_flow_tokens(self, route_x_t, timestep, dtype):
        device = route_x_t.device
        proj_dtype = self.route_in_proj.weight.dtype
        route_emb = self._apply_checkpoint(self.route_in_proj, route_x_t.to(dtype=proj_dtype))
        route_emb = route_emb.to(dtype=dtype) + self.route_step_embedding.to(dtype=dtype)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.route_in_proj.out_features, self.min_period, self.max_period, device=device)
        fused = torch.cat((route_emb, time_emb.unsqueeze(1).expand_as(route_emb).to(dtype=dtype)), dim=-1)

        def mlp_func(x):
            x = self.route_time_mlp_in(x.to(self.route_time_mlp_in.weight.dtype))
            x = F.silu(x)
            return self.route_time_mlp_out(x).to(dtype=dtype)

        return self._apply_checkpoint(mlp_func, fused)

    def _embed_route_cond_tokens(self, route_norm, dtype):
        proj_dtype = self.route_cond_proj.weight.dtype
        cond = self._apply_checkpoint(self.route_cond_proj, route_norm.to(dtype=proj_dtype))
        return cond.to(dtype=dtype) + self.route_step_embedding.to(dtype=dtype)

    def _lead_route_cond_and_speed_tokens(self, route_norm, dtype):
        cond = self._embed_route_cond_tokens(route_norm, dtype)
        speed = self.target_speed_query.expand(cond.shape[0], -1, -1).to(dtype=dtype)
        return torch.cat((cond, speed), dim=1)

    @staticmethod
    def _lead_flow_suffix_layout(batch_size, device):
        """Exact 2D attention mask and relative position offsets for single-pass cascaded flow training.

        Token layout (34 tokens):
          [0:5]   Status           pos +1..+5   attends to: Status
          [5:15]  RouteFlow        pos +6..+15  attends to: Status, RouteFlow (isolated from RouteCond/Speed/Traj)
          [15:25] RouteCond        pos +6..+15  attends to: Status, RouteCond, Speed (isolated from RouteFlow/Traj)
          [25]    TargetSpeed      pos +16      attends to: Status, RouteCond, Speed
          [26:34] TrajFlow         pos +17..+24 attends to: Status, RouteCond, Speed, TrajFlow
        """
        s_status = slice(0, N_STATUS)
        s_route_flow = slice(N_STATUS, N_STATUS + N_ROUTE)
        s_route_cond = slice(N_STATUS + N_ROUTE, N_STATUS + 2 * N_ROUTE)
        s_speed = slice(N_STATUS + 2 * N_ROUTE, N_STATUS + 2 * N_ROUTE + 1)
        s_cond_speed = slice(N_STATUS + N_ROUTE, N_STATUS + 2 * N_ROUTE + 1)
        s_traj = slice(N_STATUS + 2 * N_ROUTE + 1, N_FLOW_SUFFIX)

        mask = torch.zeros((N_FLOW_SUFFIX, N_FLOW_SUFFIX), device=device, dtype=torch.bool)
        mask[s_status, s_status] = True
        mask[s_route_flow, s_status] = True
        mask[s_route_flow, s_route_flow] = True
        mask[s_cond_speed, s_status] = True
        mask[s_cond_speed, s_cond_speed] = True
        mask[s_traj, s_status] = True
        mask[s_traj, s_cond_speed] = True
        mask[s_traj, s_traj] = True

        offsets = torch.cat((
            torch.arange(1, N_STATUS + 1, device=device),
            torch.arange(N_STATUS + 1, N_STATUS + N_ROUTE + 1, device=device),
            torch.arange(N_STATUS + 1, N_STATUS + N_ROUTE + 1, device=device),
            torch.tensor([N_STATUS + N_ROUTE + 1], device=device),
            torch.arange(N_STATUS + N_ROUTE + 2, N_STATUS + N_ROUTE + 2 + N_WAYPOINT, device=device),
        ))
        pad = torch.ones((batch_size, N_FLOW_SUFFIX), device=device, dtype=torch.bool)
        # First mark=True isolates suffix from prefix/perception queries in _training_attention_masks.
        marks = torch.zeros_like(pad)
        marks[:, 0] = True
        return pad, marks, mask.unsqueeze(0).expand(batch_size, -1, -1), offsets

    def _lead_flow_train_suffix(self, batch, route_x_t, route_time, route_cond_norm, traj_x_t, traj_time, dtype):
        status = self._lead_status_tokens(batch, dtype)
        route_flow = self._embed_route_flow_tokens(route_x_t, route_time, dtype)
        cond_speed = self._lead_route_cond_and_speed_tokens(route_cond_norm, dtype)
        traj_flow = self._embed_flow_tokens(traj_x_t, traj_time, dtype)
        suffix = torch.cat((status, route_flow, cond_speed, traj_flow), dim=1)
        pad, marks, mask_2d, offsets = self._lead_flow_suffix_layout(status.shape[0], status.device)
        return suffix, pad, marks, mask_2d, offsets

    def _lead_route_traj_consistency_loss(self, pred_traj_meter, gt_traj_meter, gt_traj_mask, gt_route, traj_time):
        """Overlap-masked lateral alignment between 4 Hz predicted trajectory and arc-length GT route.

        Projects each GT waypoint onto its nearest route polyline segment; points past the route endpoint
        or behind ego are excluded, and gradients act strictly perpendicular to the local route tangent.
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

        gt_w = gt_traj_meter.float()
        rel = gt_w[:, :, None, :] - seg_a[:, None, :, :]
        proj_raw = (rel * seg_v[:, None, :, :]).sum(dim=-1) / seg_len_sq[:, None, :].clamp_min(1e-6)
        alpha = proj_raw.clamp(0.0, 1.0)
        closest = seg_a[:, None, :, :] + alpha[..., None] * seg_v[:, None, :, :]
        dist_sq = ((gt_w[:, :, None, :] - closest) ** 2).sum(dim=-1)
        best_seg = dist_sq.argmin(dim=-1)

        batch_idx = torch.arange(bsz, device=device)[:, None].expand(bsz, steps)
        step_idx = torch.arange(steps, device=device)[None, :].expand(bsz, steps)
        a_star = seg_a[batch_idx, best_seg]
        v_star = seg_v[batch_idx, best_seg]
        len_star = seg_len[batch_idx, best_seg]
        raw_star = proj_raw[batch_idx, step_idx, best_seg]

        tangent = v_star / len_star.clamp_min(1e-4).unsqueeze(-1)
        normal = torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)

        lat_gt = ((gt_w - a_star) * normal).sum(dim=-1)
        lat_pred = ((pred_traj_meter.float() - a_star) * normal).sum(dim=-1)

        overlap = (len_star > 0.1) & ~((best_seg == (N_ROUTE - 1)) & (raw_star > 1.0)) & ~((best_seg == 0) & (raw_star < 0.0))
        if gt_traj_mask is not None:
            mask = gt_traj_mask.squeeze(1) if gt_traj_mask.dim() == 3 and gt_traj_mask.shape[1] == 1 else gt_traj_mask
            overlap = overlap & (mask.to(device=device) > 0.5)
        if not bool(overlap.any()):
            return pred_traj_meter.sum() * 0.0

        clean_weight = (1.0 - traj_time.float()).clamp(0.0, 1.0)[:, None]
        per_point = F.smooth_l1_loss(lat_pred, lat_gt, beta=0.25, reduction="none") * clean_weight
        mask_f = overlap.float()
        return (per_point * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    def _lead_flow_losses(self, suffix_out, route_actions, route_x_t, route_u_t, route_time, gt_route,
                          pred_traj_x0_norm, traj_deltas_raw, traj_mask, traj_time, speed, brake):
        if gt_route is None or speed is None or brake is None:
            raise ValueError("LEAD flow training requires gt_route, gt_target_speed, and gt_brake")
        if suffix_out.shape[1] != N_FLOW_SUFFIX:
            raise ValueError(f"expected {N_FLOW_SUFFIX} LEAD flow suffix tokens, got {suffix_out.shape[1]}")
        route_hidden = suffix_out[:, N_STATUS:N_STATUS + N_ROUTE]
        speed_hidden = suffix_out[:, N_STATUS + 2 * N_ROUTE]

        route_v_pred = self._apply_checkpoint(self._project_route_output, route_hidden)
        rt_exp = route_time[:, None, None].float()
        pred_route_x0_norm = route_x_t.float() - rt_exp * route_v_pred
        loss_route_fm = self.loss_route_flow(
            route_v_pred, route_u_t.float(), route_time.float(),
            pred_x0=pred_route_x0_norm, gt_x0=route_actions.float(),
        )
        pred_route_deltas = self._denorm_route_delta(pred_route_x0_norm)
        pred_route_meter = _detached_integral(pred_route_deltas, self.loss_route_flow.detach_window_size)
        endpoint_err = F.l1_loss(pred_route_meter[:, -1], gt_route.float()[:, -1], reduction="none").mean(dim=-1)
        loss_route_end = ((1.0 - route_time.float()).clamp(0.0, 1.0) * endpoint_err).mean()
        loss_spatial_route = loss_route_fm + 0.5 * loss_route_end

        speed_dtype = self.target_speed_out_proj[0].weight.dtype
        speed_logits = self.target_speed_out_proj(speed_hidden.to(speed_dtype)).float()
        loss_target_speed = F.cross_entropy(speed_logits, self._lead_speed_labels(speed.float(), brake))

        losses = dict(
            loss_spatial_route=loss_spatial_route,
            loss_target_speed=loss_target_speed,
        )
        weight = float(getattr(self, "lead_route_consistency_weight", 0.1))
        if weight > 0.0:
            pred_traj_deltas = self.denorm_delta(pred_traj_x0_norm.float())
            pred_traj_meter = _detached_integral(pred_traj_deltas, 3)
            gt_traj_meter = traj_deltas_raw.float().cumsum(dim=1)
            losses["loss_route_traj_consistency"] = weight * self._lead_route_traj_consistency_loss(
                pred_traj_meter, gt_traj_meter, traj_mask, gt_route, traj_time)
        return losses

    def _lead_flow_zero_losses(self, suffix_out):
        route_v = self._apply_checkpoint(self._project_route_output, suffix_out[:, N_STATUS:N_STATUS + N_ROUTE])
        speed_dtype = self.target_speed_out_proj[0].weight.dtype
        speed_logits = self.target_speed_out_proj(suffix_out[:, N_STATUS + 2 * N_ROUTE].to(speed_dtype)).float()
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
