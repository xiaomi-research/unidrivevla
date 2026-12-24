# Copyright 2026 The Xiaomi Corporation. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations
from drivevla.models.compat import HEADS, build_head, build_loss

import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional, List, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import logging
from timm.models.layers import Mlp
from einops import rearrange
from .unidrivevla_vlm_qwenvl3 import Qwen3VLWithExpertModel
from torch.nn.utils.rnn import pad_sequence
from .flex_attention_opt import build_blockmask_unidrive
from .constants import (
    B2D_SPEED_ONLY_USER_PROMPT_TEMPLATE,
    NUSCENES_VIEW_TOKENS,
    OPENPI_ATTENTION_MASK_VALUE,
    _NAV_CMD_FIXED,
    select_prompts,
)
from .utils import (
    make_att_2d_masks,
    sample_beta,
    create_sinusoidal_pos_embedding,
)
from .modules import OccLatentDecoder, DenseDepthNet
from .lead_planning import LeadPlanningMixin, N_FLOW_JOINT, N_FLOW_STABLE, N_ROUTE, N_STABLE, N_STATUS


from drivevla.models.losses.collision_loss import CollisionLoss
from drivevla.models.losses.plan_map_loss import GTMapBoundLoss, GTMapDirectionLoss
from drivevla.models.models.detection3d.target import SparseBox3DTarget
from drivevla.models.models.detection3d.losses import SparseBox3DLoss
from drivevla.models.models.detection3d.detection3d_blocks import SparseBox3DEncoder
from drivevla.models.models.map.target import SparsePoint3DTarget
from drivevla.models.models.map.loss import SparseLineLoss
from drivevla.models.models.map.map_blocks import SparsePoint3DEncoder
from drivevla.models.models.map.decoder import SparsePoint3DDecoder
from drivevla.models.ops import feature_maps_format
from drivevla.models.core.box3d import *

from .unified_perception_decoder import UnifiedPerceptionDecoder

try:
    from transformers.cache_utils import Cache as _HFCacheBase
except ImportError:
    _HFCacheBase = object


class _StaticSuffixLayer:
    """Per-layer fixed-prefix + in-place suffix KV buffer (zero full-prefix cat across ODE steps)."""

    is_sliding = False

    def __init__(self, key_prefix: torch.Tensor, value_prefix: torch.Tensor, max_suffix_len: int):
        self.prefix_len = int(key_prefix.shape[-2])
        total_len = self.prefix_len + max(1, int(max_suffix_len))
        self._k_buf = torch.empty(
            (*key_prefix.shape[:-2], total_len, key_prefix.shape[-1]),
            dtype=key_prefix.dtype,
            device=key_prefix.device,
        )
        self._v_buf = torch.empty(
            (*value_prefix.shape[:-2], total_len, value_prefix.shape[-1]),
            dtype=value_prefix.dtype,
            device=value_prefix.device,
        )
        self._k_buf[:, :, :self.prefix_len].copy_(key_prefix)
        self._v_buf[:, :, :self.prefix_len].copy_(value_prefix)
        self.keys = self._k_buf[:, :, :self.prefix_len]
        self.values = self._v_buf[:, :, :self.prefix_len]
        self.is_initialized = True
        self.dtype = key_prefix.dtype
        self.device = key_prefix.device

    def reset_suffix(self, prefix_len: Optional[int] = None) -> None:
        if prefix_len is not None:
            self.prefix_len = int(prefix_len)
        self.keys = self._k_buf[:, :, :self.prefix_len]
        self.values = self._v_buf[:, :, :self.prefix_len]

    def get_seq_length(self) -> int:
        return int(self.keys.shape[-2])

    def get_max_cache_shape(self) -> int:
        return int(self._k_buf.shape[-2])

    def get_mask_sizes(self, cache_position: torch.Tensor) -> Tuple[int, int]:
        return self.get_seq_length() + int(cache_position.shape[0]), 0

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None):
        new_len = int(key_states.shape[-2])
        end = self.prefix_len + new_len
        if end > self._k_buf.shape[-2]:
            k_new = torch.empty(
                (*self._k_buf.shape[:-2], end, self._k_buf.shape[-1]),
                dtype=self._k_buf.dtype,
                device=self._k_buf.device,
            )
            v_new = torch.empty(
                (*self._v_buf.shape[:-2], end, self._v_buf.shape[-1]),
                dtype=self._v_buf.dtype,
                device=self._v_buf.device,
            )
            k_new[:, :, :self.prefix_len].copy_(self._k_buf[:, :, :self.prefix_len])
            v_new[:, :, :self.prefix_len].copy_(self._v_buf[:, :, :self.prefix_len])
            self._k_buf, self._v_buf = k_new, v_new
        self._k_buf[:, :, self.prefix_len:end].copy_(key_states)
        self._v_buf[:, :, self.prefix_len:end].copy_(value_states)
        self.keys = self._k_buf[:, :, :end]
        self.values = self._v_buf[:, :, :end]
        return self.keys, self.values


class _StaticSuffixCache(_HFCacheBase):
    """Fixed-prefix KV cache compatible with transformers Cache APIs for zero-cat ODE denoising."""

    def __init__(self, key_prefix_list: List[torch.Tensor], value_prefix_list: List[torch.Tensor], max_suffix_len: int):
        self.layers = [
            _StaticSuffixLayer(k, v, max_suffix_len) for k, v in zip(key_prefix_list, value_prefix_list)
        ]

    @property
    def key_cache(self) -> List[torch.Tensor]:
        return [layer.keys for layer in self.layers]

    @property
    def value_cache(self) -> List[torch.Tensor]:
        return [layer.values for layer in self.layers]

    def reset_suffix(self, prefix_len: Optional[int] = None) -> None:
        for layer in self.layers:
            layer.reset_suffix(prefix_len)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_cache_shape(self, layer_idx: int = 0) -> Optional[int]:
        if layer_idx >= len(self.layers):
            return None
        return self.layers[layer_idx].get_max_cache_shape()

    def get_max_length(self) -> Optional[int]:
        return self.get_max_cache_shape(0)

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> Tuple[int, int]:
        return self.layers[layer_idx].get_mask_sizes(cache_position)

    def __len__(self) -> int:
        return len(self.layers)


def _wrap_static_suffix_cache(past_key_values, cached_len: int, max_suffix_len: int):
    """Wrap a real tensor-backed HF KV cache into _StaticSuffixCache; pass mocks through unchanged."""
    if past_key_values is None or isinstance(past_key_values, _StaticSuffixCache):
        return past_key_values
    keys: List[torch.Tensor] = []
    values: List[torch.Tensor] = []
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if not (torch.is_tensor(k) and torch.is_tensor(v) and k.ndim == 4 and v.ndim == 4 and k.shape[-2] >= cached_len):
                return past_key_values
            keys.append(k[:, :, :cached_len])
            values.append(v[:, :, :cached_len])
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            if not (torch.is_tensor(k) and torch.is_tensor(v) and k.ndim == 4 and v.ndim == 4 and k.shape[-2] >= cached_len):
                return past_key_values
            keys.append(k[:, :, :cached_len])
            values.append(v[:, :, :cached_len])
    else:
        return past_key_values
    if not keys:
        return past_key_values
    return _StaticSuffixCache(keys, values, max_suffix_len=max_suffix_len)


@dataclass
class DrivingBatch:
    images: torch.Tensor
    image_masks: Dict[str, torch.Tensor]
    tokenized_prompt: torch.Tensor
    tokenized_prompt_mask: torch.Tensor
    command: Optional[torch.Tensor]
    ego_status: Optional[torch.Tensor]
    view_token_ids: Optional[torch.Tensor] = None
    traj_answer_ids: Optional[torch.Tensor] = None
    traj_answer_mask: Optional[torch.Tensor] = None
    traj_labels: Optional[torch.Tensor] = None
    traj_answer_lens: Optional[List[int]] = None
    prompt_lens: Optional[List[int]] = None
    coc_answer_ids: Optional[torch.Tensor] = None
    coc_answer_mask: Optional[torch.Tensor] = None
    coc_labels: Optional[torch.Tensor] = None
    coc_answer_lens: Optional[List[int]] = None
    target_points: Optional[torch.Tensor] = None

class QwenConfig:
    def __init__(self, head_dim, hidden_size, intermediate_size, num_attention_heads, num_hidden_layers, num_key_value_heads):
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads


def get_qwen_config(variant: str) -> QwenConfig:
    num_hidden_layers = int(variant.split('_')[-1][:-1])
    if variant.startswith("qwen3_vl_8b"):
        return QwenConfig(
            head_dim=128,
            hidden_size=4096,
            intermediate_size=12288,
            num_attention_heads=32,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=8,
        )
    elif variant.startswith("qwen3_vl"):
        return QwenConfig(
            head_dim=128,
            hidden_size=2048,
            intermediate_size=6144,
            num_attention_heads=16,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=8,
        )
    elif variant.startswith("qwen3_8b_expert"):
        return QwenConfig(
            head_dim=128,
            hidden_size=4096,
            intermediate_size=2048,
            num_attention_heads=32,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=8,
        )
    elif variant.startswith("qwen3"):
        return QwenConfig(
            head_dim=128,
            hidden_size=1024,
            intermediate_size=2048,
            num_attention_heads=16,
            num_hidden_layers=num_hidden_layers,
            num_key_value_heads=8,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

def _delta_stats_for(head, device: torch.device, dtype: torch.dtype):
    """Cached (delta_mean, delta_std) tensors per (device, dtype); works even on mixins/fixtures."""
    cache = getattr(head, "_delta_stats_cache", None)
    if cache is None:
        cache = {}
        head._delta_stats_cache = cache
    mean_key = tuple(float(v) for v in head.delta_mean)
    std_key = tuple(float(v) for v in head.delta_std)
    key = (device, dtype, mean_key, std_key)
    cached = cache.get(key)
    if cached is None:
        mu = torch.tensor(head.delta_mean, device=device, dtype=dtype)
        std = torch.tensor(head.delta_std, device=device, dtype=dtype)
        cached = (mu, std)
        if len(cache) >= 16:
            cache.clear()
        cache[key] = cached
    return cached


@HEADS.register_module()
class QwenVL3APlanningHead(LeadPlanningMixin, nn.Module):
    def __init__(
        self,
        pretrained_path,
        vlm_variant: Literal["2b", "8b"] = "2b",
        action_dim: int = 2,
        action_horizon: int = 6,
        pose_interval: float = 0.5,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        time_beta_alpha: float = 1.5,
        time_beta_beta: float = 1.0,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        num_sample_steps: int = 10,
        enable_knowledge_insulation: bool = False,
        ar_loss_weight: float = 0.1,
        train_vlm: bool = False,
        enable_traj_ar: bool = False,
        traj_ar_loss_weight: float = 0.1,
        traj_ar_target: Literal["waypoint", "raw_delta", "norm_delta"] = "waypoint",
        loss_planning: Optional[dict] = None,
        occ_loss_weight: float = 1.0,
        collision_loss_weight: float = 0.0,
        map_bound_loss_weight: float = 0.0,
        map_dir_loss_weight: float = 0.0,
        map_bound_dis_thresh: float = 1.0,
        map_dir_dis_thresh: float = 2.0,
        x_min: float = -13.97,
        x_max: float = 11.77,
        y_min: float = -2.02,
        y_max: float = 55.79,
        occ_aux_loss_weight: float = 1.0,
        occ_aux_layers_1based: Optional[List[int]] = None,
        attn_implementation: Literal["eager", "sdpa", "flex"] = "flex",
        inference_attn_impl: Literal["eager", "sdpa"] = "eager",
        unified_decoder_cfg: dict = None,
        occworld_vae_config: Optional[dict] = None,
        occworld_vae_path: Optional[str] = None,
        with_depth_supervision: bool = False,
        depth_loss_weight: float = 0.2,
        num_depth_bins: int = 80,
        depth_range: tuple = (1.0, 60.0),
        depth_supervision_source: Literal["input", "output"] = "input",
        feature_source: Literal["raw", "deepstack"] = "deepstack",
        feat_grad: Optional[bool] = None,
        use_tau0_pred: bool = False,
        vlm_fusion_cfg: Optional[dict] = None,
        feature_fusion_cfg: Optional[dict] = None,
        vlm_grad_scale: float = 1.0,
        lora_cfg: Optional[dict] = None,
        peft_cfg: Optional[dict] = None,
        visual_lora_cfg: Optional[dict] = None,
        visual_wasp_cfg: Optional[dict] = None,
        visual_projector_wasp_cfg: Optional[dict] = None,
        canbus_sft_prompt: bool = False,
        coc_language_prompt: bool = False,
        coc_jsonl_path: Optional[str] = None,
        lora_merge_save_dir: Optional[str] = None,
        driving_deepstack: bool = False,
        view_tokens: Optional[List[str]] = None,
        command_prompts: Optional[List[str]] = None,
        prefix_max_len: Optional[int] = None,
        gradient_checkpointing: bool = True,
        cache_frozen_prefix: bool = False,
        delta_mean: Tuple[float, float] = (0.0233, 2.2707),
        delta_std: Tuple[float, float] = (0.3427, 1.8668),
        coordinate_frame: str = "nuscenes_lidar",
        prompt_style: str = "nuscenes",
        use_hist_traj: bool = True,
        use_occ_tokens: bool = True,
        detach_plan_geometry: bool = False,
        summed_planning_loss: bool = False,
        official_command_text: bool = False,
        official_attention_mask: bool = False,
        perception_first_token_boundary: bool = True,
        compile_feature_fusion: bool = False,
        cast_inference_mask: bool = True,
        processor_use_fast: Optional[bool] = None,
        cast_stream_dtype: bool = False,
        shared_runtime=None,
        hf_attn_impl: Literal["sdpa", "eager", "flash_attention_2"] = "flash_attention_2",
        lead_route_mode: str = "regression",
        lead_route_arc_lengths: Optional[List[float]] = None,
        lead_route_angle_mean: Optional[List[float]] = None,
        lead_route_angle_std: Optional[List[float]] = None,
        lead_route_consistency_weight: float = 0.1,
        lead_inference_seed: Optional[int] = 0,
        flow_noise_temperature: float = 1.0,
        b2d_speed_only_status: bool = False,
        train_pred_ego_status_prob: float = 0.0,
        flow_num_noise_draws: int = 1,
        lead_tp_empty_prob: float = 0.0,
        lead_flow_decoupled_mask: bool = False,
        lead_fp32_speed_proj: bool = False,
        vision_chunk_size: int = 6,
        **kwargs,
    ):
        """view_tokens name the cameras in the order `img` stacks them; command_prompts are the prompt texts of the
        command ids; delta_mean / delta_std normalize the per-step trajectory deltas of the training data.
        prompt_style nuscenes / b2d are the official prompts (Bench2Drive has no history text); use_hist_traj adds the
        history token the nuScenes suffix has and Bench2Drive does not."""
        super().__init__()
        if hf_attn_impl not in ("sdpa", "eager", "flash_attention_2"):
            raise ValueError(f"hf_attn_impl must be sdpa, eager, or flash_attention_2; got {hf_attn_impl!r}")
        self.hf_attn_impl = hf_attn_impl
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.pose_interval = float(pose_interval)
        if self.action_horizon <= 0 or not math.isfinite(self.pose_interval) or self.pose_interval <= 0:
            raise ValueError("action_horizon and pose_interval must be positive and finite")
        self.view_token_str_list = list(view_tokens or NUSCENES_VIEW_TOKENS)
        self._num_views = len(self.view_token_str_list)
        self.command_prompts = list(command_prompts or _NAV_CMD_FIXED.values())
        self.num_commands = len(self.command_prompts)
        self.prefix_max_len = prefix_max_len
        self.delta_mean = tuple(float(v) for v in delta_mean)
        self.delta_std = tuple(float(v) for v in delta_std)
        self.coordinate_frame = coordinate_frame
        self.prompt_style = prompt_style
        self.is_lead = prompt_style == "lead"
        self.lead_route_mode = lead_route_mode
        self.lead_route_flow = bool(self.is_lead and lead_route_mode == "flow_matching")
        self.lead_route_arc_lengths = lead_route_arc_lengths
        self.lead_route_angle_mean = lead_route_angle_mean
        self.lead_route_angle_std = lead_route_angle_std
        self.lead_route_consistency_weight = float(lead_route_consistency_weight)
        self.lead_inference_seed = None if lead_inference_seed is None else int(lead_inference_seed)
        if (isinstance(flow_noise_temperature, bool)
                or not math.isfinite(float(flow_noise_temperature))
                or float(flow_noise_temperature) < 0.0):
            raise ValueError("flow_noise_temperature must be finite and non-negative")
        self.flow_noise_temperature = float(flow_noise_temperature)
        if type(b2d_speed_only_status) is not bool:
            raise ValueError("b2d_speed_only_status must be a boolean")
        if b2d_speed_only_status and prompt_style != "b2d":
            raise ValueError("b2d_speed_only_status requires prompt_style='b2d'")
        self.b2d_speed_only_status = b2d_speed_only_status
        if (isinstance(train_pred_ego_status_prob, bool)
                or not math.isfinite(float(train_pred_ego_status_prob))
                or not (0.0 <= float(train_pred_ego_status_prob) <= 1.0)):
            raise ValueError("train_pred_ego_status_prob must be finite and in [0.0, 1.0]")
        self.train_pred_ego_status_prob = float(train_pred_ego_status_prob)
        if (isinstance(flow_num_noise_draws, bool)
                or not isinstance(flow_num_noise_draws, int)
                or flow_num_noise_draws < 1):
            raise ValueError("flow_num_noise_draws must be an integer >= 1")
        self.flow_num_noise_draws = int(flow_num_noise_draws)
        if self.flow_num_noise_draws > 1 and (attn_implementation == "flex" or official_attention_mask):
            raise ValueError(
                "flow_num_noise_draws > 1 requires attn_implementation='eager' or 'sdpa' "
                "and official_attention_mask=False"
            )
        if (isinstance(lead_tp_empty_prob, bool)
                or not math.isfinite(float(lead_tp_empty_prob))
                or not (0.0 <= float(lead_tp_empty_prob) <= 1.0)):
            raise ValueError("lead_tp_empty_prob must be finite and in [0.0, 1.0]")
        if float(lead_tp_empty_prob) > 0.0 and not self.is_lead:
            raise ValueError("lead_tp_empty_prob is supported only when prompt_style='lead'")
        self.lead_tp_empty_prob = float(lead_tp_empty_prob)
        if type(lead_flow_decoupled_mask) is not bool:
            raise ValueError("lead_flow_decoupled_mask must be a boolean")
        if lead_flow_decoupled_mask and (
                not self.lead_route_flow or attn_implementation == "flex" or official_attention_mask):
            raise ValueError(
                "lead_flow_decoupled_mask requires prompt_style='lead', lead_route_mode='flow_matching', "
                "attn_implementation in ('eager', 'sdpa'), and official_attention_mask=False"
            )
        self.lead_flow_decoupled_mask = lead_flow_decoupled_mask
        if type(lead_fp32_speed_proj) is not bool:
            raise ValueError("lead_fp32_speed_proj must be a boolean")
        if lead_fp32_speed_proj and not self.is_lead:
            raise ValueError("lead_fp32_speed_proj is supported only when prompt_style='lead'")
        self.lead_fp32_speed_proj = lead_fp32_speed_proj
        if self.lead_route_flow and (attn_implementation == "flex" or official_attention_mask):
            raise ValueError(
                "LEAD flow_matching route mode requires attn_implementation='eager' or 'sdpa' "
                "and official_attention_mask=False"
            )
        self.use_hist_traj = use_hist_traj
        self.use_occ_tokens = use_occ_tokens
        self.detach_plan_geometry = detach_plan_geometry
        self.summed_planning_loss = summed_planning_loss
        self.official_command_text = official_command_text
        self.official_attention_mask = bool(official_attention_mask)
        if type(perception_first_token_boundary) is not bool:
            raise ValueError("perception_first_token_boundary must be a boolean")
        self.perception_first_token_boundary = perception_first_token_boundary
        self.cast_inference_mask = cast_inference_mask
        self.system_prompt, self.user_prompt_template = select_prompts(prompt_style, action_horizon)
        if self.b2d_speed_only_status:
            self.user_prompt_template = B2D_SPEED_ONLY_USER_PROMPT_TEMPLATE
        self.time_beta_alpha = time_beta_alpha
        self.time_beta_beta = time_beta_beta
        self.min_period = min_period
        self.max_period = max_period
        self.num_sample_steps = num_sample_steps

        assert not (enable_knowledge_insulation and not enable_traj_ar), \
            "enable_knowledge_insulation=True requires enable_traj_ar=True"
        if coc_language_prompt and enable_traj_ar:
            raise ValueError("CoC language prompting and trajectory AR cannot share one answer segment")
        self.enable_knowledge_insulation = enable_knowledge_insulation
        self._inference_attn_impl = inference_attn_impl
        self.ar_loss_weight = ar_loss_weight
        self.canbus_sft_prompt = canbus_sft_prompt
        self.coc_language_prompt = coc_language_prompt
        self.coc_jsonl_path = str(coc_jsonl_path) if coc_jsonl_path else ""
        # Training labels are loaded lazily: inference needs the CoC prompt, not the local training annotation file.
        self.coc_by_token = None
        self._wasp_loss_weight = float(peft_cfg.get("wasp_loss_weight", peft_cfg.get("beta", 0.01))) if peft_cfg and str(peft_cfg.get("type", "wasp")).lower() == "wasp" else 0.0
        self._visual_wasp_loss_weight = float(visual_wasp_cfg.get("wasp_loss_weight", visual_wasp_cfg.get("beta", 0.01))) if visual_wasp_cfg else 0.0
        self.train_vlm = train_vlm
        self.enable_traj_ar = enable_traj_ar
        self.traj_ar_loss_weight = traj_ar_loss_weight
        assert traj_ar_target in ("waypoint", "raw_delta", "norm_delta"), \
            f"traj_ar_target must be one of waypoint/raw_delta/norm_delta, got {traj_ar_target}"
        self.traj_ar_target = traj_ar_target
        self.occ_loss_weight = occ_loss_weight
        self.collision_loss_weight = collision_loss_weight
        self.collision_loss_fn = CollisionLoss(weight=1.0) if collision_loss_weight > 0 else None

        self.map_bound_loss_weight = map_bound_loss_weight
        self.map_bound_loss_fn = (
            GTMapBoundLoss(dis_thresh=map_bound_dis_thresh, weight=1.0)
            if map_bound_loss_weight > 0 else None
        )
        self.map_dir_loss_weight = map_dir_loss_weight
        self.map_dir_loss_fn = (
            GTMapDirectionLoss(dis_thresh=map_dir_dis_thresh, weight=1.0)
            if map_dir_loss_weight > 0 else None
        )

        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)

        self.occ_aux_loss_weight = occ_aux_loss_weight
        if occ_aux_layers_1based is None:
            occ_aux_layers_1based = [4, 14, 24]
        self.occ_aux_layers = [int(x) - 1 for x in occ_aux_layers_1based]

        self.loss_planning = build_loss(loss_planning) if loss_planning is not None else None
        if self.loss_planning is not None and hasattr(self.loss_planning, "delta_mu"):
            # the hybrid waypoint term denormalizes with the same stats as norm_delta (the profile's frame)
            self.loss_planning.delta_mu.copy_(torch.tensor(self.delta_mean, dtype=self.loss_planning.delta_mu.dtype))
            self.loss_planning.delta_std.copy_(torch.tensor(self.delta_std, dtype=self.loss_planning.delta_std.dtype))

        self.use_tau0_pred = False

        if vlm_variant == "8b":
            qwen3_vl_cfg = get_qwen_config('qwen3_vl_8b_36l')
            perception_expert_cfg = get_qwen_config('qwen3_8b_expert_36l')
            action_expert_cfg = get_qwen_config('qwen3_8b_expert_36l')
        else:
            qwen3_vl_cfg = get_qwen_config('qwen3_vl_28l')
            perception_expert_cfg = get_qwen_config('qwen3_28l')
            action_expert_cfg = get_qwen_config('qwen3_28l')

        self.lora_merge_save_dir = lora_merge_save_dir

        if shared_runtime is None:
            self.qwen3_vl_with_expert = Qwen3VLWithExpertModel(
                qwen3_vl_cfg,
                perception_expert_cfg,
                action_expert_cfg,
                pretrained_path,
                precision=dtype,
                train_vlm=train_vlm,
                lora_cfg=lora_cfg,
                peft_cfg=peft_cfg,
                visual_lora_cfg=visual_lora_cfg,
                visual_wasp_cfg=visual_wasp_cfg,
                visual_projector_wasp_cfg=visual_projector_wasp_cfg,
                # registers its six view tokens before selecting the three LEAD camera inputs.
                view_tokens=NUSCENES_VIEW_TOKENS if self.is_lead else self.view_token_str_list,
                processor_use_fast=processor_use_fast,
            )
            self.qwen3_vl_with_expert.cast_stream_dtype = cast_stream_dtype
            self.qwen3_vl_with_expert.vision_chunk_size = max(1, int(vision_chunk_size))
        else:
            # The multi-profile policy owns this shared model once; register only the private heads here.
            object.__setattr__(self, "qwen3_vl_with_expert", shared_runtime)

        self.attn_implementation = attn_implementation
        self.qwen3_vl_with_expert._vla_attn_impl = self.attn_implementation

        if occworld_vae_config is None:
            raise ValueError("occworld_vae_config must be provided via config.")
        if occworld_vae_path is None:
            raise ValueError("occworld_vae_path must be provided via config.")

        if unified_decoder_cfg is None:
            raise ValueError("unified_decoder_cfg must be provided via config.")

        self.embed_dims = unified_decoder_cfg.get("embed_dims", 256)
        self.vlm_hidden_size = perception_expert_cfg.hidden_size

        self.num_det_queries = unified_decoder_cfg.get("det_instance_bank", {}).get("num_anchor", 900)
        self.num_map_queries = unified_decoder_cfg.get("map_instance_bank", {}).get("num_anchor", 100)
        self.num_occ_queries = 625

        self.with_motion = "motion" in unified_decoder_cfg.get("task_select", [])

        if self.with_motion:
            self.num_motion_queries = unified_decoder_cfg.get("motion_instance_bank", {}).get("num_anchor", 900)
            self.motion_proj_up = nn.Linear(self.embed_dims, self.vlm_hidden_size)
            self.motion_proj_down = nn.Linear(self.vlm_hidden_size, self.embed_dims)
        else:
            self.num_motion_queries = 0
            self.motion_proj_up = None
            self.motion_proj_down = None

        self.ego_status_dim = unified_decoder_cfg.get("ego_refine_layer", {}).get("status_dims", 10)

        self.det_proj_up = nn.Linear(self.embed_dims, self.vlm_hidden_size)
        self.map_proj_up = nn.Linear(self.embed_dims, self.vlm_hidden_size)

        self.det_proj = nn.Linear(self.vlm_hidden_size, self.embed_dims)
        self.map_proj = nn.Linear(self.vlm_hidden_size, self.embed_dims)

        self.ego_proj_up = nn.Linear(self.embed_dims, self.vlm_hidden_size)
        self.ego_proj_down = nn.Linear(self.vlm_hidden_size, self.embed_dims)

        vision_hidden_size = self.qwen3_vl_with_expert.qwen3_vl.config.vision_config.hidden_size
        self.feature_source = feature_source

        if feat_grad is None:
            raise ValueError("feat_grad must be provided via config.")
        self.feat_grad = bool(feat_grad)

        if self.feature_source == "raw":
            proj_input_dim = vision_hidden_size
            num_proj_layers = 4
        elif self.feature_source == "deepstack":
            proj_input_dim = vision_hidden_size * 2
            num_proj_layers = 3
        else:
            raise ValueError(f"Unknown feature_source: {feature_source}")

        self.num_feature_scales = num_proj_layers

        self.feature_map_proj = nn.ModuleList([
            nn.Linear(proj_input_dim, self.embed_dims)
            for _ in range(num_proj_layers)
        ])

        self.fusion_weight_generators = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(self.embed_dims, num_proj_layers),
                nn.Softmax(dim=-1)
            ) for _ in range(num_proj_layers)
        ])
        self.num_occ_queries = 625
        self.occ_queries = nn.Parameter(torch.randn(1, self.num_occ_queries, self.vlm_hidden_size)) if use_occ_tokens else None

        self.with_depth_supervision = with_depth_supervision
        self.depth_loss_weight = depth_loss_weight
        self.num_depth_bins = num_depth_bins
        self.depth_range = depth_range
        self.depth_supervision_source = depth_supervision_source

        if self.with_depth_supervision:
            self.depth_net = DenseDepthNet(
                embed_dims=self.embed_dims,
                in_channels=qwen3_vl_cfg.hidden_size,
                num_depth_layers=1,
                equal_focal=100,
                max_depth=60,
                loss_weight=depth_loss_weight,
            )

        if unified_decoder_cfg is None:
            raise ValueError("unified_decoder_cfg is required. Legacy det_vla_head/map_vla_head are no longer supported.")

        self.unified_decoder = build_head(unified_decoder_cfg)
        self.use_deformable_func = any(getattr(m, "use_deformable_func", False) for m in self.unified_decoder.modules())

        self.occ_decoder = OccLatentDecoder(
            qwen_dim=perception_expert_cfg.hidden_size,
            occworld_vae_config=occworld_vae_config,
            pretrained_vae_path=occworld_vae_path,
        ) if use_occ_tokens else None
        self.action_in_proj = nn.Linear(action_dim, action_expert_cfg.hidden_size)
        self.action_out_proj = nn.Linear(action_expert_cfg.hidden_size, action_dim)

        status_in_features = self.num_commands + self.ego_status_dim

        self.status_mlp = None if self.is_lead else Mlp(
            in_features=status_in_features,
            hidden_features=action_expert_cfg.hidden_size,
            out_features=action_expert_cfg.hidden_size,
            norm_layer=nn.LayerNorm,
        )

        self.hist_traj_steps = 4
        self.hist_traj_dim = 2
        self.hist_traj_encoder = Mlp(
            in_features=self.hist_traj_steps * self.hist_traj_dim,
            hidden_features=action_expert_cfg.hidden_size,
            out_features=action_expert_cfg.hidden_size,
            norm_layer=nn.LayerNorm,
        ) if use_hist_traj else None

        self.action_time_mlp_in = nn.Linear(2 * action_expert_cfg.hidden_size, action_expert_cfg.hidden_size)
        self.action_time_mlp_out = nn.Linear(action_expert_cfg.hidden_size, action_expert_cfg.hidden_size)

        if dtype == "bfloat16":
            target_dtype = torch.bfloat16
        elif dtype == "float32":
            target_dtype = torch.float32
        else:
            target_dtype = torch.float16

        self.action_in_proj.to(target_dtype)
        if self.is_lead:
            self._init_lead_planning(action_expert_cfg.hidden_size, target_dtype)
        else:
            self.status_mlp.to(target_dtype)
        if self.hist_traj_encoder is not None:
            self.hist_traj_encoder.to(target_dtype)
        self.action_time_mlp_in.to(target_dtype)
        self.action_time_mlp_out.to(target_dtype)

        self.det_proj_up.to(target_dtype)
        self.det_proj.to(target_dtype)
        self.map_proj_up.to(target_dtype)
        self.map_proj.to(target_dtype)
        self.ego_proj_up.to(target_dtype)
        self.ego_proj_down.to(target_dtype)
        if self.motion_proj_up is not None:
            self.motion_proj_up.to(target_dtype)
        if self.motion_proj_down is not None:
            self.motion_proj_down.to(target_dtype)

        self.unified_decoder.to(target_dtype)
        self.feature_map_proj.to(target_dtype)
        self.fusion_weight_generators.to(target_dtype)

        if hasattr(self.qwen3_vl_with_expert.qwen3_vl, 'lm_head'):
            self.qwen3_vl_with_expert.qwen3_vl.lm_head.requires_grad_(False)

        self._use_gradient_checkpointing = gradient_checkpointing
        self.cache_frozen_prefix = cache_frozen_prefix  # see _forward_frozen_prefix
        if gradient_checkpointing:
            self.gradient_checkpointing_enable()
        else:
            self.gradient_checkpointing_disable()

        self.vlm_grad_scale = vlm_grad_scale
        self.driving_deepstack = driving_deepstack

        self.view_token_ids = None

        self._cached_block_mask = None
        self._cached_block_mask_key = None
        self._cached_q_len_rounded = None
        self._delta_stats_cache = {}
        self._view_token_ids_py = None
        self._nl_id = None
        self._vision_prefix_cache = {}
        if compile_feature_fusion:
            # The compiled reduction rounds at different points from successive eager BF16 operations.
            self.adaptive_feature_fusion = torch.compile(
                self.adaptive_feature_fusion, mode="default", fullgraph=False, dynamic=True
            )

    def _get_view_token_ids(self, device):
        if self.view_token_ids is None:
            tokenizer = self.qwen3_vl_with_expert.processor.tokenizer
            vocab = tokenizer.get_vocab()
            missing = [token for token in self.view_token_str_list if token not in vocab]
            if missing:
                if getattr(self.qwen3_vl_with_expert, "shared_view_tokens", False):
                    raise RuntimeError(f"shared Qwen vocabulary was not initialized with profile tokens: {missing}")
                tokenizer.add_tokens(missing)
                self.qwen3_vl_with_expert.qwen3_vl.resize_token_embeddings(len(tokenizer))
            ids = [tokenizer.convert_tokens_to_ids(token) for token in self.view_token_str_list]
            self._view_token_ids_py = [int(v) for v in ids]
            self.view_token_ids = torch.tensor(ids, dtype=torch.long, device=device)
        return self.view_token_ids.to(device)

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing_enabled = True
        gc_kwargs = {"use_reentrant": False}
        self.qwen3_vl_with_expert.qwen3_vl.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gc_kwargs
        )
        self.qwen3_vl_with_expert.qwen3_vl.visual.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gc_kwargs
        )
        self.qwen3_vl_with_expert.qwen3_perception_expert.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gc_kwargs
        )
        self.qwen3_vl_with_expert.qwen3_action_expert.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gc_kwargs
        )

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing_enabled = False
        self.qwen3_vl_with_expert.qwen3_vl.language_model.gradient_checkpointing_disable()
        self.qwen3_vl_with_expert.qwen3_vl.visual.gradient_checkpointing_disable()
        self.qwen3_vl_with_expert.qwen3_perception_expert.gradient_checkpointing_disable()
        self.qwen3_vl_with_expert.qwen3_action_expert.gradient_checkpointing_disable()

    def merge_and_save_lora(self, save_dir: Optional[str] = None) -> None:
        target = save_dir or self.lora_merge_save_dir
        if target is None:
            logging.warning(
                "[LoRA] merge_and_save_lora called but no save_dir configured. "
                "Set lora_merge_save_dir in the config or pass it explicitly."
            )
            return
        self.qwen3_vl_with_expert.merge_and_save_lora(target)

    def _apply_checkpoint(self, func, *args, **kwargs):
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(func, *args, use_reentrant=False, **kwargs)
        return func(*args, **kwargs)

    def _project_action_output(self, suffix_out):
        # The flow projection computes in FP32 even when DDP stores its parameters in BF16.
        projection = self.action_out_proj
        bias = projection.bias
        return F.linear(suffix_out.float(), projection.weight.float(), None if bias is None else bias.float())

    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def _official_flex_attention_mask(self, prefix_len, perception_len, suffix_len, batch_size, device,
                                      prompt_only_len=-1):
        """Dense boolean equivalent of main's Flex mask; it intentionally ignores all padding flags."""
        prefix_end = int(prefix_len)
        perception_end = prefix_end + int(perception_len)
        total_len = perception_end + int(suffix_len)
        query = torch.arange(total_len, device=device)[:, None]
        key = torch.arange(total_len, device=device)[None, :]
        in_range = (query < total_len) & (key < total_len)
        q_prefix = query < prefix_end
        q_perception = (query >= prefix_end) & (query < perception_end)
        q_suffix = query >= perception_end
        answer_key = ((key >= int(prompt_only_len)) & (key < prefix_end)
                      if prompt_only_len >= 0 else torch.zeros_like(key, dtype=torch.bool))
        prefix = q_prefix & (key <= query)
        perception = q_perception & (key < perception_end) & ~answer_key
        suffix = q_suffix & ~answer_key
        mask = in_range & (prefix | perception | suffix)
        return mask.unsqueeze(0).expand(int(batch_size), -1, -1)

    @staticmethod
    def _build_custom_suffix_2d_mask(
        suffix_pad_masks: torch.Tensor,
        suffix_att_masks: torch.Tensor,
        *,
        stable_len: int,
        draw_len: int,
        num_draws: int,
        lead_decoupled: bool = False,
    ) -> torch.Tensor:
        """Build exact [B, S, S] boolean suffix self-attention mask for sequence-packed multi-draw and/or LEAD decoupling.

        - Stable tokens [0:stable_len] attend only within [0:stable_len] via standard block-causal marks.
        - Draw d tokens [stable_len + d*draw_len : stable_len + (d+1)*draw_len] attend ONLY to valid stable tokens
          plus their OWN draw block (strict zero cross-draw attention when num_draws > 1).
        - Under lead_decoupled=True (LEAD flow_matching, stable_len=6, draw_len=18):
            * RouteFlow [0:10] attends to stable[0:6] (incl. 3 TPs at 2:5) + RouteFlow (NOT TrajFlow).
            * TrajFlow [10:18] attends to stable[0:2], stable[5] (NOT 3 TPs at 2:5) + RouteFlow + TrajFlow.
        """
        bsz, suffix_len = suffix_pad_masks.shape
        expected_len = stable_len + num_draws * draw_len
        if suffix_len != expected_len:
            raise ValueError(
                f"custom suffix mask length mismatch: got {suffix_len}, expected {stable_len} + {num_draws}*{draw_len}"
            )
        device = suffix_pad_masks.device
        mask = torch.zeros((bsz, suffix_len, suffix_len), dtype=torch.bool, device=device)
        if stable_len > 0:
            stable_2d = make_att_2d_masks(suffix_pad_masks[:, :stable_len], suffix_att_masks[:, :stable_len])
            mask[:, :stable_len, :stable_len] = stable_2d
        for d in range(num_draws):
            s = stable_len + d * draw_len
            e = s + draw_len
            if stable_len > 0:
                mask[:, s:e, :stable_len] = True
            mask[:, s:e, s:e] = True
            if lead_decoupled:
                if stable_len != N_FLOW_STABLE or draw_len != N_FLOW_JOINT:
                    raise ValueError("lead_flow_decoupled_mask requires LEAD flow layout (stable=6, draw=18)")
                r_end = s + N_ROUTE
                # RouteFlow does not attend to TrajFlow; TrajFlow does not attend to TP tokens [2:5].
                mask[:, s:r_end, r_end:e] = False
                mask[:, r_end:e, 2:5] = False
        pad_2d = suffix_pad_masks[:, None, :].bool() & suffix_pad_masks[:, :, None].bool()
        return mask & pad_2d

    def _training_attention_masks(self, prefix_pad_masks, prefix_att_masks, perception_pad_masks,
                                  perception_att_masks, suffix_pad_masks, suffix_att_masks, prompt_only_len=-1,
                                  custom_suffix_2d=None):
        if not self.official_attention_mask:
            pad_masks = torch.cat([prefix_pad_masks, perception_pad_masks, suffix_pad_masks], dim=1)
            att_masks = torch.cat([prefix_att_masks, perception_att_masks, suffix_att_masks], dim=1)
            att_2d = make_att_2d_masks(pad_masks, att_masks)
            if custom_suffix_2d is not None:
                prefix_percep_len = prefix_pad_masks.shape[1] + perception_pad_masks.shape[1]
                att_2d[:, prefix_percep_len:, prefix_percep_len:] = custom_suffix_2d
            return att_2d
        return self._official_flex_attention_mask(
            prefix_pad_masks.shape[1], perception_pad_masks.shape[1], suffix_pad_masks.shape[1],
            prefix_pad_masks.shape[0], prefix_pad_masks.device, prompt_only_len,
        )

    def _frozen_prefix_attention_mask(self, prefix_pad_masks, prefix_att_masks, dtype):
        if self.official_attention_mask or bool(prefix_pad_masks.all()):
            return None  # causal prefix; official mode also keeps PAD states in the cache
        return self._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks)).to(dtype)

    def _inference_mask(self, att_2d_masks, dtype):
        """nuScenes casts the additive mask to the activation dtype; Bench2Drive leaves it in fp32, so the
        large negative stays finite instead of becoming -inf in bf16."""
        mask = self._prepare_attention_masks_4d(att_2d_masks)
        return mask.to(dtype) if self.cast_inference_mask else mask

    def _nav_command_texts(self, command, batch: int):
        """Each sample's command text. official_command_text reproduces the official heads, which do
        `command.view(-1)` on the one-hot and read the first `batch` entries, so sample i's text is not sample i's
        command once the one-hot is wider than 1 (an index is expanded to that one-hot first)."""
        if command is None:
            ids = [2] * batch
        elif not self.official_command_text:
            ids = (command.argmax(-1) if command.dim() == 2 and command.shape[-1] > 1 else command.reshape(-1)).tolist()
        else:
            cmd = command
            if cmd.dim() == 1 or cmd.shape[-1] == 1:
                index = cmd.reshape(-1).long().clamp(0, self.num_commands - 1)
                one = cmd.new_zeros(index.shape[0], self.num_commands)
                one.scatter_(1, index.unsqueeze(1), 1)
                flat = one.reshape(-1).long().tolist()
            else:
                flat = cmd.reshape(-1).long().tolist()
            ids = [flat[i] if i < len(flat) else 2 for i in range(batch)]
        straight = self.command_prompts[2] if self.num_commands > 2 else self.command_prompts[-1]
        return [self.command_prompts[i] if 0 <= int(i) < self.num_commands else straight for i in ids]

    def _official_xy(self, xy: torch.Tensor) -> torch.Tensor:
        """Prompt coordinates. Official text is LiDAR axes (x right, y forward); canonical ego is x forward, y left."""
        if self.prompt_style == "nuscenes" and self.coordinate_frame == "ego":
            return torch.stack((-xy[..., 1], xy[..., 0]), dim=-1)
        return xy

    def _prefix_is_frozen(self, prefix_embs) -> bool:
        """A frozen prefix can be cached only if its queries cannot read the expert streams."""
        return (self.cache_frozen_prefix and self.training and not prefix_embs.requires_grad and not self.enable_traj_ar
                and (self.official_attention_mask or self.perception_first_token_boundary)
                and not self.enable_knowledge_insulation and self.attn_implementation != "flex"
                and not any(p.requires_grad for p in self.qwen3_vl_with_expert.qwen3_vl.language_model.parameters()))

    def _knowledge_insulation_prompt_loss(self, prefix_out, batch):
        """Main's prompt-token CE is a Bench2Drive-only term of the opt-in insulation path."""
        if not self.enable_knowledge_insulation or self.prompt_style != "b2d":
            return None

        lm_head = self.qwen3_vl_with_expert.qwen3_vl.lm_head
        lm_logits = lm_head(prefix_out)
        text_len = batch.tokenized_prompt.shape[1]
        text_logits = lm_logits[:, -text_len:, :]
        text_labels = batch.tokenized_prompt.clone()
        text_labels.masked_fill_(~batch.tokenized_prompt_mask.bool(), -100)
        shift_logits = text_logits[..., :-1, :].contiguous()
        shift_labels = text_labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def _forward_frozen_prefix(self, prefix_embs, perception_embs, suffix_embs, prefix_pad_masks, prefix_att_masks,
                               perception_pad_masks, perception_att_masks, suffix_pad_masks, suffix_att_masks,
                               position_ids, ds_embeds, visual_pos_masks, custom_suffix_2d=None):
        """Run the frozen prefix without autograd and retain its per-layer KV for the expert streams.
        Official mode uses main's causal prefix and retains PAD keys; backward and recomputation cover the
        expert tokens. The expert streams keep the configured joint segment mask."""
        vlm = self.qwen3_vl_with_expert
        vlm.qwen3_vl.language_model.config._attn_implementation = "sdpa"
        dtype = prefix_embs.dtype
        bsz, prefix_len = prefix_pad_masks.shape
        self.gradient_checkpointing_disable()  # HF drops the KV cache of a checkpointed forward
        try:
            with torch.no_grad():
                # Main's Flex prefix is causal even at PAD positions; official mode keeps their KVs available.
                prefix_mask = self._frozen_prefix_attention_mask(prefix_pad_masks, prefix_att_masks, dtype)
                (prefix_out, _, _), past_key_values, _ = vlm.forward(
                    attention_mask=prefix_mask, position_ids=position_ids[..., :prefix_len], past_key_values=None,
                    inputs_embeds=[prefix_embs, None, None], use_cache=True, deepstack_visual_embeds=ds_embeds,
                    visual_pos_masks=visual_pos_masks)
        finally:
            if self._use_gradient_checkpointing:
                self.gradient_checkpointing_enable()
        expert_pad = torch.cat([perception_pad_masks, suffix_pad_masks], dim=1)
        if self.official_attention_mask:
            full_2d = self._official_flex_attention_mask(
                prefix_len, perception_pad_masks.shape[1], suffix_pad_masks.shape[1], bsz, prefix_embs.device,
            )[:, prefix_len:, :]
        else:
            expert_2d = make_att_2d_masks(expert_pad, torch.cat([perception_att_masks, suffix_att_masks], dim=1))
            if custom_suffix_2d is not None:
                percep_len = perception_pad_masks.shape[1]
                expert_2d[:, percep_len:, percep_len:] = custom_suffix_2d
            full_2d = torch.cat([
                prefix_pad_masks[:, None, :].expand(bsz, expert_pad.shape[1], prefix_len), expert_2d,
            ], dim=2)
        (_, perception_out, suffix_out), _, _ = vlm.forward(
            attention_mask=self._prepare_attention_masks_4d(full_2d).to(dtype),
            position_ids=position_ids[..., prefix_len:], past_key_values=past_key_values,
            inputs_embeds=[None, perception_embs, suffix_embs], use_cache=False)
        return prefix_out, perception_out, suffix_out

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        t = sample_beta(self.time_beta_alpha, self.time_beta_beta, bsize, device)
        t = t * 0.999 + 0.001
        return t.to(dtype=torch.float32, device=device)

    def norm_delta(self, delta_meter: torch.Tensor) -> torch.Tensor:
        mu, std = _delta_stats_for(self, delta_meter.device, delta_meter.dtype)
        return (delta_meter - mu) / (std + 1e-6)

    def denorm_delta(self, delta_norm: torch.Tensor) -> torch.Tensor:
        mu, std = _delta_stats_for(self, delta_norm.device, delta_norm.dtype)
        return delta_norm * (std + 1e-6) + mu

    def embed_perception(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        stage1_outs: dict,
    ):
        query_select = self.unified_decoder.query_select
        motion_token_256 = stage1_outs.get('motion_token', None)

        proj_dtype = self.det_proj_up.weight.dtype

        parts_embs = []
        parts_pad  = []
        parts_att  = []
        perception_lengths = {'det': 0, 'map': 0, 'occ': 0, 'ego': 0, 'motion': 0}

        # ── det ──────────────────────────────────────────────────────────────
        if 'det' in query_select and len(stage1_outs.get('det_predictions', [])) > 0:
            det_feat   = stage1_outs['det_instance_feature']
            det_anchor = stage1_outs['det_predictions'][-1]
            det_embs   = self.det_proj_up(det_feat.to(dtype=proj_dtype))
            anchor_embed_256 = self.unified_decoder.det_anchor_encoder(det_anchor)
            anchor_embed_vlm = self.det_proj_up(anchor_embed_256.to(dtype=proj_dtype))
            det_embs = (det_embs + anchor_embed_vlm).to(dtype)
            det_n = det_embs.shape[1]
            parts_embs.append(det_embs)
            parts_pad.append(torch.ones( (batch_size, det_n), dtype=torch.bool, device=device))
            parts_att.append(torch.zeros((batch_size, det_n), dtype=torch.bool, device=device))
            perception_lengths['det'] = det_n

        # ── map ──────────────────────────────────────────────────────────────
        if 'map' in query_select and len(stage1_outs.get('map_predictions', [])) > 0:
            map_feat   = stage1_outs['map_instance_feature']
            map_anchor = stage1_outs['map_predictions'][-1]
            map_embs   = self.map_proj_up(map_feat.to(dtype=proj_dtype))
            anchor_embed_out = self.unified_decoder.map_anchor_encoder(map_anchor)
            anchor_embed_256 = anchor_embed_out[0] if isinstance(anchor_embed_out, (tuple, list)) else anchor_embed_out
            anchor_embed_vlm = self.map_proj_up(anchor_embed_256.to(dtype=proj_dtype))
            map_embs = (map_embs + anchor_embed_vlm).to(dtype)
            map_n = map_embs.shape[1]
            parts_embs.append(map_embs)
            parts_pad.append(torch.ones( (batch_size, map_n), dtype=torch.bool, device=device))
            parts_att.append(torch.zeros((batch_size, map_n), dtype=torch.bool, device=device))
            perception_lengths['map'] = map_n

        # nuScenes always inserts the 625 occupancy queries; Bench2Drive's perception stream has none
        if self.use_occ_tokens:
            occ_embs = self.occ_queries.expand(batch_size, -1, -1).to(device=device, dtype=dtype)
            occ_n = occ_embs.shape[1]
            parts_embs.append(occ_embs)
            parts_pad.append(torch.ones( (batch_size, occ_n), dtype=torch.bool, device=device))
            parts_att.append(torch.zeros((batch_size, occ_n), dtype=torch.bool, device=device))
            perception_lengths['occ'] = occ_n

        # ── ego ──────────────────────────────────────────────────────────────
        if 'ego' in query_select:
            ego_feat   = stage1_outs['ego_instance_feature']
            ego_anchor = stage1_outs.get('ego_anchor', None)
            ego_embs   = self.ego_proj_up(ego_feat.to(dtype=proj_dtype))
            if hasattr(self.unified_decoder, 'ego_anchor_encoder') and ego_anchor is not None:
                ego_anchor_embed_256 = self.unified_decoder.ego_anchor_encoder(ego_anchor)
                ego_anchor_embed_vlm = self.ego_proj_up(ego_anchor_embed_256.to(dtype=proj_dtype))
                ego_embs = (ego_embs + ego_anchor_embed_vlm).to(dtype)
            else:
                ego_embs = ego_embs.to(dtype)
            ego_n = ego_embs.shape[1]
            parts_embs.append(ego_embs)
            parts_pad.append(torch.ones( (batch_size, ego_n), dtype=torch.bool, device=device))
            parts_att.append(torch.zeros((batch_size, ego_n), dtype=torch.bool, device=device))
            perception_lengths['ego'] = ego_n

        # ── motion ───────────────────────────────────────────────────────────
        if motion_token_256 is not None:
            motion_token_vlm = self.motion_proj_up(motion_token_256.to(dtype=proj_dtype)).to(dtype)
            motion_n = motion_token_vlm.shape[1]
            parts_embs.append(motion_token_vlm)
            parts_pad.append(torch.ones( (batch_size, motion_n), dtype=torch.bool, device=device))
            parts_att.append(torch.zeros((batch_size, motion_n), dtype=torch.bool, device=device))
            perception_lengths['motion'] = motion_n

        # ── assemble ─────────────────────────────────────────────────────────
        if parts_embs:
            perception_embs      = torch.cat(parts_embs, dim=1)
            perception_pad_masks = torch.cat(parts_pad,  dim=1)
            perception_att_masks = torch.cat(parts_att,  dim=1)
            if self.perception_first_token_boundary:
                perception_att_masks[:, 0] = True
        else:
            perception_embs      = torch.empty((batch_size, 0, self.vlm_hidden_size), dtype=dtype, device=device)
            perception_pad_masks = torch.empty((batch_size, 0), dtype=torch.bool, device=device)
            perception_att_masks = torch.empty((batch_size, 0), dtype=torch.bool, device=device)

        return perception_embs, perception_pad_masks, perception_att_masks, perception_lengths

    @staticmethod
    def _trim_prefix_ids_keep_prompt_tail(prefix_ids: torch.Tensor, max_len: int, vision_prefix_len: int):
        """Keep all visual tokens first, then the most recent text tokens that fit the prefix cap."""
        if prefix_ids.shape[0] <= max_len:
            return prefix_ids
        if vision_prefix_len < 0 or vision_prefix_len > int(prefix_ids.shape[0]):
            return prefix_ids[-max_len:]
        if vision_prefix_len >= max_len:
            return prefix_ids[:max_len]
        text_budget = max_len - vision_prefix_len
        return torch.cat((prefix_ids[:vision_prefix_len], prefix_ids[vision_prefix_len:][-text_budget:]))

    def project_and_reshape_features(
        self,
        source_features,
        bsz: int,
        all_image_grids,
        feature_source: str,
    ):
        feature_maps = []

        if source_features is None:
            return feature_maps

        if not isinstance(source_features, list):
            source_features = [source_features]

        projected_features = []
        for i, feat in enumerate(source_features):
            if i < len(self.feature_map_proj):
                feat = feat.to(self.feature_map_proj[i].weight.dtype)
                feat_proj = self.feature_map_proj[i](feat)
                projected_features.append(feat_proj)
            else:
                projected_features.append(feat)

        if all_image_grids is not None and len(all_image_grids) > 0:
            cached_grid_hw = getattr(getattr(self, "qwen3_vl_with_expert", None), "_last_image_grid_hw", None)
            if cached_grid_hw is not None and cached_grid_hw[0] == id(all_image_grids):
                h_grid, w_grid = int(cached_grid_hw[1]), int(cached_grid_hw[2])
            else:
                grid0 = all_image_grids[0].tolist()
                h_grid, w_grid = int(grid0[1]), int(grid0[2])
            num_views = getattr(self, "_num_views", 6)

            for ds_feat in projected_features:
                if ds_feat.dim() != 2:
                    continue

                feat_reshaped = None

                if feature_source == "raw":
                    merge_size = 2
                    h_block = h_grid // merge_size
                    w_block = w_grid // merge_size
                    expected_tokens = bsz * num_views * h_grid * w_grid

                    if ds_feat.shape[0] == expected_tokens:
                        try:
                            feat_vis = ds_feat.view(bsz, num_views, h_block, w_block, merge_size, merge_size, -1)
                            feat_vis = feat_vis.permute(0, 1, 2, 4, 3, 5, 6)
                            feat_reshaped = feat_vis.reshape(bsz, num_views, h_grid, w_grid, -1).permute(0, 1, 4, 2, 3).contiguous()
                        except Exception:
                            feat_reshaped = None

                elif feature_source == "deepstack":
                    merge_size = 2
                    h_ds = h_grid // merge_size
                    w_ds = w_grid // merge_size
                    expected_tokens = bsz * num_views * h_ds * w_ds

                    if ds_feat.shape[0] == expected_tokens:
                        try:
                            feat_reshaped = ds_feat.view(bsz, num_views, h_ds, w_ds, -1).permute(0, 1, 4, 2, 3).contiguous()
                        except Exception:
                            feat_reshaped = None

                if feat_reshaped is not None:
                    feature_maps.append(feat_reshaped)

        if len(feature_maps) > 0:
            feature_maps = self.adaptive_feature_fusion(feature_maps)

        return feature_maps

    def adaptive_feature_fusion(self, feature_maps):
        if len(feature_maps) <= 1:
            return feature_maps

        B, N, C, H, W = feature_maps[0].shape
        fused_maps = []

        for i, feat in enumerate(feature_maps):
            feat_flat = feat.view(B * N, C, H, W)

            fusion_weights = self.fusion_weight_generators[i](feat_flat)

            weights = fusion_weights.view(B, N, len(feature_maps), 1, 1, 1)

            current_fused = 0
            for j in range(len(feature_maps)):
                other_feat = feature_maps[j]
                w = weights[:, :, j]

                if other_feat.shape[-2:] != (H, W):
                    ref = F.interpolate(
                        other_feat.flatten(0, 1), size=(H, W), mode='bilinear'
                    ).view(B, N, C, H, W)
                else:
                    ref = other_feat

                current_fused += ref * w

            fused_maps.append(current_fused)

        return fused_maps

    def compute_depth_loss(
        self,
        prefix_embs: torch.Tensor,
        prefix_out: torch.Tensor,
        prefix_input_ids: torch.Tensor,
        all_image_grids: torch.Tensor,
        gt_depth: torch.Tensor,
        focal: Optional[torch.Tensor],
        bsz: int,
    ) -> torch.Tensor:
        if not self.with_depth_supervision or gt_depth is None:
            return torch.tensor(0.0, device=prefix_embs.device)

        feat_for_depth = None
        depth_spatial_shape = None

        image_token_id = self.qwen3_vl_with_expert.qwen3_vl.config.image_token_id
        image_mask = (prefix_input_ids == image_token_id)

        if image_mask.any():
            if self.depth_supervision_source == "input":
                feat_for_depth = prefix_embs[image_mask]
            elif self.depth_supervision_source == "output":
                feat_for_depth = prefix_out[image_mask]

            if feat_for_depth is not None and all_image_grids is not None and len(all_image_grids) > 0:
                grid0 = all_image_grids[0].tolist()
                h_grid, w_grid = int(grid0[1]), int(grid0[2])
                merge_size = 2
                h_ds, w_ds = h_grid // merge_size, w_grid // merge_size
                expected_tokens = bsz * 6 * h_ds * w_ds

                if feat_for_depth.shape[0] == expected_tokens:
                    feat_for_depth = feat_for_depth.view(bsz * 6, h_ds, w_ds, -1).permute(0, 3, 1, 2)
                    depth_spatial_shape = (h_ds, w_ds)
                else:
                    feat_for_depth = None

        if feat_for_depth is not None and depth_spatial_shape is not None:
            gt_depth = gt_depth.to(feat_for_depth.device)
            num_feat_images = feat_for_depth.shape[0]

            gt_depth_reshaped = rearrange(gt_depth, 'b n h w -> (b n) 1 h w')
            if num_feat_images < gt_depth_reshaped.shape[0]:
                gt_depth_reshaped = gt_depth_reshaped[:num_feat_images]

            H_feat, W_feat = feat_for_depth.shape[-2:]
            gt_depth_resized = F.interpolate(
                gt_depth_reshaped, size=(H_feat, W_feat), mode='nearest'
            ).squeeze(1)

            focal_flat = focal.reshape(-1) if focal is not None else None
            if focal_flat is not None and num_feat_images < focal_flat.shape[0]:
                focal_flat = focal_flat[:num_feat_images]

            return self.depth_net(feat_for_depth, focal=focal_flat, gt_depths=gt_depth_resized)

        return torch.tensor(0.0, device=prefix_embs.device)

    def _agent2lidar(self, trajs, boxes):
        yaw = torch.atan2(boxes[..., SIN_YAW], boxes[..., COS_YAW])
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        rot_mat_T = torch.stack(
            [
                torch.stack([cos_yaw, sin_yaw]),
                torch.stack([-sin_yaw, cos_yaw]),
            ]
        )

        trajs_lidar = torch.einsum('abcij,jkab->abcik', trajs, rot_mat_T)
        return trajs_lidar

    def _training_coc_targets(self, sample_tokens, batch_size):
        if not self.coc_language_prompt:
            raise RuntimeError("CoC targets were requested while coc_language_prompt is disabled")
        if not self.coc_jsonl_path:
            raise RuntimeError("CoC training requires agent.coc_jsonl_path")
        if self.coc_by_token is None:
            from .canbus_prompt import load_coc_by_token

            self.coc_by_token = load_coc_by_token(self.coc_jsonl_path)
        if not self.coc_by_token:
            raise RuntimeError(f"CoC training annotation file has no usable sample tokens: {self.coc_jsonl_path}")
        if sample_tokens is None or len(sample_tokens) != batch_size:
            raise RuntimeError("CoC training requires one sample token per batch row")

        from .canbus_prompt import coc_language_target, coc_record_for_token

        targets = []
        for index, token in enumerate(sample_tokens):
            if token is None or not str(token).strip():
                raise RuntimeError(f"CoC training has no sample token for batch row {index}")
            # keeps planning supervision when a valid frame has no CoC annotation.
            targets.append(coc_language_target(coc_record_for_token(self.coc_by_token, token)))
        return targets

    def _build_driving_batch(
        self,
        img: torch.Tensor,
        command=None,
        ego_status=None,
        hist_traj=None,
        gt_trajs=None,
        sample_tokens=None,
        include_coc_targets: bool = False,
        coc_override_texts: Optional[List[str]] = None,
        target_point_previous=None,
        target_point=None,
        target_point_next=None,
    ) -> DrivingBatch:
        device = img.device if img is not None else torch.device("cuda")
        b = int(img.shape[0]) if torch.is_tensor(img) else 1
        coc_enabled = bool(getattr(self, "coc_language_prompt", False))
        canbus_enabled = bool(getattr(self, "canbus_sft_prompt", False))

        if coc_override_texts is not None:
            if len(coc_override_texts) != b:
                raise ValueError("CoC override text count must match the driving batch size")
            coc_targets = [str(text or "").strip() for text in coc_override_texts]
        elif include_coc_targets:
            coc_targets = self._training_coc_targets(sample_tokens, b)
        else:
            coc_targets = [""] * b

        if img.shape[1] != self._num_views:
            raise ValueError(f"img has {img.shape[1]} views, the head was built for {self._num_views} ({self.view_token_str_list})")
        images = img

        image_masks = {f"cam{i}": torch.ones((b,), device=device, dtype=torch.bool) for i in range(self._num_views)}

        view_token_ids = self._get_view_token_ids(device)

        if command is not None and not torch.is_tensor(command):
            try:
                command = torch.stack(command)
            except Exception:
                command = torch.tensor(command)
        if command is not None:
            command = command.to(device)
        nav_cmd_texts = self._nav_command_texts(command, b)

        hist_traj_np = None
        if self.prompt_style not in {"b2d", "lead"} or coc_enabled or canbus_enabled:
            if hist_traj is None:
                raise ValueError("hist_traj is required for the nuScenes/CoC prompt")
            hist_traj_np = self._official_xy(hist_traj).detach().cpu().numpy()

        if not hasattr(self.qwen3_vl_with_expert, "processor") or self.qwen3_vl_with_expert.processor is None:
            raise RuntimeError("QwenVLAPlanningHead expects `self.qwen3_vl_with_expert.processor`")

        tokenizer = self.qwen3_vl_with_expert.processor.tokenizer

        tmpl_cache = getattr(self, "_chat_template_cache", None)
        tmpl_key = (id(tokenizer), self.system_prompt)
        if tmpl_cache is None or tmpl_cache[0] != tmpl_key:
            im_start_id = tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
            im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
            nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]

            system_ids = tokenizer.encode("system", add_special_tokens=False)
            user_ids = tokenizer.encode("user", add_special_tokens=False)
            assistant_ids = tokenizer.encode("assistant", add_special_tokens=False)

            sys_content_ids = tokenizer.encode(self.system_prompt, add_special_tokens=False)
            sys_part = [im_start_id] + system_ids + [nl_id] + sys_content_ids + [im_end_id, nl_id]
            user_start_part = [im_start_id] + user_ids + [nl_id]
            user_end_assistant_start_part = [im_end_id, nl_id, im_start_id] + assistant_ids + [nl_id]
            self._chat_template_cache = (
                tmpl_key,
                im_end_id,
                nl_id,
                sys_part,
                user_start_part,
                user_end_assistant_start_part,
            )
        else:
            _, im_end_id, nl_id, sys_part, user_start_part, user_end_assistant_start_part = tmpl_cache

        input_ids_list = []
        attention_mask_list = []

        status_np = None
        if self.prompt_style == "b2d":
            status_np = ego_status.detach().float().cpu().numpy() if ego_status is not None else torch.zeros(b, 3).numpy()

        from .canbus_prompt import build_driving_user_prompt
        for i in range(b):
            if self.prompt_style == "b2d" and not (coc_enabled or canbus_enabled):
                if getattr(self, "b2d_speed_only_status", False):
                    user_prompt_text = self.user_prompt_template.format(
                        nav_cmd=nav_cmd_texts[i],
                        speed=float(status_np[i, 0]),
                    )
                else:
                    user_prompt_text = self.user_prompt_template.format(
                        nav_cmd=nav_cmd_texts[i],
                        speed=float(status_np[i, 0]),
                        acc_x=float(status_np[i, 1]),
                        acc_y=float(status_np[i, 2]),
                    )
            elif self.prompt_style == "lead":
                user_prompt_text = self.user_prompt_template.format(nav_cmd=nav_cmd_texts[i])
            elif coc_enabled or canbus_enabled:
                user_prompt_text = build_driving_user_prompt(
                    nav_cmd=nav_cmd_texts[i], hist_traj=hist_traj_np[i],
                    trajectory_prompt_template=self.user_prompt_template,
                    use_coc_language_prompt=(
                        coc_enabled and (not include_coc_targets or bool(coc_targets[i]))
                    ),
                    include_ego_status_prompt=canbus_enabled,
                    ego_status=ego_status[i].detach().float().cpu().numpy() if ego_status is not None else None,
                    action_horizon=self.action_horizon,
                    pose_interval=self.pose_interval,
                )
            else:
                points_str = [f"({pt[0]:+07.2f}, {pt[1]:+07.2f})" for pt in hist_traj_np[i]]
                hist_traj_str = f"[PT_HIST, {', '.join(points_str)}]"
                user_prompt_text = self.user_prompt_template.format(
                    nav_cmd=nav_cmd_texts[i],
                    hist_traj_str=hist_traj_str,
                )
            user_content_ids = tokenizer.encode(user_prompt_text, add_special_tokens=False)

            full_ids = sys_part + user_start_part + user_content_ids + user_end_assistant_start_part

            input_ids_list.append(torch.tensor(full_ids, dtype=torch.long))
            attention_mask_list.append(torch.ones(len(full_ids), dtype=torch.long))

        tokenized_prompt = pad_sequence(input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id).to(
            device, non_blocking=True
        )
        tokenized_prompt_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0).to(
            device, non_blocking=True
        )

        traj_answer_ids = None
        traj_answer_mask = None
        traj_labels = None
        traj_answer_lens = None
        if gt_trajs is not None:
            if self.traj_ar_target == "waypoint":
                gt_trajs_target = torch.cumsum(gt_trajs, dim=1)
            elif self.traj_ar_target == "norm_delta":
                gt_trajs_target = self.norm_delta(gt_trajs)
            else:
                gt_trajs_target = gt_trajs
            if self.traj_ar_target != "norm_delta":
                gt_trajs_target = self._official_xy(gt_trajs_target)

            gt_trajs_np = gt_trajs_target.detach().cpu().numpy()
            answer_ids_list = []
            for i in range(b):
                pts = gt_trajs_np[i]
                pts_str = ", ".join(f"({p[0]:+07.2f}, {p[1]:+07.2f})" for p in pts)
                answer_text = f"[PT, {pts_str}]"
                answer_token_ids = tokenizer.encode(answer_text, add_special_tokens=False)
                answer_token_ids = answer_token_ids + [im_end_id, nl_id]
                answer_ids_list.append(torch.tensor(answer_token_ids, dtype=torch.long))

            FIXED_ANSWER_MAX_LEN = 128
            traj_answer_lens = [min(int(row.numel()), FIXED_ANSWER_MAX_LEN) for row in answer_ids_list]
            traj_answer_ids = pad_sequence(
                answer_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id
            ).to(device, non_blocking=True)

            curr_ans_len = traj_answer_ids.shape[1]
            if curr_ans_len < FIXED_ANSWER_MAX_LEN:
                traj_answer_ids = F.pad(
                    traj_answer_ids, (0, FIXED_ANSWER_MAX_LEN - curr_ans_len),
                    value=tokenizer.pad_token_id
                )
            elif curr_ans_len > FIXED_ANSWER_MAX_LEN:
                traj_answer_ids = traj_answer_ids[:, :FIXED_ANSWER_MAX_LEN]

            traj_answer_mask = (traj_answer_ids != tokenizer.pad_token_id).long()
            traj_labels = traj_answer_ids.masked_fill(traj_answer_mask == 0, -100)

        coc_answer_ids = coc_answer_mask = coc_labels = coc_answer_lens = None
        if include_coc_targets or coc_override_texts is not None:
            from .canbus_prompt import COC_MAX_NEW_TOKENS

            rows, masks = [], []
            for text in coc_targets:
                if text:
                    content_ids = tokenizer.encode(text, add_special_tokens=False)
                    suffix_ids = [im_end_id, nl_id]
                    ids = content_ids + suffix_ids
                else:
                    ids = []
                rows.append(torch.tensor(ids, dtype=torch.long))
                masks.append(torch.ones(len(ids), dtype=torch.long))
            coc_answer_lens = [min(row.numel(), COC_MAX_NEW_TOKENS) for row in rows]
            coc_answer_ids = pad_sequence(rows, batch_first=True, padding_value=tokenizer.pad_token_id).to(
                device, non_blocking=True
            )
            coc_answer_mask = pad_sequence(masks, batch_first=True, padding_value=0).to(
                device, non_blocking=True
            )
            width = COC_MAX_NEW_TOKENS
            if coc_answer_ids.shape[1] < width:
                pad = width - coc_answer_ids.shape[1]
                coc_answer_ids = F.pad(coc_answer_ids, (0, pad), value=tokenizer.pad_token_id)
                coc_answer_mask = F.pad(coc_answer_mask, (0, pad), value=0)
            else:
                coc_answer_ids = coc_answer_ids[:, :width]
                coc_answer_mask = coc_answer_mask[:, :width]
            coc_labels = coc_answer_ids.masked_fill(coc_answer_mask == 0, -100)

        target_points = None
        if getattr(self, "is_lead", False):
            points = (target_point_previous, target_point, target_point_next)
            if any(value is None or value.shape != (b, 2) for value in points):
                raise ValueError("LEAD requires previous/current/next target points of shape [B, 2]")
            target_points = torch.stack(points, dim=1)

        return DrivingBatch(
            target_points=target_points,
            images=images,
            image_masks=image_masks,
            tokenized_prompt=tokenized_prompt,
            tokenized_prompt_mask=tokenized_prompt_mask,
            command=command,
            ego_status=ego_status,
            view_token_ids=view_token_ids,
            traj_answer_ids=traj_answer_ids,
            traj_answer_mask=traj_answer_mask,
            traj_labels=traj_labels,
            traj_answer_lens=traj_answer_lens,
            coc_answer_ids=coc_answer_ids,
            coc_answer_mask=coc_answer_mask,
            coc_labels=coc_labels,
            coc_answer_lens=coc_answer_lens,
        )


    def embed_prefix(self, batch: DrivingBatch):
        images_tensor = batch.images
        device = self.action_in_proj.weight.device

        vision_reuse = getattr(self, "_reuse_vision_cache", None)
        vision_key = (
            (id(images_tensor), images_tensor.data_ptr(), tuple(images_tensor.shape), images_tensor._version)
            if vision_reuse is not None and torch.is_tensor(images_tensor)
            else None
        )
        cached_vision = vision_reuse.get(vision_key) if vision_key is not None else None
        if cached_vision is not None:
            image_features, feature_lens, all_image_grids, deepstack_features, raw_features = cached_vision
        else:
            image_features, feature_lens, all_image_grids, deepstack_features, raw_features = (
                self.qwen3_vl_with_expert.embed_image_tensor(images_tensor)
            )
            if vision_key is not None:
                vision_reuse[vision_key] = (
                    image_features,
                    feature_lens,
                    all_image_grids,
                    deepstack_features,
                    raw_features,
                )

        tokenizer = self.qwen3_vl_with_expert.processor.tokenizer
        vision_start_id = self.qwen3_vl_with_expert.qwen3_vl.config.vision_start_token_id
        vision_end_id = self.qwen3_vl_with_expert.qwen3_vl.config.vision_end_token_id
        image_token_id = self.qwen3_vl_with_expert.qwen3_vl.config.image_token_id
        nl_id = getattr(self, "_nl_id", None)
        if nl_id is None:
            nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
            self._nl_id = nl_id

        bs = images_tensor.shape[0]
        num_views_per_sample = getattr(self, "_num_views", images_tensor.shape[1])
        view_token_ids = self._get_view_token_ids(device)
        view_ids_py = getattr(self, "_view_token_ids_py", None)
        if view_ids_py is None or len(view_ids_py) != len(view_token_ids):
            view_ids_py = [int(v) for v in view_token_ids.tolist()]
            self._view_token_ids_py = view_ids_py

        prefix_input_ids_list = []
        vision_prefix_lens = []

        FIXED_PREFIX_MAX_LEN = self.prefix_max_len if self.prefix_max_len is not None else (
            5600 if num_views_per_sample > 6 else 3740)

        vision_cache = getattr(self, "_vision_prefix_cache", None)
        if vision_cache is None:
            vision_cache = {}
            self._vision_prefix_cache = vision_cache

        expected_image_tokens = 0
        for b_idx in range(bs):
            sample_lens = tuple(
                int(feature_lens[b_idx * num_views_per_sample + v_idx])
                for v_idx in range(num_views_per_sample)
            )
            expected_image_tokens += sum(sample_lens)
            vkey = (
                tuple(view_ids_py[:num_views_per_sample]),
                sample_lens,
                nl_id,
                vision_start_id,
                image_token_id,
                vision_end_id,
                device,
            )
            vision_ids = vision_cache.get(vkey)
            if vision_ids is None:
                raw_vision = []
                for v_idx, img_len in enumerate(sample_lens):
                    raw_vision.extend([view_ids_py[v_idx], nl_id, vision_start_id])
                    raw_vision.extend([image_token_id] * img_len)
                    raw_vision.extend([vision_end_id, nl_id])
                vision_ids = torch.tensor(raw_vision, dtype=torch.long, device=device)
                if len(vision_cache) >= 16:
                    vision_cache.clear()
                vision_cache[vkey] = vision_ids

            vision_prefix_lens.append(int(vision_ids.shape[0]))
            prompt_mask = batch.tokenized_prompt_mask[b_idx].bool()
            prompt_ids_gpu = batch.tokenized_prompt[b_idx][prompt_mask].to(device=device, dtype=torch.long)
            prefix_input_ids_list.append(torch.cat([vision_ids, prompt_ids_gpu], dim=0))

        prompt_lens_list = [ids.shape[0] for ids in prefix_input_ids_list]
        if not FIXED_PREFIX_MAX_LEN:  # 0: no fixed length, pad to the batch's longest prefix only
            FIXED_PREFIX_MAX_LEN = max(prompt_lens_list)

        answer_ids = batch.traj_answer_ids if batch.traj_answer_ids is not None else batch.coc_answer_ids
        answer_mask = batch.traj_answer_mask if batch.traj_answer_ids is not None else batch.coc_answer_mask
        answer_lens_cpu = batch.traj_answer_lens if batch.traj_answer_ids is not None else batch.coc_answer_lens
        FIXED_TOTAL_LEN = FIXED_PREFIX_MAX_LEN + (answer_ids.shape[1] if answer_ids is not None else 0)
        did_truncate = False

        if answer_ids is not None:
            full_ids_list = []
            for b_idx in range(bs):
                p_ids = prefix_input_ids_list[b_idx]
                a_ids = answer_ids[b_idx]
                if p_ids.shape[0] > FIXED_PREFIX_MAX_LEN:
                    p_ids = self._trim_prefix_ids_keep_prompt_tail(
                        p_ids, FIXED_PREFIX_MAX_LEN, vision_prefix_lens[b_idx])
                    prompt_lens_list[b_idx] = int(p_ids.shape[0])
                    did_truncate = True
                full_ids_list.append(torch.cat([p_ids, a_ids], dim=0))

            prefix_input_ids = pad_sequence(
                full_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id
            )
            curr_len = prefix_input_ids.shape[1]
            if curr_len < FIXED_TOTAL_LEN:
                prefix_input_ids = F.pad(prefix_input_ids, (0, FIXED_TOTAL_LEN - curr_len), value=tokenizer.pad_token_id)
            elif curr_len > FIXED_TOTAL_LEN:
                prefix_input_ids = prefix_input_ids[:, :FIXED_TOTAL_LEN]
                did_truncate = True
        else:
            prefix_input_ids = pad_sequence(prefix_input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
            curr_len = prefix_input_ids.shape[1]
            if curr_len < FIXED_PREFIX_MAX_LEN:
                prefix_input_ids = F.pad(prefix_input_ids, (0, FIXED_PREFIX_MAX_LEN - curr_len), value=tokenizer.pad_token_id)
            elif curr_len > FIXED_PREFIX_MAX_LEN:
                did_truncate = True
                trimmed_ids_list = []
                for b_idx, p_ids in enumerate(prefix_input_ids_list):
                    p_ids = self._trim_prefix_ids_keep_prompt_tail(
                        p_ids, FIXED_PREFIX_MAX_LEN, vision_prefix_lens[b_idx])
                    trimmed_ids_list.append(p_ids)
                    prompt_lens_list[b_idx] = int(p_ids.shape[0])
                prefix_input_ids = pad_sequence(
                    trimmed_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id,
                )
                if prefix_input_ids.shape[1] < FIXED_PREFIX_MAX_LEN:
                    prefix_input_ids = F.pad(
                        prefix_input_ids, (0, FIXED_PREFIX_MAX_LEN - prefix_input_ids.shape[1]),
                        value=tokenizer.pad_token_id)
                truncated_mask = (prefix_input_ids == image_token_id)
                valid_img_tokens = truncated_mask.sum().item()
                if valid_img_tokens < image_features.shape[0]:
                    image_features = image_features[:valid_img_tokens]

        prompt_only_len = max(prompt_lens_list)

        prefix_pad_masks = (prefix_input_ids != tokenizer.pad_token_id)

        input_embeds = self.qwen3_vl_with_expert.qwen3_vl.get_input_embeddings()(prefix_input_ids)

        image_mask = (prefix_input_ids == image_token_id)

        # Avoid a GPU-CPU sync on the common non-truncated path where exact image token count is known on CPU.
        target_count = int(image_mask.sum().item()) if did_truncate else expected_image_tokens
        current_count = image_features.shape[0]
        if target_count != current_count:
            if current_count > target_count:
                image_features = image_features[:target_count]
            else:
                raise ValueError(f"Visual features mismatch! Feat: {current_count}, Tokens: {target_count}")

        input_embeds = input_embeds.masked_scatter(image_mask.unsqueeze(-1), image_features.to(input_embeds.dtype))

        prefix_att_marks = torch.zeros_like(prefix_pad_masks, dtype=torch.long)
        for b_idx in range(bs):
            p_len = prompt_lens_list[b_idx]
            prefix_att_marks[b_idx, :p_len] = 1
        if answer_mask is not None:
            for b_idx in range(bs):
                p_len = prompt_lens_list[b_idx]
                real_ans_len = (
                    int(answer_lens_cpu[b_idx])
                    if answer_lens_cpu is not None and b_idx < len(answer_lens_cpu)
                    else int(answer_mask[b_idx].sum().item())
                )
                prefix_att_marks[b_idx, p_len:p_len + real_ans_len] = 1

        batch.prompt_lens = prompt_lens_list

        return input_embeds, prefix_pad_masks, prefix_att_marks, all_image_grids, prefix_input_ids, deepstack_features, raw_features, prompt_only_len

    def _maybe_get_status_features(
        self,
        batch: DrivingBatch,
        ego_status_pred: Optional[torch.Tensor],
        *,
        use_gt: bool,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        device = batch.command.device
        cmd = batch.command
        if cmd.dim() == 1 or cmd.shape[-1] == 1:
            cmd = cmd.view(-1).long().clamp(0, self.num_commands - 1)
            cmd_onehot = torch.zeros(cmd.shape[0], self.num_commands, device=device, dtype=dtype)
            cmd_onehot.scatter_(1, cmd.unsqueeze(1), 1)
        else:
            cmd_onehot = cmd.to(device=device, dtype=dtype)

        if getattr(self, "b2d_speed_only_status", False):
            # Closed-loop B2D speed-only: keep ONLY fp32 scalar speed (index 0) at both train & inference.
            ego_fp32 = torch.zeros((cmd_onehot.shape[0], self.ego_status_dim), device=device, dtype=torch.float32)
            if batch.ego_status is not None and batch.ego_status.shape[-1] > 0:
                ego_fp32[:, :1] = batch.ego_status[:, :1].to(device=device, dtype=torch.float32)
            return torch.cat([cmd_onehot.float(), ego_fp32], dim=-1)

        if use_gt:
            if batch.ego_status is None:
                raise ValueError("ego_status is required during training")
            ego = batch.ego_status.to(device=device, dtype=dtype)
            if ego.shape[-1] >= self.ego_status_dim:
                ego = ego[..., : self.ego_status_dim]
            else:
                pad = cmd_onehot.new_zeros((ego.shape[0], self.ego_status_dim - ego.shape[-1]))
                ego = torch.cat([ego, pad], dim=-1)
            return torch.cat([cmd_onehot, ego], dim=-1)

        if ego_status_pred is None:
            ego_status_pred = cmd_onehot.new_zeros((cmd_onehot.shape[0], self.ego_status_dim))
        return torch.cat([cmd_onehot, ego_status_pred.to(dtype=dtype)], dim=-1)

    def _embed_flow_tokens(self, actions, timestep, dtype):
        device = actions.device
        if actions.dtype != dtype:
            actions = actions.to(dtype=dtype)

        action_emb = self._apply_checkpoint(self.action_in_proj, actions)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, self.min_period, self.max_period, device=device
        )
        fused_input = torch.cat([action_emb, time_emb.unsqueeze(1).expand_as(action_emb)], dim=-1).to(dtype)

        def mlp_func(x):
            x = self.action_time_mlp_in(x)
            x = F.silu(x)
            return self.action_time_mlp_out(x)

        return self._apply_checkpoint(mlp_func, fused_input)

    def _project_status_mlp_fp32(self, status_input: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Evaluate status_mlp in fp32 so closed-loop scalar speed avoids bf16 quantization error."""
        mlp = self.status_mlp
        x = status_input.float()
        if all(hasattr(mlp, attr) for attr in ("fc1", "act", "fc2")):
            fc1, fc2 = mlp.fc1, mlp.fc2
            x = F.linear(x, fc1.weight.float(), None if fc1.bias is None else fc1.bias.float())
            x = mlp.act(x)
            if hasattr(mlp, "drop1"):
                x = mlp.drop1(x)
            norm = getattr(mlp, "norm", None)
            if isinstance(norm, nn.LayerNorm):
                x = F.layer_norm(
                    x, norm.normalized_shape,
                    None if norm.weight is None else norm.weight.float(),
                    None if norm.bias is None else norm.bias.float(),
                    norm.eps,
                )
            elif norm is not None:
                x = norm(x.to(dtype)).float()
            x = F.linear(x, fc2.weight.float(), None if fc2.bias is None else fc2.bias.float())
            if hasattr(mlp, "drop2"):
                x = mlp.drop2(x)
            return x.to(dtype=dtype)
        return mlp(status_input.to(dtype=dtype)).to(dtype=dtype)

    def embed_suffix(
        self,
        batch: DrivingBatch,
        actions: torch.Tensor,
        timestep: torch.Tensor,
        ego_status_pred: Optional[torch.Tensor] = None,
        use_gt_status: bool = False,
        hist_traj: Optional[torch.Tensor] = None,
    ):
        device = actions.device
        dtype = self.qwen3_vl_with_expert.qwen3_vl.language_model.layers[0].self_attn.q_proj.weight.dtype

        B = actions.shape[0]
        if getattr(self, "is_lead", False):
            suffix = torch.cat((self._lead_stable_tokens(batch, dtype),
                                self._embed_flow_tokens(actions, timestep, dtype)), dim=1)
            return suffix, *self._lead_suffix_masks(suffix)

        status_input = self._maybe_get_status_features(
            batch, ego_status_pred, use_gt=use_gt_status, dtype=dtype,
        )
        if getattr(self, "b2d_speed_only_status", False):
            status_emb = self._apply_checkpoint(lambda x: self._project_status_mlp_fp32(x, dtype), status_input)
        else:
            status_emb = self._apply_checkpoint(self.status_mlp, status_input)
        status_emb = status_emb.unsqueeze(1)

        if self.use_hist_traj and hist_traj is not None:
            if hist_traj.dtype != dtype:
                hist_traj = hist_traj.to(dtype=dtype)
            hist_traj_emb = self._apply_checkpoint(self.hist_traj_encoder, hist_traj.flatten(1))
            status_emb = torch.cat([hist_traj_emb.unsqueeze(1), status_emb], dim=1)

        num_status_tokens = status_emb.shape[1]

        action_time_emb = self._embed_flow_tokens(actions, timestep, dtype)
        suffix_emb = torch.cat([status_emb, action_time_emb], dim=1)

        suffix_len = suffix_emb.shape[1]
        pad_masks = torch.ones((B, suffix_len), dtype=torch.bool, device=device)
        att_marks = [1] * num_status_tokens + [0] * (suffix_len - num_status_tokens)
        att_marks = torch.tensor(att_marks, dtype=torch.bool, device=device)[None, :].expand(B, -1)

        return suffix_emb, pad_masks, att_marks

    def get_position_ids(self, input_ids, image_grid_thw, pad_masks):
        attention_mask = pad_masks.long()
        position_ids, rope_deltas = self.qwen3_vl_with_expert.vlm_base.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            attention_mask=attention_mask,
        )
        return position_ids, rope_deltas

    def reset_temporal(self):
        for module in self.unified_decoder.modules():
            if hasattr(module, "cached_anchor") and hasattr(module, "reset"):
                module.reset()

    def prepare_for_deformable_aggregation(self, feature_maps):
        if not feature_maps:
            return []
        # grid_sample consumes the (B, cams, C, H, W) maps; the CUDA op the packed [feats, shapes, starts]
        return feature_maps_format(feature_maps) if self.use_deformable_func else feature_maps

    def _generate_coc_tokens(self, batch: DrivingBatch, prefix_out, past_key_values, prefix_pad_masks,
                             prefix_pos_ids, *, max_new_tokens=128):
        """Greedy-decode CoC from the already-prefilled image/prompt KV cache."""
        from .canbus_prompt import COC_MAX_NEW_TOKENS

        limit = min(int(max_new_tokens), COC_MAX_NEW_TOKENS)
        if limit < 1:
            raise ValueError("CoC generation limit must be positive")
        if batch.prompt_lens is None or len(batch.prompt_lens) != prefix_out.shape[0]:
            raise RuntimeError("CoC inference requires the actual prompt length for every sample")

        tokenizer = self.qwen3_vl_with_expert.processor.tokenizer
        im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(im_end) != 1:
            raise RuntimeError("tokenizer must encode <|im_end|> as a single CoC token")
        stop_ids = {int(im_end[0])}
        if getattr(tokenizer, "eos_token_id", None) is not None:
            stop_ids.add(int(tokenizer.eos_token_id))
        pad_id = int(tokenizer.pad_token_id)
        stop_ids.add(pad_id)

        qwen = self.qwen3_vl_with_expert.qwen3_vl
        lm_head = qwen.lm_head
        device = prefix_out.device
        batch_size = prefix_out.shape[0]
        prompt_lens = torch.as_tensor(batch.prompt_lens, device=device, dtype=torch.long)
        if bool((prompt_lens <= 0).any()) or bool((prompt_lens > prefix_out.shape[1]).any()):
            raise RuntimeError("CoC inference prompt lengths are outside the prefilled prefix")
        rows = torch.arange(batch_size, device=device)
        next_logits = lm_head(prefix_out[rows, prompt_lens - 1].to(lm_head.weight.dtype))

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        # Qwen multimodal RoPE can put an image axis beyond the final text position. starts
        # generated tokens after the maximum prefilled position shared by all three RoPE axes.
        cache_pos = prefix_pos_ids.max(dim=0).values.max(dim=-1).values + 1
        generated = [[] for _ in range(batch_size)]
        generated_att_mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=device)

        language_config = qwen.language_model.config
        previous_attention = language_config._attn_implementation
        language_config._attn_implementation = self._inference_attn_impl
        try:
            for _ in range(limit):
                next_token = next_logits.argmax(dim=-1)
                step_tokens = next_token.masked_fill(finished, pad_id)
                was_finished = finished.clone()
                for index, token in enumerate(step_tokens.detach().cpu().tolist()):
                    if finished[index]:
                        continue
                    if token in stop_ids:
                        finished[index] = True
                    else:
                        generated[index].append(token)
                if bool(finished.all()):
                    break

                step_embeds = qwen.get_input_embeddings()(step_tokens[:, None]).to(prefix_out.dtype)
                step_positions = torch.stack([cache_pos[:, None]] * 3, dim=0)
                key_mask = torch.cat([prefix_pad_masks, generated_att_mask], dim=1)[:, None, :]
                self_mask = torch.ones((batch_size, 1, 1), dtype=torch.bool, device=device)
                attention_mask = torch.cat([key_mask, self_mask], dim=-1)
                attention_mask = self._inference_mask(attention_mask, prefix_out.dtype)
                outputs, past_key_values, _ = self.qwen3_vl_with_expert.forward(
                    attention_mask=attention_mask,
                    position_ids=step_positions,
                    past_key_values=past_key_values,
                    inputs_embeds=[step_embeds, None, None],
                    use_cache=True,
                )
                next_logits = lm_head(outputs[0][:, -1].to(lm_head.weight.dtype))
                cache_pos = cache_pos + 1
                generated_att_mask = torch.cat([generated_att_mask, (~was_finished)[:, None]], dim=1)
        finally:
            language_config._attn_implementation = previous_attention

        return [tokenizer.decode(tokens, skip_special_tokens=True).strip() for tokens in generated]

    def _rebuild_planning_batch_with_coc(self, batch: DrivingBatch, coc_texts, *, hist_traj=None, **kwargs):
        """Re-tokenize decoded CoC text as the assistant answer in a fresh planning prefix."""
        return self._build_driving_batch(
            img=batch.images,
            command=batch.command,
            ego_status=batch.ego_status,
            hist_traj=hist_traj,
            include_coc_targets=True,
            coc_override_texts=coc_texts,
            **kwargs,
        )

    def _coc_language_loss(self, batch: DrivingBatch, prefix_out: torch.Tensor) -> torch.Tensor:
        """Cross-entropy of the causal sentence, read from the same prefix the planner attends to."""
        answer_lens = batch.coc_answer_lens
        if answer_lens is None and batch.coc_answer_mask is not None:
            answer_lens = batch.coc_answer_mask.sum(dim=1).tolist()
        if batch.coc_labels is None or answer_lens is None:
            return prefix_out.sum() * 0.0
        if torch.is_tensor(answer_lens):
            answer_lens = answer_lens.detach().cpu().tolist()
        if len(answer_lens) != prefix_out.shape[0]:
            raise RuntimeError("CoC answer lengths do not match the prefix batch size")
        active_rows = [(i, int(length)) for i, length in enumerate(answer_lens) if int(length) > 0]
        if not active_rows:
            return prefix_out.sum() * 0.0
        if batch.prompt_lens is None or len(batch.prompt_lens) != prefix_out.shape[0]:
            raise RuntimeError("CoC loss needs actual per-sample prompt lengths after prefix embedding")
        rows = []
        for i, length in active_rows:
            if length > batch.coc_labels.shape[1]:
                raise RuntimeError(f"CoC answer length exceeds label width for batch row {i}")
            start = int(batch.prompt_lens[i]) - 1
            if start < 0 or start + length > prefix_out.shape[1]:
                raise RuntimeError(f"CoC answer positions exceed the prefilled prefix for batch row {i}")
            rows.append((i, start, length))
        lm_head = self.qwen3_vl_with_expert.qwen3_vl.lm_head
        # Token lengths are already known on CPU: project all valid tokens without a CUDA mask readback.
        hidden = torch.cat([prefix_out[i, start:start + length] for i, start, length in rows])
        logits = lm_head(hidden.to(lm_head.weight.dtype)).split([length for _, _, length in rows])
        losses = [F.cross_entropy(sample, batch.coc_labels[i, :length])
                  for sample, (i, _, length) in zip(logits, rows)]
        return self.ar_loss_weight * torch.stack(losses).mean()

    def forward_train(
        self,
        img=None,
        timestamp=None,
        projection_mat=None,
        image_wh=None,
        gt_depth=None,
        focal=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_map_labels=None,
        gt_map_pts=None,
        gt_agent_fut_trajs=None,
        gt_agent_fut_masks=None,
        gt_ego_fut_trajs=None,
        gt_ego_fut_masks=None,
        gt_ego_fut_cmd=None,
        ego_status=None,
        gt_occ_dense=None,
        gt_task_valid=None,
        hist_traj=None,
        ar_batch=None,
        sample_tokens=None,
        **kwargs,
    ):
        if self.coc_language_prompt and not self.train_vlm and not getattr(self, "_coc_frozen_notice_logged", False):
            logging.getLogger(__name__).warning(
                "CoC targets will be visible to the planner, but CoC language CE is disabled because agent.train_vlm=false"
            )
            self._coc_frozen_notice_logged = True
        if gt_ego_fut_trajs is None:
            raise ValueError("gt_ego_fut_trajs is required")

        _gt_trajs_raw = gt_ego_fut_trajs
        if torch.is_tensor(_gt_trajs_raw) and _gt_trajs_raw.dim() == 4 and _gt_trajs_raw.shape[1] == 1:
            _gt_trajs_raw = _gt_trajs_raw.squeeze(1)

        batch = self._build_driving_batch(
            img=img,
            command=gt_ego_fut_cmd,
            ego_status=ego_status,
            hist_traj=hist_traj,
            gt_trajs=_gt_trajs_raw if self.enable_traj_ar else None,
            sample_tokens=sample_tokens,
            include_coc_targets=self.coc_language_prompt,
            **{key: kwargs[key] for key in ("target_point_previous", "target_point", "target_point_next")
               if key in kwargs},
        )

        if isinstance(gt_agent_fut_trajs, list):
            gt_agent_fut_trajs = [t.to(device=img.device) if torch.is_tensor(t) else torch.tensor(t, device=img.device) for t in gt_agent_fut_trajs]
        if isinstance(gt_agent_fut_masks, list):
            gt_agent_fut_masks = [t.to(device=img.device) if torch.is_tensor(t) else torch.tensor(t, device=img.device) for t in gt_agent_fut_masks]

        actions = gt_ego_fut_trajs
        if torch.is_tensor(actions) and actions.dim() == 4 and actions.shape[1] == 1:
            actions = actions.squeeze(1)
        actions = self.norm_delta(actions)

        bsz = actions.shape[0]

        def valid_indices(task, requires=()):
            if gt_task_valid is None:
                return None  # old callers retain the original fully-supervised path
            if not isinstance(gt_task_valid, list) or len(gt_task_valid) != bsz:
                raise ValueError("gt_task_valid must be a batch list of per-sample bool mappings")
            required = (task, *requires)
            flags = []
            for row in gt_task_valid:
                if not isinstance(row, dict) or any(name not in row for name in required):
                    raise ValueError(f"gt_task_valid rows must include {required}")
                flags.append(all(bool(row[name]) for name in required))
            if all(flags):
                return None
            return torch.tensor([i for i, valid in enumerate(flags) if valid], dtype=torch.long)

        def select_batch(value, indices):
            if value is None or indices is None:
                return value
            if torch.is_tensor(value):
                return value.index_select(0, indices.to(value.device))
            if isinstance(value, list):
                return [value[i] for i in indices.tolist()]
            raise TypeError(f"cannot select batch rows from {type(value).__name__}")

        num_draws = int(getattr(self, "flow_num_noise_draws", 1))
        if num_draws == 1:
            noise = self.sample_noise(actions.shape, actions.device)
            time = self.sample_time(actions.shape[0], actions.device)
            t = time[:, None, None]
            x_t = t * noise + (1 - t) * actions
            u_t = noise - actions
            draw_times = [time]
            draw_x_ts = [x_t]
            draw_u_ts = [u_t]
        else:
            draw_times, draw_x_ts, draw_u_ts = [], [], []
            for _ in range(num_draws):
                n_k = self.sample_noise(actions.shape, actions.device)
                time_k = self.sample_time(actions.shape[0], actions.device)
                t_k = time_k[:, None, None]
                draw_times.append(time_k)
                draw_x_ts.append(t_k * n_k + (1 - t_k) * actions)
                draw_u_ts.append(n_k - actions)
            time, x_t, u_t = draw_times[0], draw_x_ts[0], draw_u_ts[0]
            t = time[:, None, None]

        self.qwen3_vl_with_expert.qwen3_vl.visual.config._attn_implementation = self.hf_attn_impl

        prefix_embs, prefix_pad_masks, prefix_att_masks, all_image_grids, prefix_input_ids, deepstack_features, raw_features, prompt_only_len = self.embed_prefix(batch)

        if self.driving_deepstack and deepstack_features is not None:
            image_token_id = self.qwen3_vl_with_expert.qwen3_vl.config.image_token_id
            _visual_pos_masks = (prefix_input_ids == image_token_id)
            _ds_embeds = deepstack_features
        else:
            _visual_pos_masks = None
            _ds_embeds = None

        source_features = raw_features if self.feature_source == "raw" else deepstack_features
        feature_maps = self.project_and_reshape_features(
            source_features, bsz, all_image_grids, self.feature_source
        )
        feature_maps_daf = self.prepare_for_deformable_aggregation(feature_maps)
        if not self.feat_grad:
            feature_maps_daf = [x.detach() for x in feature_maps_daf]

        head_device = actions.device
        head_param_dtype = next(self.unified_decoder.parameters()).dtype
        perception_metas = {
            'img_metas': kwargs.get('img_metas'),
            'timestamp': timestamp,
            'projection_mat': projection_mat.to(device=head_device, dtype=head_param_dtype),
            'image_wh': image_wh.to(device=head_device, dtype=head_param_dtype),
        }
        if perception_metas['img_metas'] is None:  # no poses to carry instances across frames
            self.reset_temporal()

        stage1_outs = self.unified_decoder.forward_stage1(feature_maps_daf, perception_metas)
        perception_embs, perception_pad_masks, perception_att_masks, perception_lengths = self.embed_perception(
            bsz, actions.device, prefix_embs.dtype, stage1_outs
        )

        route_actions = route_x_t = route_u_t = None
        draw_route_x_ts: Optional[List[torch.Tensor]] = None
        draw_route_u_ts: Optional[List[torch.Tensor]] = None
        suffix_dtype = self.qwen3_vl_with_expert.qwen3_vl.language_model.layers[0].self_attn.q_proj.weight.dtype
        if getattr(self, "lead_route_flow", False):
            gt_route = kwargs.get("gt_route")
            route_angles = self._lead_route_angles(gt_route)
            route_actions = self._norm_route_angle(route_angles)
            if num_draws == 1:
                route_noise = self.sample_noise(route_actions.shape, route_actions.device)
                route_x_t = t * route_noise + (1 - t) * route_actions
                route_u_t = route_noise - route_actions
                suffix_embs, suffix_pad_masks, suffix_att_masks = self._lead_flow_train_suffix(
                    batch, route_x_t, x_t, time, suffix_dtype)
                draw_route_x_ts, draw_route_u_ts = [route_x_t], [route_u_t]
            else:
                draw_route_x_ts, draw_route_u_ts = [], []
                stable_emb = self._lead_flow_stable_tokens(batch, suffix_dtype)
                joint_blocks = []
                for k in range(num_draws):
                    rn_k = self.sample_noise(route_actions.shape, route_actions.device)
                    tk_exp = draw_times[k][:, None, None]
                    rx_k = tk_exp * rn_k + (1 - tk_exp) * route_actions
                    ru_k = rn_k - route_actions
                    draw_route_x_ts.append(rx_k)
                    draw_route_u_ts.append(ru_k)
                    joint_blocks.append(self._lead_flow_joint_tokens(rx_k, draw_x_ts[k], draw_times[k], suffix_dtype))
                route_x_t, route_u_t = draw_route_x_ts[0], draw_route_u_ts[0]
                suffix_embs = torch.cat([stable_emb, *joint_blocks], dim=1)
                suffix_pad_masks, suffix_att_masks = self._lead_flow_suffix_masks(suffix_embs)
            suffix_stable_len = N_FLOW_STABLE
            suffix_draw_len = N_FLOW_JOINT
        else:
            train_pred_prob = float(getattr(self, "train_pred_ego_status_prob", 0.0))
            if (train_pred_prob > 0.0 and not getattr(self, "b2d_speed_only_status", False)
                    and not getattr(self, "is_lead", False)):
                stage1_status = stage1_outs.get("ego_status_list") if isinstance(stage1_outs, dict) else None
                if stage1_status:
                    pred_ego = stage1_status[-1].squeeze(1).detach().to(device=actions.device, dtype=torch.float32)
                else:
                    pred_ego = actions.new_zeros((bsz, self.ego_status_dim), dtype=torch.float32)
                if pred_ego.shape[-1] >= self.ego_status_dim:
                    pred_ego = pred_ego[..., : self.ego_status_dim]
                else:
                    pred_ego = F.pad(pred_ego, (0, self.ego_status_dim - pred_ego.shape[-1]))
                if train_pred_prob >= 1.0:
                    suffix_ego_pred = pred_ego
                else:
                    if batch.ego_status is None:
                        raise ValueError("ego_status is required during training")
                    gt_ego = batch.ego_status.to(device=actions.device, dtype=torch.float32)
                    if gt_ego.shape[-1] >= self.ego_status_dim:
                        gt_ego = gt_ego[..., : self.ego_status_dim]
                    else:
                        gt_ego = F.pad(gt_ego, (0, self.ego_status_dim - gt_ego.shape[-1]))
                    use_pred_mask = torch.rand((bsz, 1), device=actions.device) < train_pred_prob
                    suffix_ego_pred = torch.where(use_pred_mask, pred_ego, gt_ego)
                suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
                    batch, x_t, time, ego_status_pred=suffix_ego_pred, use_gt_status=False, hist_traj=hist_traj,
                )
            else:
                suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
                    batch, x_t, time, ego_status_pred=None, use_gt_status=True, hist_traj=hist_traj,
                )
            suffix_draw_len = self.action_horizon
            suffix_stable_len = suffix_embs.shape[1] - suffix_draw_len
            if num_draws > 1:
                extra_flows = [
                    self._embed_flow_tokens(draw_x_ts[k], draw_times[k], suffix_dtype)
                    for k in range(1, num_draws)
                ]
                suffix_embs = torch.cat([suffix_embs, *extra_flows], dim=1)
                extra_len = (num_draws - 1) * suffix_draw_len
                suffix_pad_masks = torch.cat(
                    [suffix_pad_masks, torch.ones((bsz, extra_len), dtype=torch.bool, device=actions.device)], dim=1
                )
                suffix_att_masks = torch.cat(
                    [suffix_att_masks, torch.zeros((bsz, extra_len), dtype=torch.bool, device=actions.device)], dim=1
                )

        use_decoupled_lead = bool(getattr(self, "lead_flow_decoupled_mask", False))
        custom_suffix_2d = (
            self._build_custom_suffix_2d_mask(
                suffix_pad_masks, suffix_att_masks,
                stable_len=suffix_stable_len, draw_len=suffix_draw_len,
                num_draws=num_draws, lead_decoupled=use_decoupled_lead,
            )
            if (num_draws > 1 or use_decoupled_lead) else None
        )

        if self.qwen3_vl_with_expert.qwen3_vl.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
            perception_embs = perception_embs.to(dtype=torch.bfloat16)
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)

        if self.vlm_grad_scale != 1.0:
            s = self.vlm_grad_scale
            prefix_embs = prefix_embs * 1.0
            prefix_embs.register_hook(lambda g: g * s)
            perception_embs = perception_embs * 1.0
            perception_embs.register_hook(lambda g: g * s)
            suffix_embs = suffix_embs * 1.0
            suffix_embs.register_hook(lambda g: g * s)

        prefix_pos_ids, rope_deltas = self.get_position_ids(prefix_input_ids, all_image_grids, prefix_pad_masks)
        max_prefix_pos = prefix_pos_ids.max(dim=0).values.max(dim=-1, keepdim=True).values

        perception_len = perception_embs.shape[1]
        perception_range = torch.arange(1, perception_len + 1, device=actions.device).view(1, -1).expand(bsz, -1)
        perception_pos_ids_1d = max_prefix_pos + perception_range
        if perception_len > 0:
            max_perception_pos = perception_pos_ids_1d.max(dim=-1, keepdim=True).values
        else:
            max_perception_pos = max_prefix_pos
        perception_pos_ids_3d = torch.stack([perception_pos_ids_1d] * 3, dim=0)

        suffix_len = suffix_embs.shape[1]
        if num_draws == 1:
            suffix_range = torch.arange(1, suffix_len + 1, device=actions.device).view(1, -1).expand(bsz, -1)
        else:
            # Repeat identical suffix RoPE positions for every packed noise draw so each draw matches K=1 exactly.
            stable_pos = torch.arange(1, suffix_stable_len + 1, device=actions.device)
            draw_pos = torch.arange(suffix_stable_len + 1, suffix_stable_len + suffix_draw_len + 1, device=actions.device)
            suffix_range = torch.cat([stable_pos, *[draw_pos for _ in range(num_draws)]], dim=0).view(1, -1).expand(bsz, -1)
        suffix_pos_ids_1d = max_perception_pos + suffix_range
        suffix_pos_ids_3d = torch.stack([suffix_pos_ids_1d] * 3, dim=0)

        position_ids = torch.cat([prefix_pos_ids, perception_pos_ids_3d, suffix_pos_ids_3d], dim=2)

        prefix_len = prefix_embs.shape[1]
        det_len = perception_lengths['det']
        map_len = perception_lengths['map']
        occ_len = perception_lengths['occ']
        ego_len = perception_lengths['ego']
        motion_len = perception_lengths['motion']

        att_mask_input = None
        q_len_rounded = None
        frozen_prefix = self._prefix_is_frozen(prefix_embs)

        if self.attn_implementation == "flex" and not self.enable_knowledge_insulation:
            _prompt_only_len_key = prompt_only_len if self.enable_traj_ar else -1
            _bm_key = (bsz, prefix_len, perception_len, suffix_len, _prompt_only_len_key)
            if self._cached_block_mask is None or self._cached_block_mask_key != _bm_key:
                block_mask, q_len_rounded = build_blockmask_unidrive(
                    bsz=bsz,
                    hq=self.qwen3_vl_with_expert.qwen3_vl.config.text_config.num_attention_heads,
                    prefix_len=prefix_len,
                    perception_len=perception_len,
                    suffix_len=suffix_len,
                    device=actions.device,
                    compile_blockmask=True,
                    prompt_only_len=_prompt_only_len_key,
                )
                self._cached_block_mask = block_mask
                self._cached_q_len_rounded = q_len_rounded
                self._cached_block_mask_key = _bm_key
            block_mask = self._cached_block_mask
            q_len_rounded = self._cached_q_len_rounded
            att_mask_input = block_mask
        elif not frozen_prefix:
            att_2d_masks = self._training_attention_masks(
                prefix_pad_masks, prefix_att_masks, perception_pad_masks, perception_att_masks,
                suffix_pad_masks, suffix_att_masks, prompt_only_len if self.enable_traj_ar else -1,
                custom_suffix_2d=custom_suffix_2d,
            )
            if batch.traj_answer_ids is not None:
                for b_idx in range(bsz):
                    p_len = batch.prompt_lens[b_idx]
                    real_ans_len = (
                        int(batch.traj_answer_lens[b_idx])
                        if batch.traj_answer_lens is not None and b_idx < len(batch.traj_answer_lens)
                        else int(batch.traj_answer_mask[b_idx].sum().item())
                    )
                    att_2d_masks[b_idx, prefix_len:, p_len:p_len + real_ans_len] = False
            att_mask_input = self._prepare_attention_masks_4d(att_2d_masks)

        stats = {}
        perception_out = None
        knowledge_insulation_loss = None

        if self.enable_knowledge_insulation:
            self.qwen3_vl_with_expert.qwen3_vl.language_model.config._attn_implementation = "sdpa"
            self.qwen3_vl_with_expert.qwen3_perception_expert.config._attn_implementation = "sdpa"
            self.qwen3_vl_with_expert.qwen3_action_expert.config._attn_implementation = "sdpa"

            def _to_list_tuple(past_kv):
                if hasattr(past_kv, 'key_cache'):
                    return [(past_kv.key_cache[i], past_kv.value_cache[i])
                            for i in range(len(past_kv.key_cache))]
                return list(past_kv)

            def _to_dynamic_cache(kv_list):
                from transformers import DynamicCache
                cache = DynamicCache()
                for layer_idx, (k, v) in enumerate(kv_list):
                    cache.update(k, v, layer_idx)
                return cache

            def _detach_kv(past_kv):
                kv_list = _to_list_tuple(past_kv)
                detached = [(kv[0].detach(), kv[1].detach()) for kv in kv_list]
                return _to_dynamic_cache(detached)

            prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_att_4d = self._prepare_attention_masks_4d(prefix_att_2d)
            prefix_pos_ids_sliced = position_ids[..., :prefix_len]

            self.gradient_checkpointing_disable()
            (prefix_out, _, _), past_key_values, _ = self.qwen3_vl_with_expert.forward(
                attention_mask=prefix_att_4d,
                position_ids=prefix_pos_ids_sliced,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None, None],
                use_cache=True,
                deepstack_visual_embeds=_ds_embeds,
                visual_pos_masks=_visual_pos_masks,
            )
            knowledge_insulation_loss = self._knowledge_insulation_prompt_loss(prefix_out, batch)
            if knowledge_insulation_loss is not None:
                # Main's later train_vlm assignment intentionally replaces this key when enabled.
                stats["loss_ar"] = knowledge_insulation_loss

            kv_list = _to_list_tuple(past_key_values)
            kv_list_sliced = [
                (kv[0][:, :, :prompt_only_len, :].detach().to(torch.float16),
                 kv[1][:, :, :prompt_only_len, :].detach().to(torch.float16))
                for kv in kv_list
            ]
            past_key_values = _to_dynamic_cache(kv_list_sliced)

            valid_prompt_mask = torch.zeros(
                (bsz, prompt_only_len), dtype=torch.bool, device=actions.device
            )
            for b_idx in range(bsz):
                valid_prompt_mask[b_idx, :batch.prompt_lens[b_idx]] = True

            prompt_pad_2d_for_percep = valid_prompt_mask[:, None, :].expand(bsz, perception_len, prompt_only_len)
            percep_att_2d = make_att_2d_masks(perception_pad_masks, perception_att_masks)
            percep_full_att_2d = torch.cat([prompt_pad_2d_for_percep, percep_att_2d], dim=2)
            percep_full_att_4d = self._prepare_attention_masks_4d(percep_full_att_2d)
            percep_pos_ids_sliced = position_ids[..., prefix_len:prefix_len + perception_len]

            (_, perception_out, _), past_key_values, _ = self.qwen3_vl_with_expert.forward(
                attention_mask=percep_full_att_4d,
                position_ids=percep_pos_ids_sliced,
                past_key_values=past_key_values,
                inputs_embeds=[None, perception_embs, None],
                use_cache=True,
            )

            past_key_values = _detach_kv(past_key_values)
            kv_full = _to_list_tuple(past_key_values)
            kv_full_fp16 = [
                (kv[0].to(torch.float16), kv[1].to(torch.float16))
                for kv in kv_full
            ]
            past_key_values = _to_dynamic_cache(kv_full_fp16)

            if self._use_gradient_checkpointing:
                self.gradient_checkpointing_enable()

            cached_len = prompt_only_len + perception_len
            prompt_percep_pad = torch.cat([valid_prompt_mask, perception_pad_masks], dim=1)
            cached_pad_2d = prompt_percep_pad[:, None, :].expand(bsz, suffix_len, cached_len)
            suffix_att_2d = (
                custom_suffix_2d if custom_suffix_2d is not None
                else make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
            )
            full_att_2d_mixed = torch.cat([cached_pad_2d, suffix_att_2d], dim=2)
            suffix_att_4d = self._prepare_attention_masks_4d(full_att_2d_mixed)
            suffix_pos_ids_sliced = position_ids[..., prefix_len + perception_len:]

            (_, _, suffix_out), _, _ = self.qwen3_vl_with_expert.forward(
                attention_mask=suffix_att_4d,
                position_ids=suffix_pos_ids_sliced,
                past_key_values=past_key_values,
                inputs_embeds=[None, None, suffix_embs],
                use_cache=False,
            )
        elif frozen_prefix:
            prefix_out, perception_out, suffix_out = self._forward_frozen_prefix(
                prefix_embs, perception_embs, suffix_embs, prefix_pad_masks, prefix_att_masks, perception_pad_masks,
                perception_att_masks, suffix_pad_masks, suffix_att_masks, position_ids, _ds_embeds, _visual_pos_masks,
                custom_suffix_2d=custom_suffix_2d)
        else:
            def forward_func(prefix_embs, perception_embs, suffix_embs, att_mask, position_ids, _unused_return_middle_layers, q_len_rnd, ds_embeds, vis_pos_masks):
                outputs, _, middle_layer_outputs = self.qwen3_vl_with_expert.forward(
                    attention_mask=att_mask,
                    position_ids=position_ids,
                    past_key_values=None,
                    inputs_embeds=[prefix_embs, perception_embs, suffix_embs],
                    use_cache=False,
                    return_middle_layers=None,
                    q_len_rounded=q_len_rnd,
                    deepstack_visual_embeds=ds_embeds,
                    visual_pos_masks=vis_pos_masks,
                )
                return outputs, middle_layer_outputs

            (outputs_embeds, _middle_layer_outs_unused) = self._apply_checkpoint(
                forward_func,
                prefix_embs,
                perception_embs,
                suffix_embs,
                att_mask_input,
                position_ids,
                None,
                q_len_rounded,
                _ds_embeds,
                _visual_pos_masks,
            )
            prefix_out, perception_out, suffix_out = outputs_embeds

        if self.coc_language_prompt and prefix_out is not None and self.train_vlm:
            stats["loss_coc_language"] = self._coc_language_loss(batch, prefix_out)

        loss_traj_ar = prefix_embs.sum() * 0.0
        if self.enable_traj_ar and self.train_vlm and batch.traj_labels is not None:
            lm_head = self.qwen3_vl_with_expert.qwen3_vl.lm_head
            answer_len = batch.traj_labels.shape[1]
            loss_sum = prefix_embs.sum() * 0.0
            for i in range(bsz):
                p_len = batch.prompt_lens[i]
                pred_hidden_i = prefix_out[i, p_len - 1: p_len - 1 + answer_len, :]
                pred_logits_i = lm_head(pred_hidden_i.to(lm_head.weight.dtype))
                loss_sum = loss_sum + F.cross_entropy(
                    pred_logits_i,
                    batch.traj_labels[i],
                    ignore_index=-100,
                )
            loss_traj_ar = (loss_sum / bsz) * self.traj_ar_loss_weight

        loss_depth_val = self.compute_depth_loss(
            prefix_embs, prefix_out, prefix_input_ids, all_image_grids, gt_depth, focal, bsz
        )

        d0 = 0
        d1 = d0 + det_len
        m0 = d1
        m1 = m0 + map_len
        o0 = m1
        o1 = o0 + occ_len
        e0 = o1
        e1 = e0 + ego_len
        t0 = e1
        t1 = t0 + motion_len

        if perception_out is not None:
            det_out_vlm = perception_out[:, d0:d1]
            map_out_vlm = perception_out[:, m0:m1]
            occ_out = perception_out[:, o0:o1]
            ego_out = perception_out[:, e0:e1] if ego_len > 0 else None
            motion_out_vlm = perception_out[:, t0:t1]

            target_dtype = self.det_proj.weight.dtype
            proj_dtype = self.det_proj.weight.dtype
            motion_token_256 = stage1_outs.get('motion_token', None)
            ego_feat_stage1 = stage1_outs['ego_instance_feature']

            det_feat_fused = self.det_proj(det_out_vlm.to(proj_dtype)).to(torch.float32)
            map_feat_fused = self.map_proj(map_out_vlm.to(proj_dtype)).to(torch.float32)
            ego_feat_fused = (
                self.ego_proj_down(ego_out.to(proj_dtype)).to(torch.float32)
                if ego_out is not None
                else ego_feat_stage1.to(torch.float32)
            )
            motion_feat_fused = (
                self.motion_proj_down(motion_out_vlm.to(proj_dtype)).to(torch.float32)
                if motion_token_256 is not None
                else None
            )

            vlm_enhanced = {
                'det_feat': det_feat_fused.to(target_dtype),
                'map_feat': map_feat_fused.to(target_dtype),
                'ego_feat': ego_feat_fused.to(target_dtype),
            }
            if motion_feat_fused is not None:
                vlm_enhanced['motion_feat'] = motion_feat_fused.to(target_dtype)

            stage2_outs = self.unified_decoder.forward_stage2(vlm_enhanced, feature_maps_daf, perception_metas)

            gt_map_labels_val = gt_map_labels.data if hasattr(gt_map_labels, 'data') else gt_map_labels
            gt_map_pts_val = gt_map_pts.data if hasattr(gt_map_pts, 'data') else gt_map_pts
            gt_boxes_list = None
            gt_labels_list = None
            if gt_bboxes_3d is not None:
                gt_boxes_list = gt_bboxes_3d.data if hasattr(gt_bboxes_3d, 'data') else gt_bboxes_3d
                gt_boxes_list = [x.tensor.to(actions.device) if hasattr(x, 'tensor') else x.to(actions.device) for x in gt_boxes_list]
            if gt_labels_3d is not None:
                gt_labels_list = gt_labels_3d.data if hasattr(gt_labels_3d, 'data') else gt_labels_3d
                gt_labels_list = [x.to(actions.device) for x in gt_labels_list]

            perception_data = {
                'gt_bboxes_3d': gt_boxes_list,
                'gt_labels_3d': gt_labels_list,
                'gt_map_labels': gt_map_labels_val,
                'gt_map_pts': gt_map_pts_val,
                'ego_status': ego_status,
                'ego_status_mask': kwargs.get('ego_status_mask'),
                'gt_task_valid': gt_task_valid,
                'gt_agent_fut_trajs': gt_agent_fut_trajs,
                'gt_agent_fut_masks': gt_agent_fut_masks,
            }
            perception_losses = self.unified_decoder.loss(stage1_outs, stage2_outs, perception_data)
            stats.update(perception_losses)
        else:
            occ_out = torch.zeros((bsz, occ_len, self.vlm_hidden_size), device=actions.device, dtype=torch.float32)
            ego_out = None

        plan_indices = valid_indices("planning")
        if num_draws == 1:
            model_out = self._apply_checkpoint(self._project_action_output, suffix_out[:, -self.action_horizon:])
            t_exp = time[:, None, None].to(dtype=torch.float32)
            pred_x_gt = x_t.to(dtype=torch.float32) - t_exp * model_out
            draw_pred_x_gts = [pred_x_gt]
            if self.loss_planning is not None and (plan_indices is None or plan_indices.numel()):
                _pred_x0_norm = x_t.to(dtype=torch.float32) - t_exp * model_out
                planning_loss = self.loss_planning(
                    select_batch(model_out, plan_indices), select_batch(u_t, plan_indices),
                    select_batch(time, plan_indices),
                    gt_ego_fut_masks=select_batch(gt_ego_fut_masks, plan_indices),
                    pred_x0=select_batch(_pred_x0_norm, plan_indices),
                    gt_x0=select_batch(actions, plan_indices),
                )
            else:
                planning_loss = model_out.sum() * 0.0
        else:
            draw_model_outs = []
            draw_pred_x_gts = []
            draw_plan_losses = []
            for k in range(num_draws):
                draw_start = suffix_stable_len + k * suffix_draw_len
                traj_slice = suffix_out[:, draw_start + suffix_draw_len - self.action_horizon: draw_start + suffix_draw_len]
                m_k = self._apply_checkpoint(self._project_action_output, traj_slice)
                tk_exp = draw_times[k][:, None, None].to(dtype=torch.float32)
                pred_x0_k = draw_x_ts[k].to(dtype=torch.float32) - tk_exp * m_k
                draw_model_outs.append(m_k)
                draw_pred_x_gts.append(pred_x0_k)
                if self.loss_planning is not None and (plan_indices is None or plan_indices.numel()):
                    draw_plan_losses.append(self.loss_planning(
                        select_batch(m_k, plan_indices), select_batch(draw_u_ts[k], plan_indices),
                        select_batch(draw_times[k], plan_indices),
                        gt_ego_fut_masks=select_batch(gt_ego_fut_masks, plan_indices),
                        pred_x0=select_batch(pred_x0_k, plan_indices),
                        gt_x0=select_batch(actions, plan_indices),
                    ))
            model_out = draw_model_outs[0]
            pred_x_gt = draw_pred_x_gts[0]
            planning_loss = (
                sum(draw_plan_losses) / float(len(draw_plan_losses))
                if draw_plan_losses else sum(m.sum() for m in draw_model_outs) * 0.0
            )

        stats["loss_planning"] = planning_loss
        if getattr(self, "lead_route_flow", False):
            if plan_indices is None or plan_indices.numel():
                if num_draws == 1:
                    stats.update(self._lead_flow_losses(
                        select_batch(suffix_out, plan_indices),
                        select_batch(route_actions, plan_indices),
                        select_batch(route_x_t, plan_indices),
                        select_batch(route_u_t, plan_indices),
                        select_batch(time, plan_indices),
                        select_batch(kwargs.get("gt_route"), plan_indices),
                        select_batch(pred_x_gt, plan_indices),
                        select_batch(_gt_trajs_raw, plan_indices),
                        select_batch(gt_ego_fut_masks, plan_indices),
                        select_batch(kwargs.get("gt_target_speed"), plan_indices),
                        select_batch(kwargs.get("gt_brake"), plan_indices),
                    ))
                else:
                    gt_route_sel = select_batch(kwargs.get("gt_route"), plan_indices)
                    gt_speed_sel = select_batch(kwargs.get("gt_target_speed"), plan_indices)
                    gt_brake_sel = select_batch(kwargs.get("gt_brake"), plan_indices)
                    if gt_route_sel is None or gt_speed_sel is None or gt_brake_sel is None:
                        raise ValueError("LEAD flow training requires gt_route, gt_target_speed, and gt_brake")
                    sel_suffix = select_batch(suffix_out, plan_indices)
                    speed_dtype = self.target_speed_out_proj[0].weight.dtype
                    speed_logits = self.target_speed_out_proj(sel_suffix[:, N_STATUS].to(speed_dtype)).float()
                    loss_target_speed = F.cross_entropy(
                        speed_logits, self._lead_speed_labels(gt_speed_sel.float(), gt_brake_sel))
                    route_losses, cons_losses = [], []
                    for k in range(num_draws):
                        r_start = N_FLOW_STABLE + k * N_FLOW_JOINT
                        r_hidden = sel_suffix[:, r_start: r_start + N_ROUTE]
                        lr_k, lc_k = self._lead_flow_route_and_consistency_losses(
                            r_hidden,
                            select_batch(draw_route_x_ts[k], plan_indices),
                            select_batch(draw_route_u_ts[k], plan_indices),
                            select_batch(draw_times[k], plan_indices),
                            gt_route_sel,
                            select_batch(draw_pred_x_gts[k], plan_indices),
                            select_batch(_gt_trajs_raw, plan_indices),
                            select_batch(gt_ego_fut_masks, plan_indices),
                        )
                        route_losses.append(lr_k)
                        if lc_k is not None:
                            cons_losses.append(lc_k)
                    stats["loss_spatial_route"] = sum(route_losses) / float(num_draws)
                    stats["loss_target_speed"] = loss_target_speed
                    if cons_losses:
                        stats["loss_route_traj_consistency"] = sum(cons_losses) / float(len(cons_losses))
            else:
                stats.update(self._lead_flow_zero_losses(suffix_out))
        elif getattr(self, "is_lead", False) and (plan_indices is None or plan_indices.numel()):
            route, waypoints, logits = self._decode_lead_stable(select_batch(suffix_out[:, :N_STABLE], plan_indices))
            stats.update(self._lead_planning_losses(
                route, waypoints, logits, select_batch(kwargs.get("gt_route"), plan_indices),
                select_batch(_gt_trajs_raw, plan_indices), select_batch(kwargs.get("gt_target_speed"), plan_indices),
                select_batch(kwargs.get("gt_brake"), plan_indices)))

        _pred_abs = None
        if pred_x_gt is not None and (
            self.collision_loss_fn is not None or
            self.map_bound_loss_fn is not None or
            self.map_dir_loss_fn is not None
        ):
            geom = pred_x_gt[..., :2].detach() if self.detach_plan_geometry else pred_x_gt[..., :2]
            _pred_deltas = self.denorm_delta(geom.float())
            _pred_abs = torch.cumsum(_pred_deltas, dim=1)

        collision_indices = valid_indices("geometry", ("det",))
        if self.collision_loss_fn is not None:
            if gt_bboxes_3d is not None and _pred_abs is not None and (collision_indices is None or collision_indices.numel()):
                loss_collision = self.collision_loss_fn(
                    select_batch(_pred_abs, collision_indices), select_batch(gt_bboxes_3d, collision_indices),
                    select_batch(gt_ego_fut_masks, collision_indices))
            else:
                loss_collision = _pred_abs.sum() * 0.0 if _pred_abs is not None else model_out.sum() * 0.0
            stats["loss_collision"] = self.collision_loss_weight * loss_collision

        map_geometry_indices = valid_indices("geometry", ("map",))
        if self.map_bound_loss_fn is not None:
            _gt_map_pts = gt_map_pts.data if hasattr(gt_map_pts, 'data') else gt_map_pts
            _gt_map_labels = gt_map_labels.data if hasattr(gt_map_labels, 'data') else gt_map_labels
            if gt_map_pts is not None and _pred_abs is not None and (map_geometry_indices is None or map_geometry_indices.numel()):
                loss_map_bound = self.map_bound_loss_fn(
                    select_batch(_pred_abs, map_geometry_indices), select_batch(_gt_map_pts, map_geometry_indices),
                    select_batch(_gt_map_labels, map_geometry_indices),
                    select_batch(gt_ego_fut_masks, map_geometry_indices))
            else:
                loss_map_bound = _pred_abs.sum() * 0.0 if _pred_abs is not None else model_out.sum() * 0.0
            stats["loss_map_bound"] = self.map_bound_loss_weight * loss_map_bound

        if self.map_dir_loss_fn is not None:
            _gt_map_pts = gt_map_pts.data if hasattr(gt_map_pts, 'data') else gt_map_pts
            _gt_map_labels = gt_map_labels.data if hasattr(gt_map_labels, 'data') else gt_map_labels
            if gt_map_pts is not None and _pred_abs is not None and (map_geometry_indices is None or map_geometry_indices.numel()):
                loss_map_dir = self.map_dir_loss_fn(
                    select_batch(_pred_abs, map_geometry_indices), select_batch(_gt_map_pts, map_geometry_indices),
                    select_batch(_gt_map_labels, map_geometry_indices),
                    select_batch(gt_ego_fut_masks, map_geometry_indices))
            else:
                loss_map_dir = _pred_abs.sum() * 0.0 if _pred_abs is not None else model_out.sum() * 0.0
            stats["loss_map_dir"] = self.map_dir_loss_weight * loss_map_dir

        if self.use_occ_tokens:
            occ_indices = valid_indices("occupancy")
            if gt_task_valid is not None and occ_indices is None and gt_occ_dense is None:
                raise ValueError("occupancy supervision is valid but gt_occ_dense is missing")
            if gt_occ_dense is not None and perception_out is not None and (occ_indices is None or occ_indices.numel()):
                occ_target = select_batch(gt_occ_dense, occ_indices)
                if isinstance(occ_target, list):
                    if any(target is None for target in occ_target):
                        raise ValueError("gt_occ_dense is missing for a sample marked occupancy-valid")
                    occ_target = torch.stack(occ_target)
                occ_target = occ_target.permute(0, 3, 1, 2).long()
                occ_logits = self.occ_decoder(select_batch(occ_out, occ_indices))
                loss_occ = F.cross_entropy(occ_logits.float(), occ_target)
            else:
                loss_occ = perception_embs.sum() * 0.0
            stats["loss_occ"] = self.occ_loss_weight * loss_occ

        loss_motion = stats.get("loss_motion", perception_embs.sum() * 0.0)

        ar_loss_total = torch.tensor(0.0, device=planning_loss.device)
        if self.train_vlm:
            if ar_batch is not None:
                ar_outputs = self.forward_ar_batch(ar_batch)
                ar_loss_total = ar_outputs['loss_ar']
                stats['loss_vlm_raw'] = ar_outputs['loss_vlm_raw']
                stats['ar_planning_ratio'] = (ar_outputs['loss_vlm_raw'] / (planning_loss.detach() + 1e-6)).detach()
            else:
                stats['loss_vlm_raw'] = torch.tensor(0.0, device=planning_loss.device)
                stats['ar_planning_ratio'] = 0.0

        stats["loss_planning"] = planning_loss
        stats["loss_depth"] = loss_depth_val

        stats.setdefault("loss_motion", loss_motion)

        if self.train_vlm:
            stats["loss_ar"] = ar_loss_total

        if self.enable_traj_ar and self.train_vlm:
            stats["loss_traj_ar"] = loss_traj_ar
        if self.train_vlm and self._wasp_loss_weight > 0:
            from .wasp import compute_wasp_regularization
            language_wasp = compute_wasp_regularization(self.qwen3_vl_with_expert.qwen3_vl.model.language_model)
            if language_wasp is None:
                raise RuntimeError("LLM peft_cfg uses WASP but no WASPLinear layers exist.")
            stats["loss_wasp"] = self._wasp_loss_weight * language_wasp
        if self.train_vlm and self._visual_wasp_loss_weight > 0:
            visual_wasp = self.qwen3_vl_with_expert.visual_wasp_regularization()
            if visual_wasp is None:
                raise RuntimeError("visual_wasp_cfg is enabled but no encoder WASPLinear layers exist.")
            stats["loss_visual_wasp"] = self._visual_wasp_loss_weight * visual_wasp

        stats.pop('loss_perception', None)
        if self.summed_planning_loss or knowledge_insulation_loss is not None:
            # Bench2Drive also returns this sum as `loss`. Its runner adds every key that contains "loss",
            # so these terms are counted again on top of loss_planning / loss_motion / loss_depth / loss_ar.
            total = planning_loss + loss_motion + ar_loss_total + loss_depth_val
            if knowledge_insulation_loss is not None:
                total = total + self.ar_loss_weight * knowledge_insulation_loss
            for geo_key in ("loss_collision", "loss_map_bound", "loss_map_dir"):
                if geo_key in stats:
                    total = total + stats[geo_key]
            stats["loss"] = total
        else:
            stats.pop('loss', None)

        return {"losses": stats}

    @torch.no_grad()
    def forward_test(
        self,
        img=None,
        timestamp=None,
        projection_mat=None,
        image_wh=None,
        gt_depth=None,
        focal=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_map_labels=None,
        gt_map_pts=None,
        gt_agent_fut_trajs=None,
        gt_agent_fut_masks=None,
        gt_ego_fut_trajs=None,
        gt_ego_fut_masks=None,
        gt_ego_fut_cmd=None,
        ego_status=None,
        num_steps: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
        hist_traj=None,
        use_gt_ego_status: bool = False,
        return_nuscenes_official: bool = False,
        **kwargs,
    ):
        batch = self._build_driving_batch(
            img=img,
            command=gt_ego_fut_cmd,
            ego_status=ego_status,
            hist_traj=hist_traj,
            include_coc_targets=False,
            **{key: kwargs[key] for key in ("target_point_previous", "target_point", "target_point_next")
               if key in kwargs},
        )
        bsz = batch.tokenized_prompt.shape[0]
        device = batch.tokenized_prompt.device
        dtype = self.qwen3_vl_with_expert.qwen3_vl.language_model.layers[0].self_attn.q_proj.weight.dtype
        num_steps = int(self.num_sample_steps if num_steps is None else num_steps)

        if noise is None:
            if getattr(self, "lead_route_flow", False):
                noise = self._lead_flow_sample_noise((bsz, self.action_horizon, self.action_dim), device, seed_offset=1)
            else:
                temp = float(getattr(self, "flow_noise_temperature", 1.0))
                if temp == 0.0:
                    noise = torch.zeros((bsz, self.action_horizon, self.action_dim), dtype=torch.float32, device=device)
                else:
                    noise = self.sample_noise((bsz, self.action_horizon, self.action_dim), device)
                    if temp != 1.0:
                        noise = noise * temp

        self.qwen3_vl_with_expert.qwen3_vl.visual.config._attn_implementation = self.hf_attn_impl

        # When CoC is active, embed_prefix runs twice on the exact same batch.images tensor.
        # Reuse the first ViT pass across the second embed_prefix call, then release immediately.
        self._reuse_vision_cache = {} if self.coc_language_prompt else None
        try:
            prefix_embs, prefix_pad_masks, prefix_att_masks, all_image_grids, prefix_input_ids, deepstack_features, raw_features, prompt_only_len = self.embed_prefix(batch)

            if prefix_embs.dtype != dtype:
                prefix_embs = prefix_embs.to(dtype)

            prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_att_2d_4d = self._inference_mask(prefix_att_2d, dtype)

            prefix_pos_ids, _ = self.get_position_ids(prefix_input_ids, all_image_grids, prefix_pad_masks)
            max_prefix_pos = prefix_pos_ids.max(dim=0).values.max(dim=-1, keepdim=True).values

            _ds_embeds = deepstack_features if self.driving_deepstack and deepstack_features is not None else None
            _vis_masks = (
                (prefix_input_ids == self.qwen3_vl_with_expert.qwen3_vl.config.image_token_id)
                if _ds_embeds is not None else None
            )

            self.qwen3_vl_with_expert.qwen3_vl.language_model.config._attn_implementation = self._inference_attn_impl

            (prefix_out, _, _), past_key_values, _ = self.qwen3_vl_with_expert.forward(
                attention_mask=prefix_att_2d_4d,
                position_ids=prefix_pos_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None, None],
                use_cache=True,
                deepstack_visual_embeds=_ds_embeds,
                visual_pos_masks=_vis_masks,
            )

            if self.coc_language_prompt:
                coc_texts = self._generate_coc_tokens(
                    batch, prefix_out, past_key_values, prefix_pad_masks, prefix_pos_ids,
                )
                batch = self._rebuild_planning_batch_with_coc(
                    batch,
                    coc_texts,
                    hist_traj=hist_traj,
                    **{key: kwargs[key] for key in ("target_point_previous", "target_point", "target_point_next")
                       if key in kwargs},
                )

                # decodes text, re-tokenizes it, and prefills a fresh planning prefix (reusing first-pass ViT output).
                # The CoC generation cache ends before the planner's rebuilt assistant answer.
                (prefix_embs, prefix_pad_masks, prefix_att_masks, all_image_grids, prefix_input_ids,
                 deepstack_features, raw_features, prompt_only_len) = self.embed_prefix(batch)
                if prefix_embs.dtype != dtype:
                    prefix_embs = prefix_embs.to(dtype)
                prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                prefix_att_2d_4d = self._inference_mask(prefix_att_2d, dtype)
                prefix_pos_ids, _ = self.get_position_ids(prefix_input_ids, all_image_grids, prefix_pad_masks)
                max_prefix_pos = prefix_pos_ids.max(dim=0).values.max(dim=-1, keepdim=True).values
                _ds_embeds = deepstack_features if self.driving_deepstack and deepstack_features is not None else None
                _vis_masks = (
                    prefix_input_ids == self.qwen3_vl_with_expert.qwen3_vl.config.image_token_id
                    if _ds_embeds is not None else None
                )
                (prefix_out, _, _), past_key_values, _ = self.qwen3_vl_with_expert.forward(
                    attention_mask=prefix_att_2d_4d,
                    position_ids=prefix_pos_ids,
                    past_key_values=None,
                    inputs_embeds=[prefix_embs, None, None],
                    use_cache=True,
                    deepstack_visual_embeds=_ds_embeds,
                    visual_pos_masks=_vis_masks,
                )
        finally:
            self._reuse_vision_cache = None

        source_features = raw_features if self.feature_source == "raw" else deepstack_features
        feature_maps = self.project_and_reshape_features(
            source_features, bsz, all_image_grids, self.feature_source
        )

        feature_maps_daf = self.prepare_for_deformable_aggregation(feature_maps)
        if not self.feat_grad:
            feature_maps_daf = [x.detach() for x in feature_maps_daf]

        head_dtype = next(self.unified_decoder.parameters()).dtype
        head_device = device
        perception_metas = {
            'img_metas': kwargs.get('img_metas'),
            'timestamp': timestamp,
            'projection_mat': projection_mat.to(device=head_device, dtype=head_dtype) if projection_mat is not None else None,
            'image_wh': image_wh.to(device=head_device, dtype=head_dtype) if image_wh is not None else None,
        }
        if perception_metas['img_metas'] is None:  # no poses to carry instances across frames
            self.reset_temporal()

        stage1_outs = self.unified_decoder.forward_stage1(feature_maps_daf, perception_metas)
        perception_embs, perception_pad_masks, perception_att_masks, perception_lengths = self.embed_perception(
            bsz, device, dtype, stage1_outs
        )

        perception_len = perception_embs.shape[1]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsz, perception_len, prefix_len)
        perception_att_2d = make_att_2d_masks(perception_pad_masks, perception_att_masks)
        perception_full_att_2d = torch.cat([prefix_pad_2d, perception_att_2d], dim=2)

        perception_full_att_2d_4d = self._inference_mask(perception_full_att_2d, dtype)

        perception_range = torch.arange(1, perception_len + 1, device=device).view(1, -1).expand(bsz, -1)
        perception_pos_ids_1d = max_prefix_pos + perception_range
        perception_pos_ids_3d = torch.stack([perception_pos_ids_1d] * 3, dim=0)

        self.qwen3_vl_with_expert.qwen3_perception_expert.config._attn_implementation = self._inference_attn_impl

        (_, perception_out, _), past_key_values, _ = self.qwen3_vl_with_expert.forward(
            attention_mask=perception_full_att_2d_4d,
            position_ids=perception_pos_ids_3d,
            past_key_values=past_key_values,
            inputs_embeds=[None, perception_embs, None],
            use_cache=True,
        )

        det_len = perception_lengths['det']
        map_len = perception_lengths['map']
        occ_len = perception_lengths['occ']
        ego_len = perception_lengths['ego']
        motion_len = perception_lengths['motion']

        d0 = 0
        d1 = d0 + det_len
        m0 = d1
        m1 = m0 + map_len
        o0 = m1
        o1 = o0 + occ_len
        e0 = o1
        e1 = e0 + ego_len
        t0 = e1
        t1 = t0 + motion_len

        stage2_outs = None

        if perception_out is not None:
            det_out_vlm = perception_out[:, d0:d1]
            map_out_vlm = perception_out[:, m0:m1]
            occ_out = perception_out[:, o0:o1]
            ego_out = perception_out[:, e0:e1] if ego_len > 0 else None
            motion_out_vlm = perception_out[:, t0:t1]

            target_dtype = self.det_proj.weight.dtype
            proj_dtype = self.det_proj.weight.dtype
            motion_token_256 = stage1_outs.get('motion_token', None)
            ego_feat_stage1 = stage1_outs['ego_instance_feature']

            det_feat_fused = self.det_proj(det_out_vlm.to(proj_dtype)).to(torch.float32)
            map_feat_fused = self.map_proj(map_out_vlm.to(proj_dtype)).to(torch.float32)
            ego_feat_fused = (
                self.ego_proj_down(ego_out.to(proj_dtype)).to(torch.float32)
                if ego_out is not None
                else ego_feat_stage1.to(torch.float32)
            )
            motion_feat_fused = (
                self.motion_proj_down(motion_out_vlm.to(proj_dtype)).to(torch.float32)
                if motion_token_256 is not None
                else None
            )

            vlm_enhanced = {
                'det_feat': det_feat_fused.to(target_dtype),
                'map_feat': map_feat_fused.to(target_dtype),
                'ego_feat': ego_feat_fused.to(target_dtype),
            }
            if motion_feat_fused is not None:
                vlm_enhanced['motion_feat'] = motion_feat_fused.to(target_dtype)

            stage2_outs = self.unified_decoder.forward_stage2(vlm_enhanced, feature_maps_daf, perception_metas)
            det_result, map_result = self.unified_decoder.post_process(stage2_outs)
        else:
            occ_out = torch.zeros((bsz, occ_len, self.vlm_hidden_size), device=device, dtype=torch.float32)
            ego_out = None
            det_result = None
            map_result = None

        cached_pad_masks = torch.cat([prefix_pad_masks, perception_pad_masks], dim=1)
        dt_val = -1.0 / num_steps
        dt_val = torch.tensor(dt_val, dtype=torch.float32, device=device)

        x_t = noise
        time_tensor = torch.tensor(1.0, dtype=torch.float32, device=device)

        if use_gt_ego_status:
            ego_status_pred = None
        elif stage2_outs and 'ego_status_list' in stage2_outs and len(stage2_outs['ego_status_list']) > 0:
            ego_status_pred = stage2_outs['ego_status_list'][-1].squeeze(1).to(torch.float32)
        else:
            ego_status_pred = x_t.new_zeros((bsz, self.ego_status_dim), dtype=torch.float32)

        if perception_len > 0:
            max_perception_pos = perception_pos_ids_1d.max(dim=-1, keepdim=True).values
        else:
            max_perception_pos = max_prefix_pos

        lead_outputs = {}
        flow_pred_route = None
        flow_speed_logits = None
        if getattr(self, "lead_route_flow", False):
            # Step 1: cache 6 stable tokens (5 status + 1 target speed) once.
            stable = self._lead_flow_stable_tokens(batch, dtype)
            stable_pad, stable_marks = self._lead_flow_suffix_masks(stable)
            prefix_mask = cached_pad_masks[:, None, :].expand(bsz, N_FLOW_STABLE, -1)
            stable_mask = torch.cat((prefix_mask, make_att_2d_masks(stable_pad, stable_marks)), dim=2)
            stable_hidden, past_key_values = self._run_action_expert(
                stable, stable_mask, past_key_values, max_perception_pos, use_cache=True)
            if past_key_values is None:
                raise RuntimeError("LEAD flow planning did not return an attention cache after stable tokens")
            speed_dtype = self.target_speed_out_proj[0].weight.dtype
            flow_speed_logits = self.target_speed_out_proj(stable_hidden[:, N_STATUS].to(speed_dtype)).float()
            cached_pad_masks = torch.cat((cached_pad_masks, stable_pad), dim=1)
            max_perception_pos = max_perception_pos + N_FLOW_STABLE

            # Step 2: jointly denoise 10 route heading angles + 8 4 Hz trajectory deltas in one Euler loop.
            route_noise = kwargs.get("route_noise")
            if route_noise is None:
                route_noise = self._lead_flow_sample_noise((bsz, N_ROUTE, 1), device, seed_offset=0)
            r_t = route_noise.to(device=device, dtype=torch.float32)
            if int(num_steps) > 1:
                past_key_values = _wrap_static_suffix_cache(
                    past_key_values, cached_pad_masks.shape[1], max_suffix_len=N_ROUTE + self.action_horizon
                )
            for _ in range(int(num_steps)):
                expanded_time = time_tensor.expand(bsz)
                v_r, v_t = self._denoise_lead_joint_step(
                    cached_pad_masks, past_key_values, r_t.to(dtype), x_t.to(dtype),
                    expanded_time.to(dtype), max_perception_pos)
                r_t = r_t + dt_val * v_r
                x_t = x_t + dt_val * v_t
                time_tensor += dt_val
            flow_pred_route = self._route_points_from_angles(self._denorm_route_angle(r_t))
        elif getattr(self, "is_lead", False):
            stable = self._lead_stable_tokens(batch, dtype)
            stable_pad, stable_marks = self._lead_suffix_masks(stable)
            prefix_mask = cached_pad_masks[:, None, :].expand(bsz, N_STABLE, -1)
            mask = torch.cat((prefix_mask, make_att_2d_masks(stable_pad, stable_marks)), dim=2)
            hidden, past_key_values = self._run_action_expert(
                stable, mask, past_key_values, max_perception_pos, use_cache=True)
            if past_key_values is None:
                raise RuntimeError("LEAD stable planning did not return an attention cache")
            lead_outputs = self._lead_predictions(hidden)
            cached_pad_masks = torch.cat((cached_pad_masks, stable_pad), dim=1)
            max_perception_pos = max_perception_pos + N_STABLE

        if not getattr(self, "lead_route_flow", False):
            if int(num_steps) > 1:
                max_suffix = self.action_horizon + (0 if getattr(self, "is_lead", False) else 3)
                past_key_values = _wrap_static_suffix_cache(
                    past_key_values, cached_pad_masks.shape[1], max_suffix_len=max_suffix
                )
            for _ in range(int(num_steps)):
                expanded_time = time_tensor.expand(bsz)
                v_t = self._denoise_step(
                    batch, cached_pad_masks, past_key_values, x_t.to(dtype), expanded_time.to(dtype),
                    max_perception_pos, ego_status_pred=ego_status_pred, use_gt_status=use_gt_ego_status, hist_traj=hist_traj,
                )
                x_t = x_t + dt_val * v_t
                time_tensor += dt_val

        traj_pred_meter_deltas = self.denorm_delta(x_t)
        zeros = torch.zeros((bsz, 1, 2), device=device, dtype=x_t.dtype)
        traj_pred_points_meter = zeros + torch.cumsum(traj_pred_meter_deltas, dim=1)
        if getattr(self, "lead_route_flow", False):
            lead_outputs = self._lead_flow_predictions(flow_pred_route, traj_pred_points_meter, flow_speed_logits)

        result = {
            "traj": traj_pred_points_meter,
            "det": det_result,
            "map": map_result,
        }
        if return_nuscenes_official:
            result["ego_status_pred"] = ego_status_pred
        result.update(lead_outputs)
        return result

    def _run_action_expert(self, embeddings, mask, past_key_values, max_cached_position_ids, *, use_cache=False,
                           mask_dtype=None):
        batch_size, length = embeddings.shape[:2]
        positions = max_cached_position_ids + torch.arange(
            1, length + 1, device=embeddings.device).view(1, -1).expand(batch_size, -1)
        position_ids = torch.stack((positions,) * 3, dim=0)
        if getattr(self, "is_lead", False):
            self.qwen3_vl_with_expert.qwen3_action_expert.config._attn_implementation = "eager"
            attention_mask = self._prepare_attention_masks_4d(mask)
        else:
            self.qwen3_vl_with_expert.qwen3_action_expert.config._attn_implementation = getattr(
                self, "_inference_attn_impl", "eager"
            )
            attention_mask = self._inference_mask(mask, mask_dtype or embeddings.dtype)
        outputs, cache, _ = self.qwen3_vl_with_expert.forward(
            attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=[None, None, embeddings], use_cache=use_cache)
        return outputs[2], cache

    @staticmethod
    def _trim_kv_cache(past_key_values, cached_len):
        if past_key_values is None:
            return
        if isinstance(past_key_values, _StaticSuffixCache):
            past_key_values.reset_suffix(cached_len)
            return
        if past_key_values.get_seq_length() <= cached_len:
            return
        if hasattr(past_key_values, "layers"):
            for layer in past_key_values.layers:
                if getattr(layer, "is_initialized", False):
                    layer.keys = layer.keys[:, :, :cached_len]
                    layer.values = layer.values[:, :, :cached_len]
        elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            for idx in range(len(past_key_values.key_cache)):
                past_key_values.key_cache[idx] = past_key_values.key_cache[idx][:, :, :cached_len]
                past_key_values.value_cache[idx] = past_key_values.value_cache[idx][:, :, :cached_len]

    def _denoise_lead_joint_step(self, cached_pad_masks, past_key_values, r_t, x_t, timestep, max_cached_position_ids):
        batch_size, cached_len = cached_pad_masks.shape
        trim = getattr(self, "_trim_kv_cache", None)
        if trim is not None:
            trim(past_key_values, cached_len)
        else:
            QwenVL3APlanningHead._trim_kv_cache(past_key_values, cached_len)
        dtype = self.qwen3_vl_with_expert.qwen3_vl.language_model.layers[0].self_attn.q_proj.weight.dtype
        embeds = self._lead_flow_joint_tokens(r_t, x_t, timestep, dtype)
        length = embeds.shape[1]
        if getattr(self, "lead_flow_decoupled_mask", False):
            mask = self._lead_flow_decoupled_joint_mask(batch_size, cached_pad_masks, x_t.device)
        else:
            mask = torch.cat((
                cached_pad_masks[:, None, :].expand(batch_size, length, cached_len),
                torch.ones((batch_size, length, length), dtype=torch.bool, device=x_t.device),
            ), dim=2)
        hidden, _ = self._run_action_expert(embeds, mask, past_key_values, max_cached_position_ids, mask_dtype=x_t.dtype)
        v_r = self._project_route_output(hidden[:, :N_ROUTE])
        v_t = self._project_action_output(hidden[:, N_ROUTE:])
        return v_r, v_t

    def _denoise_step(self, batch, cached_pad_masks, past_key_values, x_t, timestep, max_cached_position_ids,
                      *, ego_status_pred: Optional[torch.Tensor] = None, use_gt_status: bool = False, hist_traj=None):
        batch_size, cached_len = cached_pad_masks.shape
        # Each denoise step appends suffix keys. Preserve the prefix, including LEAD's cached queries.
        trim = getattr(self, "_trim_kv_cache", None)
        if trim is not None:
            trim(past_key_values, cached_len)
        else:
            QwenVL3APlanningHead._trim_kv_cache(past_key_values, cached_len)

        if getattr(self, "is_lead", False):
            dtype = self.qwen3_vl_with_expert.qwen3_vl.language_model.layers[0].self_attn.q_proj.weight.dtype
            embeds = self._embed_flow_tokens(x_t, timestep, dtype)
            length = embeds.shape[1]
            mask = torch.ones((batch_size, length, cached_len + length), dtype=torch.bool, device=x_t.device)
        else:
            embeds, pad, marks = self.embed_suffix(
                batch, x_t, timestep, ego_status_pred=ego_status_pred,
                use_gt_status=use_gt_status, hist_traj=hist_traj)
            prefix_mask = cached_pad_masks[:, None, :].expand(batch_size, embeds.shape[1], cached_len)
            mask = torch.cat((prefix_mask, make_att_2d_masks(pad, marks)), dim=2)
        hidden, _ = self._run_action_expert(embeds, mask, past_key_values, max_cached_position_ids,
                                           mask_dtype=x_t.dtype)
        return self._project_action_output(hidden[:, -self.action_horizon:])

    def forward_ar_batch(self, ar_batch):
        input_ids = ar_batch['ar_input_ids']
        labels    = ar_batch['ar_labels']
        device    = input_ids.device
        tokenizer = self.qwen3_vl_with_expert.processor.tokenizer

        raw_pv = ar_batch.get('ar_pixel_values', None)
        pixel_values_tensor = None
        if raw_pv is not None:
            flat = []
            for item in raw_pv:
                if isinstance(item, (list, tuple)):
                    for t in item:
                        flat.append(t.to(device))
                else:
                    flat.append(item.to(device))
            if flat:
                pixel_values_tensor = torch.cat(flat, dim=0)

        raw_thw = ar_batch.get('ar_image_grid_thw', None)
        flat_image_grid_thw = None
        if raw_thw is not None:
            if isinstance(raw_thw, (list, tuple)):
                parts = [t.to(device) for t in raw_thw if t is not None]
                if parts:
                    flat_image_grid_thw = torch.cat(parts, dim=0)
            elif torch.is_tensor(raw_thw):
                if raw_thw.dim() == 3:
                    flat_image_grid_thw = raw_thw.reshape(-1, 3).to(device)
                else:
                    flat_image_grid_thw = raw_thw.to(device)

        attention_mask = (input_ids != tokenizer.pad_token_id).long()

        position_ids, _ = self.qwen3_vl_with_expert.vlm_base.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=flat_image_grid_thw,
            video_grid_thw=None,
            attention_mask=attention_mask,
        )

        self.qwen3_vl_with_expert.qwen3_vl.language_model.config._attn_implementation = self.hf_attn_impl
        self.qwen3_vl_with_expert.qwen3_vl.visual.config._attn_implementation = self.hf_attn_impl

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = self.qwen3_vl_with_expert.qwen3_vl(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values_tensor,
                image_grid_thw=flat_image_grid_thw,
                position_ids=position_ids,
                labels=labels,
                use_cache=False,
            )

        self.qwen3_vl_with_expert.qwen3_vl.language_model.config._attn_implementation = self.hf_attn_impl
        self.qwen3_vl_with_expert.qwen3_vl.visual.config._attn_implementation = self.hf_attn_impl
        loss_vlm = outputs.loss

        return dict(
            loss_ar=self.ar_loss_weight * loss_vlm,
            loss_vlm_raw=loss_vlm.detach(),
        )
