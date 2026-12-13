from typing import Dict, List, Optional, Tuple
from pathlib import Path
from tempfile import NamedTemporaryFile
import gzip
import json
import logging
import os
import pickle

import torch
from tqdm import tqdm

from navsim.common.dataloader import SceneLoader
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder

logger = logging.getLogger(__name__)

CACHE_INDEX_NAME = "valid_cache_index.json"


def load_feature_target_from_pickle(path: Path) -> Dict[str, torch.Tensor]:
    """Helper function to load pickled feature/target from path."""
    with gzip.open(path, "rb") as f:
        data_dict: Dict[str, torch.Tensor] = pickle.load(f)
    return data_dict


def dump_feature_target_to_pickle(path: Path, data_dict: Dict[str, torch.Tensor]) -> None:
    """Atomically save pickled feature/target dict to a gzipped cache file."""
    path = Path(path)
    temporary_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with gzip.GzipFile(filename="", mode="wb", fileobj=temporary, compresslevel=1) as archive:
                pickle.dump(data_dict, archive)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def transform_targets_after_load(
    targets: Dict[str, torch.Tensor],
    target_builders: Optional[List[AbstractTargetBuilder]],
) -> Dict[str, torch.Tensor]:
    """Applies optional target transforms after loading waypoint targets from cache."""
    transformed_targets = targets
    for builder in target_builders or []:
        transform_fn = getattr(builder, "transform_cached_targets", None)
        if callable(transform_fn):
            transformed_targets = transform_fn(transformed_targets)
    return transformed_targets


def is_nonzero_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def load_valid_cache_paths(
    cache_path: Optional[Path],
    feature_builders: List[AbstractFeatureBuilder],
    target_builders: List[AbstractTargetBuilder],
    log_names: Optional[List] = None,
) -> Dict[str, Path]:
    """Load token -> cache dir. Reuses JSON index when builders match."""
    if cache_path is None:
        return {}
    cache_path = Path(cache_path)
    if not cache_path.is_dir():
        return {}

    builder_names = [b.get_unique_name() for b in list(feature_builders) + list(target_builders)]
    index_path = cache_path / CACHE_INDEX_NAME
    log_filter = {Path(name).name for name in log_names} if log_names is not None else None

    def from_rel(tokens_rel: Dict[str, str]) -> Dict[str, Path]:
        valid: Dict[str, Path] = {}
        for token, rel in tokens_rel.items():
            rel_path = Path(rel)
            if log_filter is not None and rel_path.parts[0] not in log_filter:
                continue
            token_path = cache_path / rel_path
            if not all(is_nonzero_file(token_path / f"{name}.gz") for name in builder_names):
                continue
            valid[token] = token_path
        return valid

    if index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            if data.get("builders") == builder_names and isinstance(data.get("tokens"), dict):
                return from_rel(data["tokens"])
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    tokens_rel: Dict[str, str] = {}
    for log_path in cache_path.iterdir():
        if not log_path.is_dir() or log_path.name == "metadata":
            continue
        for token_path in log_path.iterdir():
            if not token_path.is_dir():
                continue
            if all(is_nonzero_file(token_path / f"{name}.gz") for name in builder_names):
                tokens_rel[token_path.name] = f"{log_path.name}/{token_path.name}"
    return from_rel(tokens_rel)


class CacheOnlyDataset(torch.utils.data.Dataset):
    """Dataset wrapper for feature/target datasets from cache only."""

    def __init__(
        self,
        cache_path: str,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        log_names: Optional[List[str]] = None,
    ):
        super().__init__()
        assert Path(cache_path).is_dir(), f"Cache path {cache_path} does not exist!"
        self._cache_path = Path(cache_path)

        if log_names is not None:
            self.log_names = [Path(log_name) for log_name in log_names if (self._cache_path / log_name).is_dir()]
        else:
            self.log_names = [log_name for log_name in self._cache_path.iterdir()]

        self._feature_builders = feature_builders
        self._target_builders = target_builders
        self._valid_cache_paths: Dict[str, Path] = load_valid_cache_paths(
            cache_path=self._cache_path,
            feature_builders=self._feature_builders,
            target_builders=self._target_builders,
            log_names=self.log_names,
        )
        self.tokens = list(self._valid_cache_paths.keys())

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        return self._load_scene_with_token(self.tokens[idx])

    def _load_scene_with_token(self, token: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        token_path = self._valid_cache_paths[token]

        features: Dict[str, torch.Tensor] = {}
        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            features.update(data_dict)

        targets: Dict[str, torch.Tensor] = {}
        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            targets.update(data_dict)
        targets = transform_targets_after_load(targets, self._target_builders)

        return (features, targets)


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        scene_loader: SceneLoader,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        cache_path: Optional[str] = None,
        force_cache_computation: bool = False,
    ):
        super().__init__()
        self._scene_loader = scene_loader
        self._feature_builders = feature_builders
        self._target_builders = target_builders

        self._cache_path: Optional[Path] = Path(cache_path) if cache_path else None
        self._force_cache_computation = force_cache_computation
        self._valid_cache_paths: Dict[str, Path] = self._load_valid_caches(
            self._cache_path, feature_builders, target_builders
        )

        if self._cache_path is not None:
            self.cache_dataset()

    @staticmethod
    def _load_valid_caches(
        cache_path: Optional[Path],
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
    ) -> Dict[str, Path]:
        return load_valid_cache_paths(cache_path, feature_builders, target_builders)

    def _cache_scene_with_token(self, token: str) -> None:
        scene = self._scene_loader.get_scene_from_token(token)
        agent_input = scene.get_agent_input()

        metadata = scene.scene_metadata
        token_path = self._cache_path / metadata.log_name / metadata.initial_token
        os.makedirs(token_path, exist_ok=True)

        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            if not self._force_cache_computation and is_nonzero_file(data_dict_path):
                continue
            data_dict = builder.compute_features(agent_input)
            dump_feature_target_to_pickle(data_dict_path, data_dict)

        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            if not self._force_cache_computation and is_nonzero_file(data_dict_path):
                continue
            data_dict = builder.compute_targets(scene)
            dump_feature_target_to_pickle(data_dict_path, data_dict)

        self._valid_cache_paths[token] = token_path

    def _load_scene_with_token(self, token: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        token_path = self._valid_cache_paths[token]

        features: Dict[str, torch.Tensor] = {}
        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            features.update(data_dict)

        targets: Dict[str, torch.Tensor] = {}
        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            targets.update(data_dict)
        targets = transform_targets_after_load(targets, self._target_builders)

        return (features, targets)

    def cache_dataset(self) -> None:
        assert self._cache_path is not None, "Dataset did not receive a cache path!"
        os.makedirs(self._cache_path, exist_ok=True)

        if self._force_cache_computation:
            tokens_to_cache = list(self._scene_loader.tokens)
        else:
            tokens_to_cache = list(set(self._scene_loader.tokens) - set(self._valid_cache_paths.keys()))
            logger.info(
                f"""
                Starting caching of {len(tokens_to_cache)} tokens.
                Note: Caching tokens within the training loader is slow. Only use it with a small number of tokens.
                You can cache large numbers of tokens using the `run_dataset_caching.py` python script.
                """
            )

        for token in tqdm(tokens_to_cache, desc="Caching Dataset"):
            self._cache_scene_with_token(token)

    def __len__(self) -> int:
        return len(self._scene_loader)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        token = self._scene_loader.tokens[idx]
        features: Dict[str, torch.Tensor] = {}
        targets: Dict[str, torch.Tensor] = {}

        if self._cache_path is not None:
            assert (
                token in self._valid_cache_paths.keys()
            ), f"The token {token} has not been cached yet, please call cache_dataset first!"

            features, targets = self._load_scene_with_token(token)
        else:
            scene = self._scene_loader.get_scene_from_token(self._scene_loader.tokens[idx])
            agent_input = scene.get_agent_input()
            for builder in self._feature_builders:
                features.update(builder.compute_features(agent_input))
            for builder in self._target_builders:
                targets.update(builder.compute_targets(scene))
            targets = transform_targets_after_load(targets, self._target_builders)

        return (features, targets)
