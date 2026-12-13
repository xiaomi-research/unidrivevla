from drivevla.eval.registry import EVALUATORS, SubprocessEvaluator, build_evaluators, register

import drivevla.eval.navsim  # noqa: F401  (registers "navsim")
import drivevla.eval.openloop  # noqa: F401  (registers "nuscenes", "b2d")
import drivevla.eval.nuscenes_official  # noqa: F401  (registers "nuscenes_official", "nuscenes_official_motion", legacy aliases)
import drivevla.eval.external  # noqa: F401  (registers "physicalai", "lead")
import drivevla.eval.closedloop  # noqa: F401  (registers "neuroncap", "alpasim", "hugsim", "navsafe", "lead_closedloop", "b2d_closedloop")
import drivevla.eval.odyssey  # noqa: F401  (registers "odyssey")

__all__ = ["EVALUATORS", "SubprocessEvaluator", "build_evaluators", "register"]
