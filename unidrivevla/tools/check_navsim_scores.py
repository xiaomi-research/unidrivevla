"""CSV fixtures for version- and entry-specific NAVSIM aggregate row selection."""

import csv
import json
import pickle
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unidrivevla.eval.navsim import NavsimEvaluator, scoring_entry
from unidrivevla.tools.convert import navsim2_metadata


def evaluator(root, split):
    section = OmegaConf.create({"every_n_epochs": 0, "on_end": True, "split": split})
    return NavsimEvaluator(OmegaConf.create({"experiment_name": "fixture"}), section, root)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("token", "valid", "score", "pdm_score", "comfort"))
        writer.writeheader()
        writer.writerows(rows)
    return path.parent


SCENES = [{"token": "frame-a", "valid": "True", "score": "0.6"},
          {"token": "frame-b", "valid": "True", "score": "0.8"}]


def read(root, split, rows, scenes=SCENES, *, scored_split=None, two_stage=None):
    output = root / "scores"
    write_csv(output / "scores.csv", scenes + rows)
    two_stage = split.endswith("two_stage") if two_stage is None else two_stage
    (output / "navsim_coverage.json").write_text(
        json.dumps({"split": scored_split or split, "two_stage": two_stage,
                    "entry": scoring_entry(root, two_stage), "tokens": [row["token"] for row in SCENES]}), encoding="utf-8")
    with patch("unidrivevla.eval.navsim.devkit_root", return_value=root):
        return evaluator(root.parent, split).read_result(output)


def must_fail(root, split, rows, **kwargs):
    try:
        read(root, split, rows, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"invalid/ambiguous aggregate rows accepted: {rows}")


def check_legacy_synthetic_metadata(root):
    source, output = root / "synthetic", root / "synthetic-v2"
    source.mkdir()
    meta = {"initial_token": "synthetic-a", "corresponding_original_scene": "original-b"}
    scene = {"scene_metadata": meta, "frames": [1, 2, 3]}
    original = pickle.dumps(scene)
    (source / "scene.pkl").write_bytes(original)
    navsim2_metadata(source, output)
    assert (source / "scene.pkl").read_bytes() == original
    assert pickle.loads((output / "scene.pkl").read_bytes()) == {
        "scene_metadata": {"initial_token": "synthetic-a", "corresponding_orignal_scene": "original-b"},
        "frames": [1, 2, 3],
    }


def main():
    with tempfile.TemporaryDirectory(prefix="unidrivevla-navsim-score-") as temp:
        base = Path(temp)
        with patch("unidrivevla.eval.navsim.devkit_root", return_value=base / "navsim2.0"):
            seeded = NavsimEvaluator(OmegaConf.create({"seed": 37}), OmegaConf.create({}), base)
            assert seeded.child_env()["PYTHONHASHSEED"] == "37"
        from unidrivevla.tools.score_navsim import prepare_coverage

        scene_filter = SimpleNamespace(tokens=["first", "missing"], max_scenes=None, log_names=None,
                                       include_synthetic_scenes=False)
        loader = SimpleNamespace(tokens=["first"])
        setup = SimpleNamespace(train_test_split=SimpleNamespace(scene_filter=scene_filter),
                                navsim_log_path=base, output_dir=base, metric_cache_path=base)
        stub = SimpleNamespace(MetricCacheLoader=lambda _: loader)
        with patch.dict(sys.modules, {"navsim.common.dataloader": stub}), \
                patch("unidrivevla.tools.score_navsim.instantiate", side_effect=lambda x: x), \
                patch("unidrivevla.data.navsim.scene_loader", return_value=loader):
            try:
                prepare_coverage(setup, "navtest", "run_pdm_score.py")
            except ValueError as exc:
                assert "requested original" in str(exc)
            else:
                raise AssertionError("a partial original split passed scoring preflight")
            scene_filter.max_scenes = 1
            prepare_coverage(setup, "navtest", "run_pdm_score.py")
        check_legacy_synthetic_metadata(base)
        v11 = base / "navsim1.1"
        result = read(v11, "navtest", [
            {"token": "average", "score": "0.61", "pdm_score": "", "comfort": "0.8"},
            {"token": "average_expert_frames", "score": "0.99", "pdm_score": "", "comfort": "1.0"},
        ])
        assert result["score"] == 0.61 and result["comfort"] == 0.8 and result["scored_scenes"] == 2

        v20 = base / "navsim2.0"
        rows = [
            {"token": "average_all_frames", "valid": "True", "score": "0.8", "pdm_score": "", "comfort": "0.7"},
            {"token": "pseudo_closed_loop", "valid": "True", "score": "0.4", "pdm_score": "", "comfort": "0.5"},
            {"token": "average_expert_frames", "score": "0.96", "pdm_score": "", "comfort": "1.0"},
        ]
        assert read(v20, "navtest", rows)["score"] == 0.8  # pinned v2.0 outputs both rows for this split
        assert read(v20, "navtest_two_stage", rows)["score"] == 0.4
        must_fail(v20, "navtest_two_stage", rows, two_stage=False)
        assert read(v20, "warmup_navsafe_two_stage_extended", rows, two_stage=True)["score"] == 0.4
        assert evaluator(base, "warmup_navsafe_two_stage_extended").two_stage(v20)
        must_fail(v20, "navtest", rows, scenes=SCENES[:1])
        must_fail(v20, "navtest", rows, scenes=SCENES + [SCENES[0]])
        must_fail(v20, "navtest_two_stage", rows, scenes=[SCENES[0], {**SCENES[1], "valid": "False"}])
        must_fail(v20, "navtest", rows, scenes=SCENES + [{**SCENES[1], "token": "unexpected"}])
        must_fail(v20, "navtest", rows, scored_split="navtrain")
        assert read(v20, "navtest", rows + [rows[1]])["score"] == 0.8  # unselected pseudo row is ignored
        assert read(v20, "navtest", [rows[0], {**rows[1], "valid": "False"}])["score"] == 0.8
        must_fail(v20, "navtest_two_stage", [rows[0], {**rows[1], "valid": "False"}])
        must_fail(v20, "navtest", [{**rows[0], "valid": "False"}, rows[1]])

        one_stage = base / "dedicated-one-stage" / "navsim2.0"
        one_stage.mkdir(parents=True)
        (one_stage / "navsim" / "planning" / "script").mkdir(parents=True)
        (one_stage / "navsim" / "planning" / "script" / "run_pdm_score_one_stage.py").write_text("", encoding="utf-8")
        assert read(one_stage, "navtest", rows)["score"] == 0.8

        extended = [{"token": "extended_pdm_score_combined", "score": "0.53", "pdm_score": "", "comfort": "0.6"}]
        assert read(v20, "navsafe_two_stage", extended)["score"] == 0.53
        must_fail(v20, "navsafe_two_stage", rows[:1] + rows[2:])  # do not fall back to averages
        must_fail(v20, "navtest", rows + [rows[0]])  # duplicate selected overall row
        must_fail(v20, "navsafe_two_stage", rows + extended)  # two overall aliases are ambiguous
        must_fail(v20, "navtest", [
            {"token": "average_all_frames", "score": "nan", "pdm_score": "", "comfort": "0.6"}
        ])
        must_fail(v20, "navtest", [
            {"token": "average_all_frames", "score": "", "pdm_score": "", "comfort": "0.6"}
        ])
        must_fail(one_stage, "navtest", rows + [
            {"token": "average", "score": "0.88", "pdm_score": "", "comfort": "0.9"}
        ])
    print("OK: NAVSIM 1.1 and 2.0 aggregates, exact split and complete valid scene coverage")


if __name__ == "__main__":
    main()
