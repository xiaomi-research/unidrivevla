"""CPU check of FSDP evaluation schedule signatures; this does not run FSDP forwards."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FSDPModule

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unidrivevla.distributed.parallelize import (_eval_forward_signature, _require_matching_eval_schedules,
                                               check_eval_loader)


class Loader:
    def __init__(self, batch_count, schedule=None):
        self.batch_count = batch_count
        self.batch_sampler = type("Sampler", (), {"fsdp_eval_schedule": schedule})()

    def __len__(self):
        return self.batch_count


class GuardOnlyFSDP(FSDPModule, torch.nn.Module):
    """Exercise only the collective guard; no parameters are sharded and no forward is run."""


class Frames(torch.utils.data.Dataset):
    def __init__(self, duplicate=False):
        self.duplicate = duplicate

    def __len__(self):
        return 5

    def __getitem__(self, i):
        token = "same" if self.duplicate else str(i)
        return {"value": torch.tensor(i)}, {}, token


class Trajectories(torch.nn.Module):
    def __init__(self, broken=None):
        super().__init__()
        self.broken = broken

    def forward(self, features):
        values = features["value"].float().reshape(-1, 1, 1).expand(-1, 2, 3).clone()
        if self.broken == "short":
            values = values[:0]
        if self.broken == "nan":
            values[0, 0, 1] = float("nan")
        return {"pred_traj": values}


def rank_check(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        ctx = SimpleNamespace(world_size=2, rank=rank, is_main=rank == 0, device=torch.device("cpu"),
                              gloo_group=lambda: dist.group.WORLD)
        from unidrivevla.adapters import predict
        from unidrivevla.data.registry import make_loader
        for pad in (False, True):
            loader = make_loader(Frames(), {"batch_size": 2}, False, rank, 2, pad_eval=pad)
            if pad:
                assert len(loader) == 2
            rows = predict(Trajectories(), loader, ctx, steps=2)
            if rank == 0:
                assert set(rows) == {str(i) for i in range(5)}
        for case in ("short", "nan", "duplicate"):
            data = Frames(duplicate=case == "duplicate")
            loader = make_loader(data, {"batch_size": 2}, False, rank, 2, pad_eval=True)
            try:
                predict(Trajectories(case if rank == 1 else None), loader, ctx, steps=2)
            except ValueError as exc:
                assert any(s in str(exc) for s in ("shape", "finite", "repeated")), exc
            else:
                raise AssertionError(f"rank {rank} accepted {case} predictions")
        # FSDPModule.__new__ deliberately constructs the original class; fully_shard assigns the mixed class.
        model = torch.nn.Module()
        model.__class__ = GuardOnlyFSDP
        assert isinstance(model, FSDPModule)
        check_eval_loader(model, Loader(2), ctx)
        for loader in (Loader(2 + rank), Loader(5, ((0, "a", 2 + rank), (1, "b", 3 - rank)))):
            try:
                check_eval_loader(model, loader, ctx)
            except RuntimeError:
                pass
            else:
                raise AssertionError("all ranks must reject unequal schedules before forward")
    finally:
        dist.destroy_process_group()


def main():
    assert _eval_forward_signature(Loader(4)) == ("batch_count", 4)
    domain_order = ((0, "nuscenes", 2), (1, "b2d", 3))
    same_order = ((0, "nuscenes", 2), (1, "b2d", 3))
    _require_matching_eval_schedules([_eval_forward_signature(Loader(5, domain_order)),
                                      _eval_forward_signature(Loader(5, same_order))])
    for schedule in (
        ((0, "nuscenes", 3), (1, "b2d", 2)),  # same total, different per-source counts
        ((0, "b2d", 2), (1, "nuscenes", 3)),  # same counts, different domain order
    ):
        try:
            _require_matching_eval_schedules([_eval_forward_signature(Loader(5, domain_order)),
                                              _eval_forward_signature(Loader(5, schedule))])
        except RuntimeError as exc:
            assert "Use train.strategy=ddp" in str(exc)
        else:
            raise AssertionError("unequal FSDP evaluation schedules must be rejected")
    try:
        _require_matching_eval_schedules([("batch_count", 4), ("batch_count", 5)])
    except RuntimeError:
        pass
    else:
        raise AssertionError("unequal single-source forward counts must be rejected")
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(rank_check, args=(str(Path(directory) / "rendezvous"),), nprocs=2, join=True)
    print("OK: equal FSDP eval signatures pass; unequal counts/order reject before forward")


if __name__ == "__main__":
    main()
