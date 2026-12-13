from drivevla.train.trainer import Trainer


def main():
    import hydra
    from omegaconf import DictConfig

    from drivevla.contract import validate_runtime_contract

    @hydra.main(config_path="config", config_name="train", version_base=None)
    def _entry(cfg: DictConfig) -> None:
        validate_runtime_contract(cfg, mode="train")
        Trainer(cfg).fit()

    return _entry()


__all__ = ["Trainer", "main"]
