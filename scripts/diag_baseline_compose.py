#!/usr/bin/env python3
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.multiscale import _clear_src_modules

ROOT = Path("/mnt/c/Users/Daniel/740_Test_Piece/re10k")


def try_compose(name: str, repo: str) -> None:
    _clear_src_modules()
    repo_p = Path(repo).resolve()
    sys.path = [p for p in sys.path if "third_party" not in p]
    sys.path.insert(0, str(repo_p))
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(repo_p / "config")):
        compose(
            config_name="main",
            overrides=[
                "+experiment=re10k",
                "data_loader.train.batch_size=1",
                "mode=test",
                f"dataset.roots=[{ROOT.as_posix()}]",
            ],
        )
    print(name, "compose OK")


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "third_party"
    try_compose("pixelsplat", base / "pixelsplat")
    try_compose("hisplat", base / "hisplat")
    try_compose("mvsplat", base / "mvsplat")
    print("all ok")
