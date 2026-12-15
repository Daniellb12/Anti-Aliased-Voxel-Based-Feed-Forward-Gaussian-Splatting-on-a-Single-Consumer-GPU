"""Build the 14-scene per-scene subset from the SAME 709 keys the official RE10K eval uses.

Picks every 50th key in dataloader order (0, 50, ..., 650) = 14 scenes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party" / "volsplat"))

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from src.config import load_typed_root_config
from src.dataset.data_module import DataModule
from src.global_cfg import set_cfg
from src.misc.step_tracker import StepTracker


def main() -> None:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "third_party" / "volsplat" / "config")):
        cfg_dict = compose(
            config_name="main",
            overrides=[
                "+experiment=re10k",
                'dataset.roots=["/mnt/c/Users/Daniel/740_Test_Piece/re10k"]',
                "dataset.test_chunk_interval=1",
                "dataset/view_sampler=evaluation",
                "dataset.view_sampler.num_context_views=6",
                "dataset.view_sampler.index_path=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json",
                "data_loader.test.batch_size=1",
                "data_loader.test.num_workers=0",
                "mode=test",
            ],
        )
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)
    dm = DataModule(cfg.dataset, cfg.data_loader, StepTracker())
    keys = []
    for batch in dm.test_dataloader():
        keys.append(batch["scene"][0])
    print(f"official n_scenes={len(keys)}")
    picked = [keys[i] for i in range(0, len(keys), 50)][:14]
    print(f"picked n={len(picked)} (every 50th of official {len(keys)}, capped at 14)")
    for i, k in enumerate(picked):
        print(f"{i:02d} {k}")

    full_idx = json.load(open(REPO / "third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json"))
    subset = {k: full_idx[k] for k in picked}
    out = REPO / "eval/splits/re10k_per_scene_14.json"
    out.write_text(json.dumps({"scenes": picked, "index": subset, "selection": "every_50th_of_official_709"}, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
