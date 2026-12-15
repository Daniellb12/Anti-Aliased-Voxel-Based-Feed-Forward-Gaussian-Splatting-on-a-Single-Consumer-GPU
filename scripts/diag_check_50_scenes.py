import json
import sys

sys.path.insert(0, "third_party/volsplat")
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from src.config import load_typed_root_config
from src.dataset.data_module import DataModule
from src.global_cfg import set_cfg
from src.misc.step_tracker import StepTracker


def get_first_50(idx_path: str):
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(
        version_base=None,
        config_dir="/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/third_party/volsplat/config",
    ):
        cfg_dict = compose(
            config_name="main",
            overrides=[
                "+experiment=re10k",
                'dataset.roots=["/mnt/c/Users/Daniel/740_Test_Piece/re10k"]',
                "dataset.test_chunk_interval=1",
                "dataset/view_sampler=evaluation",
                "dataset.view_sampler.num_context_views=6",
                f"dataset.view_sampler.index_path={idx_path}",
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
        if len(keys) >= 50:
            break
    return keys


p2_json = json.load(open("reports/phase2/p2_3a_both_no_obal_bn6v_re10k_6v.json"))
p2_keys = p2_json["scenes"]
print(f"Phase 2 JSON scenes (n={len(p2_keys)}):")
print("  first 10:", p2_keys[:10])
print("  last   5:", p2_keys[-5:])

k_p2 = get_first_50("eval/splits/re10k_eval_6v.json")
k_p3 = get_first_50("third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json")

print(f"\nLoader w/ eval/splits/re10k_eval_6v.json (n={len(k_p2)}):")
print("  first 10:", k_p2[:10])
print("  last   5:", k_p2[-5:])
print("  exact match P2 JSON:", k_p2 == p2_keys)

print(f"\nLoader w/ official evaluation_index_re10k.json (Phase 3 default, n={len(k_p3)}):")
print("  first 10:", k_p3[:10])
print("  last   5:", k_p3[-5:])
print("  exact match P2 JSON:", k_p3 == p2_keys)
print("  set match P2 JSON:  ", set(k_p3) == set(p2_keys))
print("  overlap w/ P2 JSON: ", len(set(k_p3) & set(p2_keys)))

# Also check if views (context/target indices) match for overlapping scenes
idx_p2 = json.load(open("eval/splits/re10k_eval_6v.json"))
idx_p3 = json.load(open("third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json"))
same_views = 0
for s in set(k_p3) & set(p2_keys):
    if idx_p2.get(s) == idx_p3.get(s):
        same_views += 1
print(f"  overlapping scenes with identical context/target view indices: {same_views}/{len(set(k_p3) & set(p2_keys))}")
