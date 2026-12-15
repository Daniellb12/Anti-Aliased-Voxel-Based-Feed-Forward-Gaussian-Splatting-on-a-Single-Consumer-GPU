import json
from pathlib import Path

p = Path("eval/splits/re10k_per_scene_14.json")
d = json.load(open(p))
scenes = d["scenes"][:14]
d["scenes"] = scenes
d["index"] = {k: d["index"][k] for k in scenes}
d["selection"] = "every_50th_of_official_709_indices_0_to_650"
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print("n=", len(scenes))
for i, k in enumerate(scenes):
    print(f"{i:02d} {k}")
