import json
from pathlib import Path

root = Path("/mnt/c/Users/Daniel/740_Test_Piece/scale-splat")
files = [
    "reports/phase3/re10k50_6v_p3_5_ctrl_flat_in.json",
    "reports/phase3/re10k50_6v_p3_5_ctrl_flat_in_1xonly.json",
    "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in_1xonly.json",
    "reports/phase3/re10k50_6v_soft_p3_pilot_native_032.json",
    "reports/phase3/re10k50_6v_hard_p3_pilot_native_032.json",
]
for f in files:
    p = root / f
    if not p.exists():
        print(f, "MISSING")
        continue
    d = json.load(open(p))
    print(f, {k: round(v["psnr"], 2) for k, v in d["scales"].items()})
print("2c ckpts:", sorted(x.name for x in (root / "outputs/p3_pilot_native_032").glob("ckpt_step_*.pt")))
print("1xonly ckpts:", sorted(x.name for x in (root / "outputs/p3_5_ctrl_flat_in_1xonly").glob("ckpt_step_*.pt")))
