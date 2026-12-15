import json

files = [
    "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json",
    "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json",
    "reports/phase3/re10k50_6v_ss_p3_5_ctrl_flat_in.json",
    "reports/phase3/official_re10k_6v_ss_p3_5_ctrl_flat_in.json",
]
for f in files:
    d = json.load(open(f))
    print(f, {k: round(v["psnr"], 2) for k, v in d["scales"].items()}, "n=", d.get("num_scenes"))
