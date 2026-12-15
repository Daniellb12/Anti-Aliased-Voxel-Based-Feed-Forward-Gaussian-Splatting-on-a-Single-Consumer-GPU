import json

files = [
    "reports/phase2/p2_3a_both_no_obal_bn6v_re10k_6v.json",
    "reports/phase2/p2_5_strong_baseline_ms_bn6v_re10k_6v.json",
    "reports/phase2/official_re10k_6v_p2_3a_bn6v.json",
    "reports/phase2/official_re10k_6v_p2_5_bn6v.json",
    "reports/phase3/re10k50_6v_soft_p3_30k.json",
    "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json",
    "reports/phase3/re10k50_6v_p3_5_ctrl_flat_in.json",
]
for f in files:
    try:
        d = json.load(open(f))
    except Exception as e:
        print(f, "ERR", e)
        continue
    s = d.get("scales", {})
    print(f, {k: round(v["psnr"], 2) for k, v in s.items()} if s else list(d.keys())[:12])
