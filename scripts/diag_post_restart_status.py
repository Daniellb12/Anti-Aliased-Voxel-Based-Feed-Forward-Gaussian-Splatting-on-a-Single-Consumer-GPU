from pathlib import Path
import json

p = Path("/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs")
print("2c files:", [x.name for x in (p / "p3_pilot_native_032").iterdir()])
print("1x files:", [x.name for x in (p / "p3_5_ctrl_flat_in_1xonly").iterdir()])
lines = list(open(p / "p3_pilot_native_032/train_log.jsonl"))
print("2c steps logged:", len(lines), "last", json.loads(lines[-1])["step"], "keys", list(json.loads(lines[-1]).keys()))
# check if any save steps in log
for step in (2500, 5000, 7500, 10000):
    hits = [json.loads(l) for l in lines if json.loads(l)["step"] == step]
    print(f"  step {step} in train_log:", bool(hits))
lines2 = list(open(p / "p3_5_ctrl_flat_in_1xonly/train_log.jsonl"))
print("1x steps logged:", len(lines2), "last", json.loads(lines2[-1])["step"])
ckpt = Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints")
print("ckpts:", sorted(f"{x.name} {round(x.stat().st_size/1e6,1)}MB" for x in ckpt.iterdir() if x.is_file()))
log = Path("/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/run_2c_and_1xonly_overnight.log").read_text(errors="ignore").splitlines()
print("--- overnight log markers ---")
for i, l in enumerate(log):
    if any(k in l for k in ["=== [", "Wrote", "Traceback", "Error", "COMPLETE", "Starting p3", "Evaluating", "[Save]"]):
        print(f"{i+1}:{l[:180]}")
# reports
r = Path("/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/reports/phase3")
print("--- native_032 reports ---")
print([x.name for x in r.glob("*native_032*")])
print("--- 1xonly reports ---")
print([x.name for x in r.glob("*1xonly*")])
