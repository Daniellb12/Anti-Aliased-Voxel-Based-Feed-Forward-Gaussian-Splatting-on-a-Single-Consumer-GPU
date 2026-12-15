from pathlib import Path
p = Path("/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/scripts/run_resume_1xonly_then_2c.sh")
data = p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
p.write_bytes(data)
print("fixed", p, "shebang", data.splitlines()[0])
