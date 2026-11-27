import re, glob, sys, statistics as st
from pathlib import Path

root = Path("outputs/keep")
print("cwd:", Path.cwd(), "| looking in:", root.resolve(), "| exists:", root.exists())

dirs = {"100%": root / "reproduction"}
for d in sorted((root / "sparsity").glob("p*")):
    if d.is_dir() and d.name != "p100":
        dirs[f"{int(d.name[1:])}%"] = d

split, sub = ("Test", "test_logs") if "--test" in sys.argv else ("Validation", "logs")
print("split:", split, "| folders:", {k: str(v) for k, v in dirs.items()})

def read(path):
    t = Path(path).read_text(errors="ignore")
    a = re.findall(rf"{split} AUROC:\s*([0-9.]+)", t)
    b = re.findall(rf"{split} AUPRC:\s*([0-9.]+)", t)
    return (float(a[-1]), float(b[-1])) if a and b else None

rows = 0
for name, d in dirs.items():
    for emb in ("random", "glove", "initialized_glove", "keep"):
        files = glob.glob(str(d / sub / f"{emb}_seed*.log"))
        vals = [v for v in (read(f) for f in files) if v]
        if not files:
            print(f"{name:>5} {emb:<18} no log files in {d / sub}")
            continue
        if not vals:
            print(f"{name:>5} {emb:<18} {len(files)} logs but no '{split} AUROC' line found")
            continue
        au = [v[0] for v in vals]; pr = [v[1] for v in vals]
        sd = lambda x: st.stdev(x) if len(x) > 1 else float("nan")
        print(f"{name:>5} {emb:<18} n={len(vals)} AUROC {st.mean(au):.4f}±{sd(au):.4f}  AUPRC {st.mean(pr):.4f}±{sd(pr):.4f}")
        rows += 1
print("rows printed:", rows)