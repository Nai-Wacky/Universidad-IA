import json
from pathlib import Path

ds = Path("dataset")
meta = ds / "metadata.jsonl"
assert meta.exists(), "Falta metadata.jsonl"

n_ok = 0
with meta.open(encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        img = ds / row["file_name"]
        assert img.exists(), f"Línea {i}: no existe {img}"
        assert "text" in row and row["text"].strip(), f"Línea {i}: caption vacío"
        n_ok += 1
print(f"OK: {n_ok} pares imagen+caption")
