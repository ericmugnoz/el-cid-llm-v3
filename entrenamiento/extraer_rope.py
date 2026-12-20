import json
import os
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATASET = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_500M.jsonl")

with open(RUTA_DATASET, encoding="utf-8") as f:
    entradas = [json.loads(l) for l in f if l.strip()]

# CORREGIDO: la búsqueda anterior por subcadena contaba "Europa"/"europeo"
# como falso positivo de "RoPE". Límite de palabra (\b) para que solo
# coincida "RoPE" como palabra completa, no como parte de otra.
patron_rope = re.compile(r'\bRoPE\b', re.IGNORECASE)

rope_entradas = []
for i, d in enumerate(entradas):
    p = d["messages"][0]["content"]
    r = d["messages"][1]["content"]
    if patron_rope.search(p) or patron_rope.search(r):
        rope_entradas.append((i, p, r))

print(f"Total de entradas que mencionan RoPE de verdad (límite de palabra): {len(rope_entradas)}")
print("=" * 70)
for i, (idx, p, r) in enumerate(rope_entradas, 1):
    print(f"\n--- Entrada {i} (línea {idx+1}) ---")
    print(f"P: {p}")
    print(f"R: {r[:400]}{'...' if len(r) > 400 else ''}")
