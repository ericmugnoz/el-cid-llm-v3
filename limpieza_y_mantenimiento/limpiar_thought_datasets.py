"""
limpiar_thought_datasets.py

Elimina los bloques <thought>...</thought> de todos los datasets JSONL
del proyecto, dejando solo la respuesta final limpia en el campo assistant.

Por qué: un modelo de 530M no tiene capacidad real para chain-of-thought
genuino. El THOUGHT no estaba razonando, estaba memorizando patrones de
la forma del razonamiento sin el contenido, y además causaba "contagio
de estilo" entre categorías distintas del dataset.

Uso:
    python3 limpiar_thought_datasets.py --dry-run   # solo muestra stats
    python3 limpiar_thought_datasets.py             # limpia de verdad
"""
import argparse
import json
import os
import re
import shutil
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Todos los datasets que hay que limpiar
DATASETS = [
    os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl"),
    os.path.join(BASE_DIR, "datos", "datasets", "lora", "identidad", "dataset_lora_identidad.jsonl"),
    os.path.join(BASE_DIR, "datos", "datasets", "lora", "honestidad", "dataset_lora_honestidad.jsonl"),
    os.path.join(BASE_DIR, "datos", "datasets", "lora", "experto_llms", "dataset_lora_experto_llms.jsonl"),
]


def strip_thought(texto):
    """Elimina <thought>...</thought> y los saltos de línea que siguen."""
    limpio = re.sub(r'<thought>.*?</thought>\s*\n*', '', texto, flags=re.DOTALL)
    return limpio.strip()


def limpiar_dataset(ruta, dry_run):
    if not os.path.exists(ruta):
        print(f"  ⚠️  No encontrado: {ruta}")
        return

    with open(ruta, encoding="utf-8") as f:
        datos = [json.loads(l) for l in f if l.strip()]

    total = len(datos)
    con_thought = sum(1 for d in datos if "<thought>" in d["messages"][1]["content"])

    print(f"  📄 {os.path.relpath(ruta, BASE_DIR)}")
    print(f"     {total} entradas, {con_thought} con <thought> ({con_thought/total*100:.1f}%)")

    if con_thought == 0:
        print(f"     ✅ Ya está limpio, nada que hacer.")
        return

    if dry_run:
        print(f"     → dry-run: no se modifica nada.")
        return

    # Backup antes de modificar
    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_backup = f"{ruta}.backup_sin_thought_{marca}"
    shutil.copy2(ruta, ruta_backup)

    # Limpiar
    limpios = []
    vacios_tras_limpiar = 0
    for d in datos:
        respuesta_original = d["messages"][1]["content"]
        respuesta_limpia = strip_thought(respuesta_original)
        if not respuesta_limpia:
            vacios_tras_limpiar += 1
            continue  # descarta entradas que quedaran vacías sin el thought
        d["messages"][1]["content"] = respuesta_limpia
        limpios.append(d)

    with open(ruta, "w", encoding="utf-8") as f:
        for d in limpios:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"     ✅ Limpiado: {len(limpios)} entradas guardadas "
          f"({'−'+str(vacios_tras_limpiar) if vacios_tras_limpiar else 'todas conservadas'})")
    print(f"     💾 Backup: {os.path.basename(ruta_backup)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra estadísticas, no modifica nada.")
    args = parser.parse_args()

    if args.dry_run:
        print("🔍 MODO DRY-RUN — solo estadísticas, nada se modifica.\n")
    else:
        print("🧹 Limpiando bloques <thought> de todos los datasets...\n")

    for ruta in DATASETS:
        limpiar_dataset(ruta, args.dry_run)
        print()

    if args.dry_run:
        print("Ejecuta sin --dry-run para limpiar de verdad.")
    else:
        print("✅ Todos los datasets limpiados.")
        print("\nSiguiente paso: actualizar ampliar_dataset_txt_gui.py para que")
        print("tampoco incluya THOUGHT al importar nuevos archivos .txt.")


if __name__ == "__main__":
    main()
