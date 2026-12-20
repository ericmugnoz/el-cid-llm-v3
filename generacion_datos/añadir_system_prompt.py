"""
añadir_system_prompt.py

Añade un system prompt consistente al inicio de todos los datasets JSONL
del proyecto. El system prompt fija la identidad, el idioma y la política
de honestidad del modelo en cada ejemplo de entrenamiento.

Por qué es importante: sin system prompt, el modelo tiene que inferir
su comportamiento base solo de la distribución de los ejemplos. Con un
system prompt idéntico en el 100% de los ejemplos, el modelo aprende a
condicionar todo su comportamiento a ese contexto, lo que da respuestas
más consistentes y predecibles.

Uso:
    python3 añadir_system_prompt.py --dry-run
    python3 añadir_system_prompt.py
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from modelo import SYSTEM_PROMPT

DATASETS = [
    os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl"),
    os.path.join(BASE_DIR, "datos", "datasets", "lora", "identidad", "dataset_lora_identidad.jsonl"),
    os.path.join(BASE_DIR, "datos", "datasets", "lora", "honestidad", "dataset_lora_honestidad.jsonl"),
    os.path.join(BASE_DIR, "datos", "datasets", "lora", "experto_llms", "dataset_lora_experto_llms.jsonl"),
]

MENSAJE_SYSTEM = {"role": "system", "content": SYSTEM_PROMPT}


def procesar(ruta, dry_run):
    if not os.path.exists(ruta):
        print(f"  ⚠️  No encontrado: {ruta}")
        return

    with open(ruta, encoding="utf-8") as f:
        datos = [json.loads(l) for l in f if l.strip()]

    ya_tienen = sum(1 for d in datos if any(m["role"] == "system" for m in d["messages"]))
    sin_system = len(datos) - ya_tienen

    print(f"  📄 {os.path.relpath(ruta, BASE_DIR)}")
    print(f"     {len(datos)} entradas — {ya_tienen} ya tienen system, {sin_system} se añadirán")

    if sin_system == 0:
        print(f"     ✅ Ya está completo.")
        return

    if dry_run:
        print(f"     → dry-run: no se modifica nada.")
        return

    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_backup = f"{ruta}.backup_system_prompt_{marca}"
    shutil.copy2(ruta, ruta_backup)

    actualizados = []
    for d in datos:
        tiene_system = any(m["role"] == "system" for m in d["messages"])
        if not tiene_system:
            d["messages"] = [MENSAJE_SYSTEM] + d["messages"]
        actualizados.append(d)

    with open(ruta, "w", encoding="utf-8") as f:
        for d in actualizados:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"     ✅ {sin_system} entradas actualizadas.")
    print(f"     💾 Backup: {os.path.basename(ruta_backup)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"\nSystem prompt que se añadirá:\n  \"{SYSTEM_PROMPT}\"\n")

    if args.dry_run:
        print("🔍 MODO DRY-RUN\n")
    else:
        print("✏️  Añadiendo system prompt...\n")

    for ruta in DATASETS:
        procesar(ruta, args.dry_run)
        print()

    if not args.dry_run:
        print("✅ System prompt añadido a todos los datasets.")


if __name__ == "__main__":
    main()
