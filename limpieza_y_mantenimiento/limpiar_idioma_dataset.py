"""
limpiar_idioma_dataset.py

Elimina del dataset SFT las entradas con inglés mezclado (incluyendo el
<thought>, no solo la respuesta final) o con caracteres chinos/japoneses/
coreanos mezclados -- el mismo par de problemas que ahora detecta la
sección 7 de verificar_dataset_sft.py, pero aquí con acción real, no solo
diagnóstico.

Mismo patrón de seguridad que podar_dataset_redundante.py: copia de
seguridad automática antes de tocar nada, y modo --dry-run para ver qué
se eliminaría sin escribir el archivo todavía.

Uso:
    python3 limpiar_idioma_dataset.py --dry-run
    python3 limpiar_idioma_dataset.py
"""
import argparse
import json
import os
import shutil
from datetime import datetime

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))), "generacion_datos"))
from generar_dataset_ollama_gui import _parece_ingles, _contiene_caracteres_cjk

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_500M.jsonl")


def cargar_lineas():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return [l for l in f if l.strip()]


def clasificar(lineas):
    """ Devuelve (buenas, motivos) -- motivos es una lista paralela a las líneas descartadas, con el motivo de cada una. """
    buenas = []
    descartadas = []
    for i, linea in enumerate(lineas, 1):
        try:
            d = json.loads(linea)
            pregunta = d["messages"][0]["content"]
            respuesta = d["messages"][1]["content"]
        except (json.JSONDecodeError, KeyError, IndexError):
            # Una línea que ni siquiera parsea como JSON válido no es
            # responsabilidad de esta herramienta -- verificar_dataset_sft.py
            # ya la habría marcado en su sección 1. Se conserva tal cual
            # para no interferir con ese diagnóstico.
            buenas.append(linea)
            continue

        texto_completo = f"{pregunta} {respuesta}"
        if _contiene_caracteres_cjk(texto_completo):
            descartadas.append((i, linea, "chino/japonés/coreano mezclado"))
        elif _parece_ingles(texto_completo):
            descartadas.append((i, linea, "inglés mezclado (incluye el <thought>)"))
        else:
            buenas.append(linea)

    return buenas, descartadas


def main():
    parser = argparse.ArgumentParser(description="Elimina entradas con idioma mezclado (inglés/CJK) del dataset SFT.")
    parser.add_argument("--dry-run", action="store_true", help="Solo muestra qué se eliminaría, sin tocar el archivo.")
    args = parser.parse_args()

    if not os.path.exists(DATASET_PATH):
        print(f"❌ No se encontró {DATASET_PATH}")
        return

    lineas = cargar_lineas()
    print(f"📄 Archivo: {DATASET_PATH}")
    print(f"📊 Líneas totales: {len(lineas):,}\n")

    buenas, descartadas = clasificar(lineas)

    if not descartadas:
        print("✅ Ninguna entrada con idioma mezclado -- nada que limpiar.")
        return

    n_cjk = sum(1 for _, _, motivo in descartadas if "chino" in motivo)
    n_ingles = len(descartadas) - n_cjk

    print(f"📋 {len(descartadas)} entradas a eliminar ({n_cjk} con CJK, {n_ingles} con inglés):")
    for i, linea, motivo in descartadas[:15]:
        try:
            pregunta = json.loads(linea)["messages"][0]["content"]
        except Exception:
            pregunta = "(no se pudo leer la pregunta)"
        print(f"   Línea {i} [{motivo}]: {pregunta[:70]}")
    if len(descartadas) > 15:
        print(f"   ... y {len(descartadas) - 15} más")

    print(f"\n📊 Resultado: {len(lineas)} líneas actuales → {len(buenas)} tras limpiar")

    if args.dry_run:
        print("\n(--dry-run: no se ha tocado el archivo.)")
        return

    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_backup = f"{DATASET_PATH}.backup_antes_de_limpiar_idioma_{marca_tiempo}"
    shutil.copy2(DATASET_PATH, ruta_backup)
    print(f"\n✅ Copia de seguridad creada: {os.path.basename(ruta_backup)}")

    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        f.writelines(buenas)

    print(f"✅ Eliminadas {len(descartadas)} entradas con idioma mezclado. {len(buenas)} líneas restantes.")
    print("\nVuelve a ejecutar verificar_dataset_sft.py para confirmar que el dataset sigue siendo válido.")


if __name__ == "__main__":
    main()
