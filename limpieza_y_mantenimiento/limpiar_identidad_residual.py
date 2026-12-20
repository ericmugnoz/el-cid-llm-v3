"""
limpiar_identidad_residual.py

El 17 de septiembre de 2026, tras separar el dataset generalista de los
datasets de LoRA (identidad/honestidad/experto_llms), la clasificación por
palabras clave dejó pasar un bloque de 10 entradas de identidad pura dentro
del dataset generalista (entradas consecutivas del tipo "Preséntate",
"¿cómo te llamas?", "¿cuántos parámetros tienes?"...) -- exactamente el
contenido que se suponía que debía vivir solo en
datasets/lora/identidad/dataset_lora_identidad.jsonl, no aquí.

Además, 3 entradas más mencionan "El Cid v3" como ejemplo ilustrativo
dentro de explicaciones técnicas sobre arquitectura de LLMs (tokenizador,
Chinchilla, decoder-only) -- esas no son identidad pura, pero tampoco son
generalistas: pertenecen mejor a datasets/lora/experto_llms/, que sí trata
conocimiento técnico de arquitectura de modelos.

Este script:
  1. Elimina del dataset generalista las entradas de identidad pura
     (detectadas por patrón: la respuesta empieza con "Me llamo El Cid v3"
     o contiene una afirmación directa de nombre/tamaño como dato central,
     no como ejemplo dentro de una explicación más larga).
  2. Mueve las entradas de arquitectura técnica (mencionan "El Cid v3" de
     pasada, dentro de una respuesta larga sobre otro tema) al dataset de
     experto en LLMs, en vez de solo borrarlas -- ese contenido es válido,
     solo estaba mal ubicado.
  3. Todo con --dry-run primero, y backup automático antes de escribir.

Uso:
    python3 limpiar_identidad_residual.py --dry-run
    python3 limpiar_identidad_residual.py
"""
import argparse
import json
import os
import shutil
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_GENERALISTA = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")
RUTA_EXPERTO_LLMS = os.path.join(BASE_DIR, "datos", "datasets", "lora", "experto_llms", "dataset_lora_experto_llms.jsonl")

# Umbral de longitud: si la respuesta menciona "El Cid" y es CORTA (menos de
# 350 caracteres), lo más probable es que la identidad SEA la respuesta
# (pura identidad). Si es LARGA y "El Cid" aparece de pasada como un
# ejemplo entre otros conceptos, se trata como conocimiento técnico mal
# ubicado, no como identidad.
UMBRAL_LONGITUD_IDENTIDAD_PURA = 350


def clasificar(entrada):
    """ Devuelve 'identidad', 'experto_llms', o None (se queda donde está). """
    texto_respuesta = entrada["messages"][1]["content"]
    menciona_cid = "El Cid" in texto_respuesta
    menciona_530 = "530 millones" in texto_respuesta and ("parámetros" in texto_respuesta or "parametros" in texto_respuesta)

    if not (menciona_cid or menciona_530):
        return None

    if len(texto_respuesta) < UMBRAL_LONGITUD_IDENTIDAD_PURA:
        return "identidad"
    else:
        return "experto_llms"


def main():
    parser = argparse.ArgumentParser(description="Limpia identidad residual del dataset generalista.")
    parser.add_argument("--dry-run", action="store_true", help="Solo muestra qué se movería/borraría, sin escribir nada.")
    args = parser.parse_args()

    with open(RUTA_GENERALISTA, encoding="utf-8") as f:
        entradas = [json.loads(l) for l in f if l.strip()]

    quedan = []
    a_identidad = []
    a_experto_llms = []

    for e in entradas:
        clasificacion = clasificar(e)
        if clasificacion == "identidad":
            a_identidad.append(e)
        elif clasificacion == "experto_llms":
            a_experto_llms.append(e)
        else:
            quedan.append(e)

    print(f"📊 Total original: {len(entradas)}")
    print(f"   Se quedan en generalista: {len(quedan)}")
    print(f"   Se eliminan (duplican identidad, ya viven en datasets/lora/identidad/): {len(a_identidad)}")
    print(f"   Se mueven a experto_llms (mencionan El Cid v3 de pasada en explicación técnica): {len(a_experto_llms)}")
    print()

    if a_identidad:
        print("🗑️  Entradas que se ELIMINAN del generalista (ya duplicadas en el dataset de identidad):")
        for e in a_identidad:
            print(f"   - {e['messages'][0]['content'][:70]}")
        print()

    if a_experto_llms:
        print("➡️  Entradas que se MUEVEN a experto_llms:")
        for e in a_experto_llms:
            print(f"   - {e['messages'][0]['content'][:70]}")
        print()

    if args.dry_run:
        print("🔎 --dry-run: no se ha escrito nada todavía.")
        return

    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(RUTA_GENERALISTA, f"{RUTA_GENERALISTA}.backup_antes_de_limpiar_identidad_{marca}")
    if os.path.exists(RUTA_EXPERTO_LLMS):
        shutil.copy2(RUTA_EXPERTO_LLMS, f"{RUTA_EXPERTO_LLMS}.backup_antes_de_limpiar_identidad_{marca}")

    with open(RUTA_GENERALISTA, "w", encoding="utf-8") as f:
        for e in quedan:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    if a_experto_llms:
        with open(RUTA_EXPERTO_LLMS, "a", encoding="utf-8") as f:
            for e in a_experto_llms:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"✅ Hecho. Backup guardado con marca {marca}.")
    print(f"   Generalista: {len(entradas)} -> {len(quedan)} entradas")
    print(f"   Experto LLMs: +{len(a_experto_llms)} entradas nuevas")


if __name__ == "__main__":
    main()
