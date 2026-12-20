"""
descargar_dataset_hf.py

Descarga OysterCoreAI/SFT-General-Spanish-50K de Hugging Face y lo
convierte al formato JSONL del proyecto El Cid v3 (solo mensajes
user + assistant, sin el mensaje de sistema genérico que incluye el
dataset original, y sin bloque <thought> ya que el dataset de origen
no usa ese formato).

El dataset original tiene 50.413 conversaciones en español, licencia
CC BY 4.0, con 14 familias de tareas: explicación, comparación, plan,
reescritura, resumen, gramática, procedimiento, decisión, matemáticas,
lógica, programación, creatividad, estudio y diálogo.

IMPORTANTE sobre el tamaño: 50K ejemplos son 23 veces el dataset actual.
No importes todo a la vez -- empieza con un subconjunto razonable (el
argumento --n controla cuántos se descargan), verifica el resultado con
verificar_dataset_sft.py y podar_dataset_redundante.py antes de decidir
si importar más.

Requisito previo:
    pip install datasets

Uso:
    python3 descargar_dataset_hf.py --n 5000 --salida hf_spanish_5k.jsonl
    python3 descargar_dataset_hf.py --n 10000 --salida hf_spanish_10k.jsonl
    python3 descargar_dataset_hf.py --todos --salida hf_spanish_todo.jsonl
"""
import argparse
import json
import os
import random

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ID = "OysterCoreAI/SFT-General-Spanish-50K"
SPLIT = "train"


def extraer_user_assistant(messages):
    """Extrae solo los turnos user y assistant, descartando el sistema."""
    user_content = None
    assistant_content = None
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            user_content = content
        elif role == "assistant":
            assistant_content = content
    return user_content, assistant_content


def main():
    parser = argparse.ArgumentParser(description="Descarga y convierte el dataset de HuggingFace al formato del proyecto.")
    parser.add_argument("--n", type=int, default=5000, help="Número de ejemplos a descargar (por defecto 5000). Ignorado si --todos.")
    parser.add_argument("--todos", action="store_true", help="Descargar el split completo (~48.000 ejemplos train).")
    parser.add_argument("--salida", default="hf_spanish_5k.jsonl", help="Nombre del archivo de salida.")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla para el muestreo aleatorio.")
    args = parser.parse_args()

    ruta_salida = args.salida
    if not os.path.isabs(ruta_salida):
        ruta_salida = os.path.join(BASE_DIR, ruta_salida)

    try:
        from datasets import load_dataset
    except ImportError:
        print("❌ Falta la biblioteca 'datasets'. Instálala con:\n   pip install datasets")
        return

    print(f"⬇️  Descargando '{DATASET_ID}' (split: {SPLIT})...")
    print("   La primera vez puede tardar un par de minutos mientras se descarga el archivo.\n")

    ds = load_dataset(DATASET_ID, split=SPLIT)
    total_disponible = len(ds)
    print(f"✅ Descargado: {total_disponible:,} ejemplos disponibles en el split '{SPLIT}'.")

    if args.todos:
        indices = list(range(total_disponible))
        print(f"   Modo --todos: usando los {total_disponible:,} ejemplos completos.")
    else:
        n = min(args.n, total_disponible)
        random.seed(args.semilla)
        indices = random.sample(range(total_disponible), n)
        print(f"   Modo muestreo: seleccionados {n:,} ejemplos aleatorios (semilla={args.semilla}).")

    print(f"\n🔄 Convirtiendo al formato del proyecto (user + assistant, sin system, sin <thought>)...")

    convertidos = 0
    omitidos = 0

    with open(ruta_salida, "w", encoding="utf-8") as f_out:
        for idx in indices:
            ejemplo = ds[idx]
            messages = ejemplo.get("messages", [])
            user, assistant = extraer_user_assistant(messages)

            if not user or not assistant:
                omitidos += 1
                continue

            entrada = {
                "messages": [
                    {"role": "user", "content": user.strip()},
                    {"role": "assistant", "content": assistant.strip()},
                ]
            }
            f_out.write(json.dumps(entrada, ensure_ascii=False) + "\n")
            convertidos += 1

    print(f"\n✅ Conversión completada:")
    print(f"   Ejemplos convertidos: {convertidos:,}")
    print(f"   Ejemplos omitidos (user o assistant vacíos): {omitidos}")
    print(f"   Guardado en: {ruta_salida}")
    print(f"\n⚠️  Antes de importar al dataset principal:")
    print(f"   1. Revisa una muestra visual del archivo para comprobar la calidad")
    print(f"   2. Importa con ampliar_dataset_txt_gui.py (o directamente concatenando)")
    print(f"   3. Ejecuta verificar_dataset_sft.py para confirmar que todo sigue limpio")
    print(f"   4. Ejecuta podar_dataset_redundante.py --dry-run antes de podar,")
    print(f"      ya que este dataset tiene muchos ejemplos con estructura similar")
    print(f"      (especialmente en 'matemáticas', 'lógica' y 'programación').")


if __name__ == "__main__":
    main()
