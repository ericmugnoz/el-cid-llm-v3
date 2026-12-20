"""
incorporar_conversaciones_largas.py

ampliar_dataset_txt_gui.py y su parser P:/R:/--- solo entienden UN par
usuario+asistente por bloque -- no hay forma de expresar una conversación
de varios turnos en ese formato sin extenderlo. Como esto es contenido
nuevo y puntual (no una fuente continua como los lotes de Ollama), este
script incorpora directamente archivos .jsonl con conversaciones ya en
formato "messages" (varios turnos por entrada) al dataset generalista,
con la misma deduplicación exacta que usa el resto del proyecto.

Por qué esto importa (17 de septiembre de 2026): el dataset generalista
era, hasta ahora, 100% de un solo turno -- cada entrada, una pregunta y
una respuesta, nunca una respuesta ya existente en el historial antes de
generar la siguiente. Confirmado con evidencia real en chat_cli.py: el
modelo, al recibir un historial con una respuesta previa, la repetía sin
importar la pregunta nueva -- nunca vio, ni una sola vez en su
entrenamiento, ese patrón de contexto. Estas conversaciones lo corrigen.

Uso:
    python3 incorporar_conversaciones_largas.py dataset_conversaciones_largas_lote1.jsonl
    python3 incorporar_conversaciones_largas.py --dry-run archivo.jsonl
"""
import argparse
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_GENERALISTA = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")


def cargar_conversaciones_existentes():
    """ Igual que cargar_pares_existentes() de ampliar_dataset_txt_gui.py, pero
    comparando la conversación COMPLETA (todos los turnos), no solo un par --
    dos entradas con el mismo primer turno pero distinto seguimiento no son
    duplicadas entre sí. """
    existentes = set()
    if os.path.exists(RUTA_GENERALISTA):
        with open(RUTA_GENERALISTA, encoding="utf-8") as f:
            for linea in f:
                if linea.strip():
                    try:
                        data = json.loads(linea)
                        clave = tuple((m["role"], m["content"].strip()) for m in data.get("messages", []))
                        existentes.add(clave)
                    except Exception:
                        continue
    return existentes


def main():
    parser = argparse.ArgumentParser(description="Incorpora conversaciones multi-turno (.jsonl) al dataset generalista.")
    parser.add_argument("archivo", help="Ruta al archivo .jsonl con las conversaciones nuevas.")
    parser.add_argument("--dry-run", action="store_true", help="Solo cuenta y valida, sin escribir nada.")
    args = parser.parse_args()

    if not os.path.exists(args.archivo):
        print(f"❌ No se encontró el archivo: {args.archivo}")
        return

    with open(args.archivo, encoding="utf-8") as f:
        nuevas = []
        for n_linea, linea in enumerate(f, 1):
            if not linea.strip():
                continue
            try:
                d = json.loads(linea)
            except json.JSONDecodeError as e:
                print(f"⚠️  Línea {n_linea}: JSON inválido, se omite ({e})")
                continue

            msgs = d.get("messages", [])
            if len(msgs) < 4 or len(msgs) % 2 != 0:
                print(f"⚠️  Línea {n_linea}: se esperaban al menos 2 turnos completos (4+ mensajes, pares), tiene {len(msgs)} -- se omite.")
                continue
            roles = [m.get("role") for m in msgs]
            esperado = ["user", "assistant"] * (len(roles) // 2)
            if roles != esperado:
                print(f"⚠️  Línea {n_linea}: los roles no alternan user/assistant correctamente ({roles}) -- se omite.")
                continue

            nuevas.append(d)

    existentes = cargar_conversaciones_existentes()

    a_escribir = []
    omitidas_exactas = 0
    for d in nuevas:
        clave = tuple((m["role"], m["content"].strip()) for m in d["messages"])
        if clave in existentes:
            omitidas_exactas += 1
            continue
        existentes.add(clave)
        a_escribir.append(d)

    n_turnos_totales = sum(len(d["messages"]) // 2 for d in nuevas)
    print(f"📊 {len(nuevas)} conversaciones válidas en el archivo ({n_turnos_totales} turnos de usuario en total)")
    print(f"   Nuevas a añadir: {len(a_escribir)}")
    print(f"   Duplicados exactos omitidos: {omitidas_exactas}")

    if args.dry_run:
        print("\n🔎 --dry-run: no se ha escrito nada.")
        return

    with open(RUTA_GENERALISTA, "a", encoding="utf-8") as f_out:
        for d in a_escribir:
            f_out.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"\n✅ {len(a_escribir)} conversaciones multi-turno añadidas a {os.path.basename(RUTA_GENERALISTA)}.")


if __name__ == "__main__":
    main()
