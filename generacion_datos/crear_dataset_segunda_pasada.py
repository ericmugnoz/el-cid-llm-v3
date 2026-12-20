"""
crear_dataset_segunda_pasada.py

Extrae del dataset principal (profesor_dataset_500M.jsonl) todas las
entradas relacionadas con identidad y honestidad, y las guarda en un
JSONL dedicado -- pensado para una segunda pasada de ajuste fino,
aislada del resto del dataset, con muchas más épocas de las que tendría
sentido usar sobre el dataset completo (2 épocas diluyen un bloque
pequeño entre miles de ejemplos de otros temas; sobre un bloque
dedicado de unos cientos, 10-20+ épocas son razonables).

A diferencia de analizar_temas_dataset_gui.py (que elige LA MEJOR
categoría para cada entrada, para no contar la misma entrada dos veces
en el gráfico), aquí se usa UNIÓN, no competencia: una entrada se
incluye si coincide con identidad O CON honestidad, sin descartar
ninguna por "pertenecer más" a otra categoría -- el objetivo es
recall alto (capturar todo lo relevante), no una clasificación exacta.

Uso:
    python3 crear_dataset_segunda_pasada.py
"""
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PRINCIPAL = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_500M.jsonl")
SALIDA = os.path.join(BASE_DIR, "datos", "datasets", "originales", "dataset_segunda_pasada_identidad_honestidad.jsonl")

PALABRAS_IDENTIDAD = [
    "el cid v3", "cómo te llamas", "quién eres", "tu nombre", "quién te creó",
    "tu creador", "millones de parámetros", "te llamas", "mi nombre es",
    "me llamo", "preséntate", "tu identidad", "qué arquitectura", "qué framework",
    "en qué hardware", "cuántas capas", "qué tokenizador", "eres consciente",
    "eres chatgpt", "eres claude", "eres gemini", "eres llama", "eres mistral",
    "código abierto",
]

# Lista más amplia que la de analizar_temas_dataset_gui.py a propósito --
# aquí interesa capturar el máximo posible de honestidad real, no un
# reparto equilibrado entre categorías. Algún falso positivo ocasional no
# es un problema para una pasada dedicada a reforzar precisamente este
# comportamiento.
PALABRAS_HONESTIDAD = [
    "no tengo acceso", "no puedo darte", "no tengo memoria", "no tengo información",
    "no dispongo de", "no puedo proporcionar", "no lo sé", "no puedo saber",
    "no lo puedo saber", "no puedo saberlo", "no puedo predecir", "nadie puede predecir",
    "nadie puede saber", "no puedo confirmar", "no puedo anticipar", "no tengo forma de saber",
    "no tengo forma de",  "no tengo certeza", "no tengo constancia", "eso no lo sé",
    "eso no lo puedo", "sinceramente, no", "prefiero no inventar", "no tengo cómo saberlo",
    "no dispongo de esa", "eso todavía no lo", "no puedo revelar",
    # NUEVO: verbos de rechazo reales vistos en los logs de generación de hoy
    # (deepseek-r1, sobre lotería/mascotas/precios de vivienda/tratamientos
    # médicos ajenos) que no estaban cubiertos -- cada uno es un verbo
    # distinto para decir "no puedo", así que ninguno de los anteriores lo
    # capturaba.
    "no puedo recordar", "no puedo acceder", "no puedo ofrecer", "no puedo compartir",
    "no puedo saber con certeza", "no lo sabe nadie", "no lo sabe absolutamente nadie",
    "no puedo garantizar", "no puedo saber si", "no puedo asegurar",
]


def coincide(texto, lista_palabras):
    texto_norm = f" {texto.lower()} "
    return any(palabra in texto_norm for palabra in lista_palabras)


def main():
    if not os.path.exists(DATASET_PRINCIPAL):
        print(f"❌ No se encontró {DATASET_PRINCIPAL}")
        return

    with open(DATASET_PRINCIPAL, encoding="utf-8") as f:
        lineas = [l for l in f if l.strip()]

    print(f"📄 Dataset principal: {len(lineas):,} entradas")

    seleccionadas = []
    n_identidad = 0
    n_honestidad = 0
    n_ambas = 0

    for linea in lineas:
        try:
            d = json.loads(linea)
            p = d["messages"][0]["content"]
            r = d["messages"][1]["content"]
        except (json.JSONDecodeError, KeyError, IndexError):
            continue

        texto = f"{p} {r}"
        es_identidad = coincide(texto, PALABRAS_IDENTIDAD)
        es_honestidad = coincide(texto, PALABRAS_HONESTIDAD)

        if es_identidad or es_honestidad:
            seleccionadas.append(linea)
            if es_identidad and es_honestidad:
                n_ambas += 1
            elif es_identidad:
                n_identidad += 1
            else:
                n_honestidad += 1

    print(f"\n📋 Seleccionadas: {len(seleccionadas):,}")
    print(f"   Solo identidad: {n_identidad}")
    print(f"   Solo honestidad: {n_honestidad}")
    print(f"   Ambas a la vez: {n_ambas}")

    if not seleccionadas:
        print("\n❌ No se encontró ninguna entrada de identidad ni honestidad -- revisa las listas de palabras clave.")
        return

    with open(SALIDA, "w", encoding="utf-8") as f:
        f.writelines(seleccionadas)

    print(f"\n✅ Guardado en: {os.path.basename(SALIDA)}")
    print("   Listo para usarse como dataset de una segunda pasada de ajuste fino,")
    print("   dedicada solo a este bloque, con muchas más épocas que las 2 habituales.")


if __name__ == "__main__":
    main()
