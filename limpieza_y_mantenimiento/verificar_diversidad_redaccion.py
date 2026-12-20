"""
verificar_diversidad_redaccion.py

La deduplicación normal (exacta y difusa, en preparar_corpus_bin.py) detecta
contenido casi idéntico. Pero un dataset puede pasar esa comprobación sin
problema y aun así tener un riesgo real: varios ejemplos con CONTENIDO
distinto pero una REDACCIÓN de apertura muy parecida entre sí ("No tengo...
así que no puedo...", "Es importante ser honesto..."). Un modelo puede
aprender a copiar esa forma de empezar en vez de generalizar el
comportamiento real que se quería enseñar -- exactamente lo que se
diagnosticó el 15 de septiembre de 2026 en El Cid v3, después de que el
ajuste fino ya hubiera terminado.

Esta herramienta compara solo las primeras palabras de cada RESPUESTA
(no la pregunta) entre sí, agrupando las que se parecen demasiado --
ANTES de lanzar un entrenamiento, no después.

Uso:
    python3 verificar_diversidad_redaccion.py
    python3 verificar_diversidad_redaccion.py --palabras-apertura 15 --umbral 0.5
"""
import argparse
import json
import os
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_500M.jsonl")


PALABRAS_VACIAS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "a", "en", "con", "por", "para", "que", "es", "son", "está", "están",
    "ser", "estar", "y", "o", "pero", "si", "se", "su", "sus", "lo",
    "le", "les", "me", "te", "nos", "mi", "tu", "este", "esta", "estos",
    "estas", "ese", "esa", "esos", "esas", "muy", "más", "menos", "también",
    "como", "cuando", "donde", "qué", "cómo", "cuándo", "dónde", "cuál",
    "cuáles", "quién", "quiénes", "porque", "sobre", "entre", "sin",
    "hasta", "desde", "hay", "ha", "han", "he", "has", "fue", "era", "eran",
    "ya", "solo", "sólo", "tan", "todo", "toda", "todos", "todas", "otro",
    "otra", "otros", "otras", "cada", "algo", "nada", "algunos", "algunas",
}


def _shingles(texto, tamano=1):
    palabras = [p for p in texto.lower().split() if p not in PALABRAS_VACIAS]
    if len(palabras) < tamano:
        return {" ".join(palabras)} if palabras else set()
    return {" ".join(palabras[i:i + tamano]) for i in range(len(palabras) - tamano + 1)}


def _jaccard(shingles_a, shingles_b):
    if not shingles_a or not shingles_b:
        return 0.0
    interseccion = len(shingles_a & shingles_b)
    union = len(shingles_a | shingles_b)
    return interseccion / union if union > 0 else 0.0


def cargar_aperturas(ruta, n_palabras_apertura):
    entradas = []
    with open(ruta, encoding="utf-8") as f:
        for num, linea in enumerate(f, start=1):
            linea = linea.strip()
            if not linea:
                continue
            try:
                data = json.loads(linea)
            except json.JSONDecodeError:
                continue
            msgs = data.get("messages", [])
            if len(msgs) < 2:
                continue
            respuesta = msgs[1].get("content", "").strip()
            # Quitar un posible bloque <thought> antes de mirar la apertura,
            # para comparar cómo empieza la RESPUESTA real, no el razonamiento.
            if respuesta.startswith("<thought>") and "</thought>" in respuesta:
                respuesta = respuesta.split("</thought>", 1)[1].strip()
            apertura = " ".join(respuesta.split()[:n_palabras_apertura])
            if apertura:
                entradas.append((num, msgs[0].get("content", "").strip(), apertura))
    return entradas


def agrupar_aperturas_similares(entradas, umbral):
    """
    Compara cada apertura contra todas las demás (O(n²), aceptable para
    datasets de hasta varios miles de entradas -- si el dataset crece
    mucho más, valdría la pena indexar con shingles como hace
    DeduplicadorDifuso, pero para este tamaño la comparación directa es
    más simple y suficientemente rápida).
    """
    shingles_por_entrada = [(num, pregunta, apertura, _shingles(apertura)) for num, pregunta, apertura in entradas]

    visitados = set()
    grupos = []
    for i in range(len(shingles_por_entrada)):
        if i in visitados:
            continue
        num_i, preg_i, ap_i, sh_i = shingles_por_entrada[i]
        grupo_actual = [(num_i, preg_i, ap_i)]
        for j in range(i + 1, len(shingles_por_entrada)):
            if j in visitados:
                continue
            num_j, preg_j, ap_j, sh_j = shingles_por_entrada[j]
            if _jaccard(sh_i, sh_j) >= umbral:
                grupo_actual.append((num_j, preg_j, ap_j))
                visitados.add(j)
        if len(grupo_actual) >= 3:  # solo interesan grupos de 3 o más -- 2 coincidencias sueltas son normales
            grupos.append(grupo_actual)
            visitados.add(i)

    return grupos


def main():
    parser = argparse.ArgumentParser(description="Detecta grupos de respuestas con aperturas de redacción parecidas entre sí.")
    parser.add_argument("--dataset", type=str, default=DATASET_PATH, help="Ruta al dataset .jsonl (por defecto: profesor_dataset_500M.jsonl)")
    parser.add_argument("--palabras-apertura", type=int, default=12, help="Cuántas palabras iniciales de cada respuesta comparar (por defecto: 12)")
    parser.add_argument("--umbral", type=float, default=0.2, help="Umbral de similitud Jaccard para considerar dos aperturas 'parecidas' (0-1, por defecto: 0.2 -- verificado con casos reales de parafraseo)")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"❌ No se encontró el dataset en {args.dataset}")
        return

    print(f"📄 Analizando: {args.dataset}")
    entradas = cargar_aperturas(args.dataset, args.palabras_apertura)
    print(f"📊 {len(entradas)} entradas con respuesta válida\n")

    grupos = agrupar_aperturas_similares(entradas, args.umbral)

    if not grupos:
        print("✅ No se encontraron grupos de 3+ respuestas con aperturas sospechosamente parecidas.")
        print("   (Esto NO garantiza cero riesgo de sobreajuste a un patrón -- solo descarta el caso más claro y detectable de esta forma.)")
        return

    print(f"⚠️  {len(grupos)} grupo(s) de respuestas con aperturas de redacción muy parecidas entre sí:\n")
    for i, grupo in enumerate(grupos, start=1):
        print(f"--- Grupo {i}: {len(grupo)} entradas ---")
        print(f"    Apertura representativa: \"{grupo[0][2]}...\"")
        for num, pregunta, apertura in grupo:
            preview_pregunta = pregunta if len(pregunta) < 70 else pregunta[:70] + "..."
            print(f"    Línea {num}: {preview_pregunta}")
        print()

    print("Recomendación: revisa estos grupos a mano. Si el CONTENIDO de fondo es distinto pero la forma")
    print("de empezar es casi idéntica, reescribe la apertura de varias de ellas con más variedad --")
    print("mismo comportamiento que enseñar, dicho de formas distintas, para que el modelo generalice")
    print("el comportamiento en vez de memorizar la plantilla de redacción concreta.")


if __name__ == "__main__":
    main()
