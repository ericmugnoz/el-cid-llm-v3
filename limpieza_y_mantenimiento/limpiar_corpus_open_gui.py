"""
limpiar_corpus_open_gui.py

Verifica y limpia el contenido generado en carpetas_datos/corpus_open/
ANTES de compartirlo o incorporarlo al corpus principal -- duplicados
(exactos y difusos, entre todos los archivos), idioma (debe ser
mayoritariamente español), longitud mínima (generaciones truncadas o
fallidas), y un aviso si el texto empieza con una introducción genérica
de asistente ("Aquí tienes un texto sobre...") en vez de ir directo al
contenido.

NO incorpora nada al corpus principal -- ese paso sigue siendo
incorporar_corpus_open.py / mantenimiento_corpus_gui.py, deliberadamente
aparte. Esta herramienta solo dice qué archivos están limpios y cuáles no,
moviendo los problemáticos a corpus_open_descartado/ (nunca los borra).

Requiere: pip install gradio pandas --break-system-packages

Uso:
    python3 limpiar_corpus_open_gui.py
"""
import os
import shutil
import unicodedata
from datetime import datetime

import gradio as gr
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_CORPUS_OPEN = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open")
CARPETA_DESCARTADOS = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open_descartado")

LONGITUD_MINIMA_PALABRAS = 80  # por debajo de esto, casi seguro una generación truncada o fallida
UMBRAL_JACCARD_DUPLICADO = 0.6  # más permisivo que el del dataset -- textos largos varían más entre sí de forma natural

# Mismo criterio simple de palabras funcionales distintivas que
# analizar_corpus_open_gui.py y generar_dataset_ollama_gui.py -- nada de
# clasificador entrenado, solo listas transparentes.
PALABRAS_ESPANOL = {
    "el", "la", "de", "que", "y", "los", "las", "un", "una", "es", "en",
    "por", "para", "con", "su", "al", "lo", "como", "pero", "sus", "le",
    "ya", "este", "porque", "esta", "cuando", "muy", "sin", "sobre",
    "también", "hasta", "hay", "donde", "desde", "todo", "nos", "uno",
}
PALABRAS_INGLES = {
    "the", "of", "and", "a", "to", "in", "is", "you", "that", "it",
    "he", "was", "for", "on", "are", "as", "with", "his", "they", "at",
    "be", "this", "have", "from", "or", "had", "by", "but", "not",
}

PREFACIOS_GENERICOS = [
    "aquí tienes", "aquí está", "claro, aquí", "a continuación", "por supuesto, aquí",
    "here is", "here's", "sure, here",
]


def _normalizar_palabra(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def _parece_ingles(texto, minimo_coincidencias=5):
    palabras = set(_normalizar_palabra(p) for p in texto.split()[:300])  # con las primeras 300 palabras basta
    hits_ingles = len(palabras & PALABRAS_INGLES)
    hits_espanol = len(palabras & PALABRAS_ESPANOL)
    return hits_ingles >= minimo_coincidencias and hits_ingles > hits_espanol


def _empieza_con_prefacio_generico(texto):
    inicio = texto.strip().lower()[:80]
    return any(inicio.startswith(p) for p in PREFACIOS_GENERICOS)


def _shingles(texto, tamano=8):
    """ Shingles de 8 palabras -- ventana más ancha que el dataset SFT, apropiada para textos largos de varios cientos de palabras. """
    palabras = texto.lower().split()
    if len(palabras) < tamano:
        return {" ".join(palabras)} if palabras else set()
    return {" ".join(palabras[i:i + tamano]) for i in range(0, len(palabras) - tamano + 1, 4)}  # salto de 4 en 4, no todos -- de sobra para detectar duplicados reales sin comparar cientos de miles de shingles


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def limpiar_corpus_open(progress=gr.Progress()):
    if not os.path.isdir(CARPETA_CORPUS_OPEN):
        return f"❌ No existe la carpeta {CARPETA_CORPUS_OPEN} todavía. Genera algo primero.", pd.DataFrame()

    archivos = sorted(f for f in os.listdir(CARPETA_CORPUS_OPEN) if f.endswith(".txt"))
    if not archivos:
        return f"⚠️ No hay archivos .txt en {CARPETA_CORPUS_OPEN}.", pd.DataFrame()

    os.makedirs(CARPETA_DESCARTADOS, exist_ok=True)

    contenidos = {}
    for nombre in progress.tqdm(archivos, desc="Leyendo archivos"):
        ruta = os.path.join(CARPETA_CORPUS_OPEN, nombre)
        try:
            with open(ruta, encoding="utf-8", errors="ignore") as f:
                contenidos[nombre] = f.read()
        except OSError:
            continue

    filas = []
    shingles_por_archivo = {}
    nombres_a_mover = {}  # nombre -> motivo

    for nombre, texto in progress.tqdm(contenidos.items(), desc="Analizando calidad"):
        n_palabras = len(texto.split())
        motivo = None

        if n_palabras < LONGITUD_MINIMA_PALABRAS:
            motivo = f"demasiado corto ({n_palabras} palabras)"
        elif _parece_ingles(texto):
            motivo = "parece estar mayoritariamente en inglés"
        else:
            shingles_por_archivo[nombre] = _shingles(texto)

        aviso_prefacio = _empieza_con_prefacio_generico(texto)

        filas.append({
            "Archivo": nombre,
            "Palabras": n_palabras,
            "Estado": "pendiente",  # se rellena mas abajo tras la comparacion de duplicados
            "Aviso": "Prefacio genérico al empezar" if aviso_prefacio else "",
        })

        if motivo:
            nombres_a_mover[nombre] = motivo

    # --- Duplicados: comparación por pares entre los archivos que pasaron los filtros anteriores ---
    nombres_validos = list(shingles_por_archivo.keys())
    for i in range(len(nombres_validos)):
        if nombres_validos[i] in nombres_a_mover:
            continue
        for j in range(i + 1, len(nombres_validos)):
            if nombres_validos[j] in nombres_a_mover:
                continue
            similitud = _jaccard(shingles_por_archivo[nombres_validos[i]], shingles_por_archivo[nombres_validos[j]])
            if similitud >= UMBRAL_JACCARD_DUPLICADO:
                nombres_a_mover[nombres_validos[j]] = f"duplicado de {nombres_validos[i]} (similitud ~{similitud:.2f})"

    # --- Mover los problemáticos, actualizar la tabla de resultado ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    movidos = 0
    for fila in filas:
        nombre = fila["Archivo"]
        if nombre in nombres_a_mover:
            motivo = nombres_a_mover[nombre]
            fila["Estado"] = f"❌ Descartado: {motivo}"
            try:
                destino = os.path.join(CARPETA_DESCARTADOS, f"{timestamp}_{nombre}")
                shutil.move(os.path.join(CARPETA_CORPUS_OPEN, nombre), destino)
                movidos += 1
            except OSError as e:
                fila["Estado"] = f"⚠️ Se debía descartar ({motivo}) pero no se pudo mover: {e}"
        else:
            fila["Estado"] = "✅ Limpio"

    tabla = pd.DataFrame(filas)
    n_limpios = sum(1 for f in filas if f["Estado"] == "✅ Limpio")

    resumen = (
        f"## Resumen\n\n"
        f"- **Archivos analizados**: {len(archivos)}\n"
        f"- **✅ Limpios (se quedan en `corpus_open/`)**: {n_limpios}\n"
        f"- **❌ Descartados (movidos a `corpus_open_descartado/`)**: {movidos}\n"
    )
    n_avisos = sum(1 for f in filas if f["Aviso"])
    if n_avisos:
        resumen += (
            f"- ⚠️ **{n_avisos} archivo(s) con prefacio genérico al empezar** (ej. \"Aquí tienes un texto sobre...\") "
            f"-- no se descartan automáticamente, pero revísalos: normalmente basta con quitar la primera línea a mano.\n"
        )
    resumen += (
        "\nEsta herramienta **no** incorpora nada al corpus principal -- eso sigue siendo "
        "`incorporar_corpus_open.py` o la pestaña correspondiente de `mantenimiento_corpus_gui.py`, "
        "un paso aparte y deliberadamente manual."
    )

    return resumen, tabla


with gr.Blocks(title="El Cid v3 - Limpiar corpus_open", analytics_enabled=False) as demo:
    gr.Markdown("# 🧹 Limpiar y verificar `corpus_open`")
    gr.Markdown(
        "Revisa TODO lo generado en `carpetas_datos/corpus_open/` de una vez: duplicados entre "
        "archivos (exactos y por similitud), idioma, longitud mínima, y un aviso de prefacios "
        "genéricos de asistente. Los archivos problemáticos se **mueven** (nunca se borran) a "
        "`carpetas_datos/corpus_open_descartado/`. No incorpora nada al corpus principal -- solo limpia."
    )

    btn_limpiar = gr.Button("🧹 Analizar y limpiar corpus_open", variant="primary")
    out_resumen = gr.Markdown()
    out_tabla = gr.Dataframe(label="Detalle por archivo", wrap=True)

    btn_limpiar.click(limpiar_corpus_open, outputs=[out_resumen, out_tabla])

if __name__ == "__main__":
    demo.queue().launch()
