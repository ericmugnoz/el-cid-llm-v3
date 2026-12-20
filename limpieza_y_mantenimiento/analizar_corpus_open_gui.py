"""
analizar_corpus_open_gui.py

Interfaz grafica (Gradio) que mide cuanto material hay acumulado en
carpetas_datos/corpus_open (el texto generado con generar_corpus_ollama.py
/ generar_corpus_ollama_gui.py) y lo compara, en porcentaje, contra el
objetivo Chinchilla-optimo (20 tokens/parametro) de cinco tamanos de
modelo distintos: 500M, 1B, 7B, 14B y 27B parametros.

Tambien desglosa el total por CATEGORIA (codigo / razonamiento /
narrativa), detectada a partir del nombre de cada archivo -- el mismo
esquema de categorias ya usado en generar_corpus_ollama.py y
generar_dataset_ollama_gui.py.

Usa el tokenizador REAL del proyecto (modelo.get_tokenizer()) para
contar tokens de verdad, no una estimacion aproximada por palabras.

Requiere: pip install gradio pandas --break-system-packages

Uso:
    python3 analizar_corpus_open_gui.py
"""
import os
import unicodedata

import gradio as gr
import pandas as pd

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import get_tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_CORPUS_OPEN = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open")

# Mismas categorías (normalizadas) que usan generar_corpus_ollama.py y
# generar_dataset_ollama_gui.py -- se detectan buscando estas cadenas
# dentro del nombre de archivo, en vez de intentar parsear posiciones
# exactas separadas por "_" (frágil, dado que los nombres de modelo
# también contienen guiones bajos).
CATEGORIAS_CONOCIDAS = ["codigo", "razonamiento", "narrativa"]

# ==============================================================================
# DETECCIÓN DE IDIOMA: misma técnica que el análisis temático de
# diagnostico_corpus_gui.py -- conteo de palabras muy comunes y
# DISTINTIVAS de cada idioma (no palabras que se parezcan entre varios).
# Deliberadamente simple y transparente, no un clasificador entrenado.
#
# EXTENSIBLE: cuando empecéis a generar contenido en más idiomas, añadid
# aquí su propia lista de palabras funcionales distintivas (artículos,
# preposiciones, pronombres muy frecuentes) -- no hace falta ninguna
# librería nueva ni reentrenar nada.
# ==============================================================================
IDIOMAS_CONOCIDOS = {
    "español": [
        "el", "la", "de", "que", "y", "los", "las", "un", "una", "es", "en",
        "por", "para", "con", "su", "al", "lo", "como", "pero", "sus", "le",
        "ya", "este", "porque", "esta", "cuando", "muy", "sin", "sobre",
        "también", "hasta", "hay", "donde", "desde", "todo", "nos", "uno",
        "les", "ni", "esa", "él", "esta", "estas", "algunas", "nosotros",
        "qué", "más", "así", "aquí", "entonces",
    ],
    "inglés": [
        "the", "of", "and", "a", "to", "in", "is", "you", "that", "it",
        "he", "was", "for", "on", "are", "as", "with", "his", "they", "at",
        "be", "this", "have", "from", "or", "had", "by", "but", "not",
        "what", "all", "were", "we", "when", "your", "can", "there", "an",
        "which", "she", "do", "how", "their", "will", "would", "about",
        "into", "her", "would", "these", "than",
    ],
    # Añadir aquí idiomas futuros, por ejemplo:
    # "francés": ["le", "la", "de", "et", "les", "des", "un", "une", ...],
}


def _normalizar_palabra(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


_IDIOMAS_NORM = {
    idioma: set(_normalizar_palabra(p) for p in palabras)
    for idioma, palabras in IDIOMAS_CONOCIDOS.items()
}


def _detectar_idioma(texto, minimo_coincidencias=3):
    """
    Cuenta coincidencias de palabras funcionales distintivas de cada
    idioma en el texto, y devuelve el idioma con más coincidencias.

    CORREGIDO: con umbral 0, un fragmento de código puro como
    "def suma(a, b): return a + b" se clasificaba como "inglés" solo por
    la palabra suelta "a" -- una sola coincidencia incidental no es
    suficiente evidencia real de idioma. Se exige un mínimo de
    coincidencias (3 por defecto) antes de asignar un idioma con
    confianza; si no se alcanza, se devuelve "sin determinar".
    """
    palabras_texto = set(_normalizar_palabra(p) for p in texto.split())
    mejor_idioma = "sin determinar"
    mejor_puntuacion = 0
    for idioma, claves in _IDIOMAS_NORM.items():
        puntuacion = len(palabras_texto & claves)
        if puntuacion > mejor_puntuacion:
            mejor_puntuacion = puntuacion
            mejor_idioma = idioma
    if mejor_puntuacion < minimo_coincidencias:
        return "sin determinar"
    return mejor_idioma

# Objetivo Chinchilla-óptimo (20 tokens/parámetro) para los tamaños de
# modelo solicitados.
TAMANOS_MODELO = {
    "500M": 500_000_000,
    "1B": 1_000_000_000,
    "7B": 7_000_000_000,
    "14B": 14_000_000_000,
    "27B": 27_000_000_000,
}


def _detectar_categoria(nombre_archivo):
    nombre_normalizado = nombre_archivo.lower()
    for categoria in CATEGORIAS_CONOCIDAS:
        if f"_{categoria}_" in nombre_normalizado:
            return categoria
    return "sin clasificar"


def analizar_corpus_open(progress=gr.Progress()):
    if not os.path.isdir(CARPETA_CORPUS_OPEN):
        return (
            f"❌ No existe todavía la carpeta `{CARPETA_CORPUS_OPEN}`. "
            f"Genera algo de contenido primero con generar_corpus_ollama_gui.py.",
            None, None, None, None, None, None,
        )

    archivos = [f for f in os.listdir(CARPETA_CORPUS_OPEN) if f.endswith(".txt")]
    if not archivos:
        return (
            f"⚠️ La carpeta existe pero está vacía. Genera contenido primero con "
            f"generar_corpus_ollama_gui.py.",
            None, None, None, None, None, None,
        )

    tokenizer = get_tokenizer()
    tokens_por_categoria = {cat: 0 for cat in CATEGORIAS_CONOCIDAS + ["sin clasificar"]}
    tokens_por_idioma = {idioma: 0 for idioma in list(IDIOMAS_CONOCIDOS.keys()) + ["sin determinar"]}
    tokens_totales = 0
    archivos_con_error = 0

    for i, nombre in enumerate(archivos, 1):
        progress(i / len(archivos), desc=f"Analizando {i}/{len(archivos)}")
        ruta = os.path.join(CARPETA_CORPUS_OPEN, nombre)
        try:
            with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
                texto = f.read()
        except Exception:
            archivos_con_error += 1
            continue

        n_tokens = len(tokenizer.encode_ordinary(texto))
        categoria = _detectar_categoria(nombre)
        idioma = _detectar_idioma(texto)  # reutiliza el MISMO texto ya leído, sin releer el archivo
        tokens_por_categoria[categoria] += n_tokens
        tokens_por_idioma[idioma] += n_tokens
        tokens_totales += n_tokens

    # --- Resumen general ---
    aviso_errores = f" ⚠️ {archivos_con_error} archivos no se pudieron leer." if archivos_con_error else ""
    resumen = (
        f"### 📊 Corpus en `carpetas_datos/corpus_open`\n\n"
        f"- **Archivos analizados:** {len(archivos):,}{aviso_errores}\n"
        f"- **Tokens totales:** {tokens_totales:,}\n"
    )

    # --- Tabla/gráfico: progreso hacia cada tamaño de modelo ---
    filas_tamanos = []
    for nombre_modelo, params in TAMANOS_MODELO.items():
        objetivo = params * 20
        porcentaje = (tokens_totales / objetivo * 100) if objetivo > 0 else 0
        faltan = max(0, objetivo - tokens_totales)
        filas_tamanos.append({
            "Modelo": nombre_modelo,
            "Objetivo (tokens)": f"{objetivo:,}",
            "Porcentaje": round(min(porcentaje, 100), 2),
            "Faltan (tokens)": f"{faltan:,}",
        })
    tabla_tamanos = pd.DataFrame(filas_tamanos)
    grafico_tamanos = tabla_tamanos[["Modelo", "Porcentaje"]].copy()

    # --- Tabla/gráfico: reparto por categoría ---
    filas_categorias = []
    for categoria, tokens in sorted(tokens_por_categoria.items(), key=lambda kv: kv[1], reverse=True):
        if tokens == 0 and categoria == "sin clasificar":
            continue  # no mostrar la fila "sin clasificar" si esta vacia
        porcentaje_cat = (tokens / tokens_totales * 100) if tokens_totales > 0 else 0
        filas_categorias.append({
            "Categoría": categoria,
            "Tokens": f"{tokens:,}",
            "Porcentaje": round(porcentaje_cat, 2),
        })
    tabla_categorias = pd.DataFrame(filas_categorias)
    grafico_categorias = tabla_categorias[["Categoría", "Porcentaje"]].copy()

    # --- Tabla/gráfico: reparto por idioma ---
    filas_idiomas = []
    for idioma, tokens in sorted(tokens_por_idioma.items(), key=lambda kv: kv[1], reverse=True):
        if tokens == 0 and idioma == "sin determinar":
            continue
        porcentaje_idioma = (tokens / tokens_totales * 100) if tokens_totales > 0 else 0
        filas_idiomas.append({
            "Idioma": idioma,
            "Tokens": f"{tokens:,}",
            "Porcentaje": round(porcentaje_idioma, 2),
        })
    tabla_idiomas = pd.DataFrame(filas_idiomas)
    grafico_idiomas = tabla_idiomas[["Idioma", "Porcentaje"]].copy()

    return (
        resumen,
        tabla_tamanos, grafico_tamanos,
        tabla_categorias, grafico_categorias,
        tabla_idiomas, grafico_idiomas,
    )


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
with gr.Blocks(title="El Cid v3 - Progreso del Corpus Open", analytics_enabled=False) as demo:
    gr.Markdown("# 📈 Progreso de `corpus_open`")
    gr.Markdown(
        "Mide cuánto texto original (generado con Ollama) tienes acumulado, y cuánto "
        "falta en porcentaje para alcanzar el objetivo Chinchilla-óptimo (20 tokens por "
        "parámetro) de varios tamaños de modelo posibles. Usa el tokenizador real del "
        "proyecto, no una estimación aproximada."
    )

    btn_analizar = gr.Button("🔍 Analizar corpus_open", variant="primary")
    out_resumen = gr.Markdown()

    gr.Markdown("### Progreso hacia cada tamaño de modelo")
    out_grafico_tamanos = gr.BarPlot(x="Modelo", y="Porcentaje", title="% del objetivo Chinchilla-óptimo alcanzado", height=350)
    out_tabla_tamanos = gr.Dataframe(label="Detalle por tamaño de modelo")

    gr.Markdown("### Reparto por categoría")
    out_grafico_categorias = gr.BarPlot(x="Categoría", y="Porcentaje", title="% del total por categoría", height=350)
    out_tabla_categorias = gr.Dataframe(label="Detalle por categoría")

    gr.Markdown("### Reparto por idioma")
    gr.Markdown(
        "*Detectado por palabras funcionales distintivas (artículos, preposiciones muy "
        "frecuentes) -- técnica simple y transparente, no un clasificador entrenado. "
        "Añade idiomas nuevos en `IDIOMAS_CONOCIDOS` cuando empecéis a generar en más "
        "idiomas.*"
    )
    out_grafico_idiomas = gr.BarPlot(x="Idioma", y="Porcentaje", title="% del total por idioma", height=350)
    out_tabla_idiomas = gr.Dataframe(label="Detalle por idioma")

    btn_analizar.click(
        analizar_corpus_open,
        outputs=[
            out_resumen,
            out_tabla_tamanos, out_grafico_tamanos,
            out_tabla_categorias, out_grafico_categorias,
            out_tabla_idiomas, out_grafico_idiomas,
        ],
    )

if __name__ == "__main__":
    demo.queue().launch()
