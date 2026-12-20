"""
diagnostico_corpus_gui.py

Interfaz grafica (Gradio) para verificar la salud de
cache_y_datasets/datos_entrenamiento.bin y estimar en que areas tematicas
tiene mas o menos presencia -- pensado como referencia didactica: una
tecnica sencilla y transparente (conteo de palabras clave por categoria,
la misma familia que el TF-IDF ya usado en chat_interface.py para RAG),
no un clasificador entrenado.

DISEÑADO PARA SER SEGURO mientras otros procesos (preparar_corpus_bin.py,
entrenar_gui.py) siguen escribiendo en el mismo .bin con flock: reutiliza
exactamente la misma estrategia de lectura segura de verificar_bin.py --
un bloqueo compartido (LOCK_SH) muy breve solo para capturar un tamaño de
archivo consistente, liberado de inmediato, y nunca se lee mas alla de
ese punto.

Uso:
    python3 diagnostico_corpus_gui.py
"""
import os
import random
import unicodedata

import gradio as gr
import numpy as np
import pandas as pd

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import get_tokenizer, CONFIG_DEFAULT
from verificar_bin import (
    DATOS_BIN,
    obtener_tamano_seguro,
    verificar_tamano_par,
    verificar_rango_tokens,
    muestrear_texto,
)

VOCAB_SIZE = CONFIG_DEFAULT["vocab_size"]
enc = get_tokenizer()

# ==============================================================================
# CATEGORÍAS TEMÁTICAS: palabras clave representativas de cada área.
# Técnica deliberadamente simple y transparente (conteo normalizado), no
# un clasificador entrenado -- pensada como ejemplo didáctico de cómo
# estimar la composición de un corpus sin herramientas complejas.
# ==============================================================================
CATEGORIAS = {
    "Náutica y mar": [
        "barco", "buque", "vela", "velero", "puerto", "navegacion", "timon",
        "popa", "proa", "babor", "estribor", "marea", "oleaje", "brujula",
        "ancla", "tripulacion", "capitan", "muelle", "oceano", "navegante",
        "singladura", "cabotaje", "nudo", "estela", "arribada",
    ],
    "Literatura y narrativa": [
        "novela", "personaje", "capitulo", "poesia", "narrador", "protagonista",
        "argumento", "relato", "verso", "autor", "escritor", "editorial",
        "prologo", "metafora", "trama", "cuento", "poema", "lector",
    ],
    "Historia": [
        "siglo", "guerra", "imperio", "rey", "monarquia", "revolucion",
        "batalla", "colonizacion", "independencia", "dinastia", "conquista",
        "reino", "ejercito", "tratado",
    ],
    "Ciencia": [
        "hipotesis", "experimento", "teoria", "molecula", "atomo", "celula",
        "energia", "fisica", "quimica", "biologia", "investigacion",
        "laboratorio", "cientifico", "formula",
    ],
    "Tecnología e informática": [
        "codigo", "programa", "algoritmo", "ordenador", "software", "internet",
        "aplicacion", "datos", "servidor", "programacion", "archivo",
        "sistema", "dispositivo", "digital",
    ],
    "Derecho y política": [
        "ley", "gobierno", "constitucion", "tribunal", "sentencia",
        "parlamento", "ministerio", "decreto", "elecciones", "congreso",
        "juez", "estado", "politica",
    ],
    "Economía": [
        "mercado", "empresa", "inversion", "precio", "banco", "comercio",
        "finanzas", "impuesto", "produccion", "economia", "capital",
        "negocio", "salario",
    ],
    "Medicina y salud": [
        "paciente", "enfermedad", "tratamiento", "hospital", "medico",
        "sintoma", "diagnostico", "medicina", "salud", "cirugia", "clinica",
        "farmaco", "terapia",
    ],
    "Religión y filosofía": [
        "dios", "fe", "iglesia", "alma", "filosofia", "etica", "moral",
        "creencia", "espiritual", "sagrado", "religion", "filosofo",
    ],
    "Naturaleza y geografía": [
        "montana", "rio", "bosque", "clima", "animal", "planta", "paisaje",
        "territorio", "region", "geografia", "selva", "costa", "valle",
    ],
}


def _normalizar(texto):
    """ Minusculas y sin tildes, para que 'náutica' y 'nautica' cuenten igual. """
    texto = texto.lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


# Palabras clave ya normalizadas, una vez, al cargar el modulo
_CATEGORIAS_NORM = {
    categoria: set(_normalizar(palabra) for palabra in palabras)
    for categoria, palabras in CATEGORIAS.items()
}


def analizar_areas_tematicas(n_regiones=15, tokens_por_region=400_000, progress=None):
    """
    Muestrea n_regiones bloques GRANDES y contiguos del corpus (no cientos
    de saltos aleatorios diminutos), cuenta coincidencias de palabras clave
    por categoria, y devuelve una puntuacion normalizada.

    CORREGIDO: la version anterior hacia 150-300 lecturas aleatorias de
    solo 200 tokens cada una, disperas por todo el archivo -- el peor
    patron posible de E/S en un archivo de varios GB (cada salto tiene su
    propia latencia de disco, multiplicada cientos de veces). Con pocas
    regiones grandes (15 x 400.000 tokens = 6.000.000 tokens escaneados,
    bastante MAS texto que antes) se reduce el numero de saltos de disco
    en mas de 10x, a la vez que se analiza una muestra mayor -- mas rapido
    y mas representativo al mismo tiempo, no un compromiso entre ambos.
    """
    tamano_bytes = obtener_tamano_seguro(DATOS_BIN)
    n_tokens = tamano_bytes // 2
    if n_tokens == 0:
        return {}, 0

    tokens_por_region = min(tokens_por_region, n_tokens)

    conteos = {categoria: 0 for categoria in CATEGORIAS}
    palabras_totales_escaneadas = 0

    with open(DATOS_BIN, "rb") as f:
        for i in range(n_regiones):
            if progress is not None:
                progress((i + 1) / n_regiones, desc=f"Analizando región {i + 1}/{n_regiones}")

            inicio = random.randint(0, max(0, n_tokens - tokens_por_region))
            f.seek(inicio * 2)
            bloque = np.fromfile(f, dtype=np.uint16, count=tokens_por_region)
            texto = enc.decode(bloque.tolist())
            palabras = _normalizar(texto).split()
            palabras_totales_escaneadas += len(palabras)

            palabras_set = set(palabras)
            for categoria, claves in _CATEGORIAS_NORM.items():
                conteos[categoria] += len(palabras_set & claves)

    # Normalizar: coincidencias por cada 100 palabras clave de la categoria,
    # para que una categoria con 25 palabras clave no gane solo por tener
    # mas oportunidades de coincidir que una con 12.
    puntuaciones = {}
    for categoria, hits in conteos.items():
        n_palabras_clave = len(CATEGORIAS[categoria])
        puntuaciones[categoria] = round((hits / n_palabras_clave) * 100, 2)

    return puntuaciones, palabras_totales_escaneadas


# ==============================================================================
# FUNCIONES QUE CONECTAN CON LA INTERFAZ GRADIO
# ==============================================================================
def verificar_salud_gui():
    if not os.path.exists(DATOS_BIN):
        return f"❌ No existe `{DATOS_BIN}` todavía."

    tamano_bytes = obtener_tamano_seguro(DATOS_BIN)
    n_tokens = tamano_bytes // 2

    lineas = [f"### 📊 Tamaño verificado: {tamano_bytes:,} bytes (~{n_tokens:,} tokens)\n"]

    ok_tamano, detalle_tamano = verificar_tamano_par(tamano_bytes)
    lineas.append(f"**{'✅' if ok_tamano else '❌'} Tamaño par:** {detalle_tamano or 'Correcto, número par de bytes.'}")

    ok_rango, detalle_rango = verificar_rango_tokens(DATOS_BIN, tamano_bytes, VOCAB_SIZE)
    lineas.append(f"**{'✅' if ok_rango else '❌'} Rango de vocabulario:** {detalle_rango}")

    if ok_tamano and ok_rango:
        lineas.append("\n### ✅ El corpus supera las comprobaciones automáticas.")
    else:
        lineas.append("\n### ❌ Se encontraron problemas -- revisa los detalles antes de seguir.")

    tokenizer = get_tokenizer()
    muestras = muestrear_texto(DATOS_BIN, tamano_bytes, tokenizer, n_muestras=5, ventana_tokens=60)
    if muestras:
        lineas.append("\n### 📖 Muestras de texto decodificado (inspección visual)\n")
        for i, (posicion, texto) in enumerate(muestras, 1):
            texto_limpio = texto.replace("\n", " ⏎ ")[:280]
            lineas.append(f"**Muestra {i}** (posición de token {posicion:,}):\n> {texto_limpio}\n")

    return "\n".join(lineas)


def analizar_temas_gui(n_regiones, progress=gr.Progress()):
    if not os.path.exists(DATOS_BIN):
        return "❌ No existe el corpus todavía.", None, None

    puntuaciones, palabras_escaneadas = analizar_areas_tematicas(
        n_regiones=int(n_regiones), progress=progress
    )
    if not puntuaciones:
        return "❌ El corpus es demasiado pequeño para analizar todavía.", None, None

    # Porcentaje relativo: qué parte del "reparto" entre las 10 categorías
    # se lleva cada una. OJO -- esto NO es "el X% del corpus entero trata
    # de esto"; es "de lo que se pudo relacionar con alguna de estas 10
    # categorías, esta es la proporción de cada una". La mayoría del texto
    # de cualquier corpus (diálogos, descripciones, conectores...) no
    # coincide con ninguna palabra clave de ninguna categoría, y por tanto
    # no cuenta aquí -- ver la explicación completa en la interfaz.
    suma_total = sum(puntuaciones.values())
    porcentajes = {
        categoria: round((v / suma_total) * 100, 1) if suma_total > 0 else 0
        for categoria, v in puntuaciones.items()
    }

    orden = sorted(puntuaciones.items(), key=lambda kv: kv[1], reverse=True)
    lider = orden[0][0]

    resumen = (
        f"📊 Analizadas {int(n_regiones)} regiones grandes y contiguas del corpus "
        f"(~{palabras_escaneadas:,} palabras escaneadas en total).\n\n"
        f"**La categoría con más presencia relativa es \"{lider}\"**, con el "
        f"{porcentajes[lider]}% del reparto entre las 10 categorías analizadas.\n\n"
        f"*(Recuerda: este porcentaje compara solo estas 10 categorías entre sí, "
        f"no dice qué fracción del corpus completo trata de cada tema -- la mayoría "
        f"del texto no coincide con ninguna de estas listas de palabras. Más abajo "
        f"se explica exactamente cómo se calcula.)*"
    )

    # Se usa un DataFrame de pandas explícito (no un dict plano) porque es
    # el formato que gr.BarPlot espera de forma más consistente entre
    # versiones de Gradio -- un dict funcionaba en algunas versiones pero
    # se quedaba sin renderizar en otras, sin ningún error visible.
    datos_grafico = pd.DataFrame({
        "Categoría": [c for c, _ in orden],
        "Porcentaje": [porcentajes[c] for c, _ in orden],
        "Puntuación bruta": [v for _, v in orden],
    })

    return resumen, datos_grafico, datos_grafico[["Categoría", "Porcentaje"]]


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
with gr.Blocks(title="El Cid v3 - Diagnóstico del Corpus", analytics_enabled=False) as demo:
    gr.Markdown("# 🔍 El Cid v3 — Diagnóstico del Corpus")
    gr.Markdown(
        "Verifica la salud de `datos_entrenamiento.bin` y estima en qué áreas "
        "temáticas tiene más o menos presencia. **Seguro de ejecutar mientras "
        "otras descargas siguen escribiendo en el mismo archivo.**"
    )

    with gr.Tab("✅ Salud del corpus"):
        btn_verificar = gr.Button("Verificar Salud del Corpus", variant="primary")
        out_salud = gr.Markdown()
        btn_verificar.click(verificar_salud_gui, outputs=[out_salud])

    with gr.Tab("📚 Áreas temáticas"):
        gr.Markdown(
            "Estimación mediante conteo de palabras clave por categoría "
            "(la misma técnica de base que el TF-IDF ya usado en el RAG del "
            "chat) -- **no es un clasificador entrenado**, es una referencia "
            "aproximada y transparente sobre la composición del corpus."
        )
        with gr.Accordion("❓ ¿Qué significan estos números? (explicación para todos los públicos)", open=False):
            gr.Markdown(
                """
### ¿Qué se está midiendo?

Para cada una de las 10 categorías (Náutica, Literatura, Historia, Ciencia...)
tenemos una lista de 12 a 25 palabras representativas -- por ejemplo, la
categoría "Náutica y mar" incluye palabras como *barco, puerto, timón, marea,
capitán*. El programa coge trozos grandes de texto al azar del archivo del
corpus, los "traduce" de vuelta a texto legible, y cuenta cuántas veces
aparece alguna de esas palabras en cada categoría.

### ¿Cómo se calcula la "puntuación bruta"?

Si solo contáramos coincidencias a secas, una categoría con 25 palabras en
su lista tendría ventaja injusta sobre una con solo 12 -- tiene más
oportunidades de que algo coincida. Para que la comparación sea justa, el
número de coincidencias se divide entre el tamaño de la lista de esa
categoría, y se multiplica por 100. Ese resultado es la **"puntuación
bruta"**: se puede leer como *"coincidencias por cada 100 palabras clave
que tiene la categoría"*.

### ¿Y el "porcentaje" que ves en el gráfico?

Es una forma más fácil de leer la misma información: se suman las
puntuaciones brutas de las 10 categorías, y se calcula qué parte de ese
total se lleva cada una. Así, si "Literatura" sale con un 15%, significa
*"de lo que se pudo relacionar con alguna de estas 10 categorías,
aproximadamente un 15% corresponde a Literatura"* -- no significa que el
15% de todo el corpus sea literatura, porque la mayor parte del texto de
cualquier libro o artículo (diálogos, descripciones, conectores como "sin
embargo" o "por lo tanto"...) no contiene ninguna de estas palabras clave
concretas, y por tanto no se cuenta en ningún lado de este reparto.

### Una herramienta sencilla a propósito

Esta técnica (contar palabras clave) es deliberadamente simple y
transparente -- cualquiera puede mirar la lista de palabras de una
categoría y entender exactamente por qué salió esa puntuación. No es un
sistema de inteligencia artificial entrenado para "entender" el tema de un
texto; es un conteo, nada más. Por eso hay que tomar los resultados como
una **orientación aproximada**, no como una medición exacta y definitiva
de qué contiene el corpus.
"""
            )

        n_regiones_slider = gr.Slider(5, 30, value=15, step=1, label="Número de regiones grandes a analizar")
        btn_analizar = gr.Button("Analizar Áreas Temáticas", variant="primary")
        out_resumen = gr.Markdown()
        out_tabla = gr.Dataframe(
            headers=["Categoría", "Porcentaje", "Puntuación bruta"],
            label="Reparto por categoría",
        )
        out_grafico = gr.BarPlot(
            x="Categoría", y="Porcentaje",
            title="Presencia relativa por área temática (%)",
            height=400,
        )
        btn_analizar.click(analizar_temas_gui, inputs=[n_regiones_slider], outputs=[out_resumen, out_tabla, out_grafico])

if __name__ == "__main__":
    demo.launch()
