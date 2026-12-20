"""
analizar_temas_dataset_gui.py

Interfaz gráfica (Gradio) que analiza QUÉ TEMAS trata realmente el dataset
SFT (profesor_dataset_500M.jsonl) -- programación, LLMs/IA, ciencia,
historia, literatura, etc. -- mismo estilo visual que
analizar_corpus_open_gui.py (gr.BarPlot + tabla de detalle).

A diferencia del corpus_open (donde la categoría se sabe por el nombre del
archivo), las entradas del dataset SFT no llevan ninguna etiqueta de tema
una vez importadas -- así que aquí se detecta por CONTENIDO real (pregunta
+ respuesta), con el mismo criterio simple y transparente de coincidencia
de palabras clave que ya usa elegir_categoria() en
generar_dataset_ollama_gui.py: cualquiera puede mirar la lista de palabras
y entender por qué se clasificó así, sin caja negra de por medio.

Requiere: pip install gradio pandas --break-system-packages

Uso:
    python3 analizar_temas_dataset_gui.py
"""
import json
import os

import gradio as gr
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH_DEFECTO = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_500M.jsonl")

# ==============================================================================
# TEMAS Y SUS PALABRAS CLAVE -- ampliar esta lista es la forma normal de
# mejorar la clasificación con el tiempo, según qué tipo de contenido vaya
# entrando al dataset. El orden de los temas no importa para la detección
# (se puntúa cada uno por separado), solo para el orden en que aparecen
# aquí definidos.
# ==============================================================================
TEMAS_CONOCIDOS = {
    "Programación": [
        "función", "código", "python", "variable", "bucle", "algoritmo",
        "clase", "objeto", "programación", "programa", "script", "sintaxis",
        "compilador", "depurar", "librería", "framework", "api", "base de datos",
        "sql", "git", "servidor", "backend", "frontend",
    ],
    "LLMs / IA": [
        "modelo de lenguaje", "llm", "transformer", "atención", "rope",
        "tokeniz", "swiglu", "rmsnorm", "preentrenamiento", "ajuste fino",
        "checkpoint", "gradiente", "learning rate", "perplejidad", "embedding",
        "caché kv", "mixture of experts", "moe", "rlhf", "fine-tuning",
        "red neuronal", "inteligencia artificial", " ia ", "alucin",
    ],
    "Ciencia": [
        "física", "química", "biología", "ecuación", "fórmula", "átomo",
        "molécula", "fotosíntesis", "gravedad", "energía", "célula", "adn",
        "evolución", "probabilidad", "estadística", "número primo", "teorema",
        "reacción química", "sistema solar", "planeta", "cuántic",
    ],
    "Historia": [
        "guerra mundial", "siglo", "imperio", "civilización", "revolución",
        "histór", "antiguo", "edad media", "dinastía", "colonización",
        "independencia", "batalla", "monarquía", "arqueológ",
    ],
    "Literatura": [
        "poema", "novela", "personaje", "narrativa", "metáfora", "escritor",
        "literatura", "cuento", "poesía", "redacción", "gramática", "sinónimo",
        "voz pasiva", "estilo literario",
    ],
    "Filosofía": [
        "filosofía", "ética", "moral", "filósofo", "existencialismo",
        "epistemología", "dilema", "razonamiento lógico", "falacia",
    ],
    "Geografía": [
        "capital de", "país", "continente", "tradición", "festival",
        "cultura", "idioma oficial", "población de", "ciudad de", "región",
    ],
    "Salud": [
        "salud", "ejercicio físico", "nutrición", "sueño", "bienestar",
        "estrés", "alimentación", "dieta", "médico", "síntoma",
    ],
    "Economía": [
        "economía", "inflación", "mercado", "empresa", "inversión",
        "oferta y demanda", "finanzas", "negocio", "startup", "producto mínimo viable",
    ],
    "Tecnología": [
        "internet", "red de computadoras", "hardware", "software", "ciberseguridad",
        "nube", "blockchain", "criptomoneda", "smartphone", "wifi",
    ],
    "Honestidad": [
        # NUEVO (16 de septiembre, revisado): la primera ampliación de esta
        # lista (7 -> 21 palabras) bajó el conteo real en vez de subirlo --
        # la puntuación se normaliza dividiendo por el tamaño de la lista,
        # así que triplicar las palabras clave triplicó también el
        # denominador, y cada coincidencia individual pasó a valer un
        # tercio menos. Aquí se consolida en una lista más corta pero de
        # mayor cobertura real (tallos comunes a varias aperturas
        # distintas, no frases completas de una sola apertura concreta),
        # verificado empíricamente contra el dataset real antes de darla
        # por buena.
        "no tengo acceso", "no puedo darte", "no tengo memoria", "no tengo información",
        "no dispongo de", "no puedo proporcionar", "no lo sé", "no puedo saber",
        "no puedo predecir", "nadie puede predecir", "no puedo confirmar", "no puedo anticipar",
    ],
    # NUEVO (16 de septiembre): no existía ninguna categoría para identidad --
    # el lote generado hoy (84 ejemplos centrados en nombre y cifra de
    # parámetros) caía casi por completo en "Sin clasificar" al no haber
    # ninguna palabra clave que lo capturase, inflando artificialmente esa
    # categoría y ocultando que sí hay contenido real detrás.
    "Identidad": [
        "el cid v3", "cómo te llamas", "quién eres", "tu nombre", "quién te creó",
        "tu creador", "millones de parámetros", "te llamas", "mi nombre es",
        "me llamo", "preséntate", "tu identidad",
    ],
}


def _clasificar_tema(texto):
    """
    Puntúa el texto contra cada tema por coincidencia de palabras clave, y
    devuelve el de mayor puntuación -- mismo criterio simple y auditable
    que elegir_categoria() en generar_dataset_ollama_gui.py. "Sin clasificar"
    si ninguna palabra clave coincide con nada.

    NUEVO: la puntuación se normaliza por el número de palabras clave de
    cada tema (coincidencias por cada 10 palabras clave de la lista), mismo
    principio que ya usa diagnostico_corpus_gui.py -- sin esto, un tema con
    20 palabras clave tiene más OPORTUNIDADES de coincidir por pura
    casualidad que uno con 8, incluso si el segundo describe mejor el
    contenido real. El efecto es más sutil aquí que en el corpus (las
    entradas del dataset son cortas, con pocas coincidencias en cualquier
    caso), pero corrige igualmente los casos límite donde una entrada roza
    dos temas a la vez.

    LIMITACIÓN CONOCIDA (16 de septiembre): la categoría "Honestidad" nunca
    va a capturar el 100% del contenido real, por diseño del propio
    comportamiento que enseña -- las respuestas varían deliberadamente su
    redacción ("no lo puedo saber" vs "no puedo saberlo" vs "no sé"), y una
    coincidencia de texto literal no sigue el rastro de todas las variantes
    de orden de palabras del español sin que la lista crezca sin control (y
    crecerla demasiado diluye la puntuación de todo el tema por la
    normalización de arriba). Esta herramienta da una foto aproximada, no
    un conteo exacto -- para cifras precisas de honestidad, usar un conteo
    directo por lista de frases fijas, como el que ya se hizo para medir el
    0,52% original.
    """
    texto_normalizado = f" {texto.lower()} "
    mejor_tema = "Sin clasificar"
    mejor_puntuacion = 0.0
    for tema, palabras in TEMAS_CONOCIDOS.items():
        coincidencias = sum(1 for palabra in palabras if palabra in texto_normalizado)
        puntuacion = (coincidencias / len(palabras)) * 10 if palabras else 0.0
        if puntuacion > mejor_puntuacion:
            mejor_puntuacion = puntuacion
            mejor_tema = tema
    return mejor_tema


def analizar_temas_dataset(ruta_dataset, progress=gr.Progress()):
    ruta_dataset = (ruta_dataset or "").strip() or DATASET_PATH_DEFECTO

    if not os.path.exists(ruta_dataset):
        vacio = pd.DataFrame(columns=["Tema", "Porcentaje"])
        return f"❌ No se encontró el dataset en: {ruta_dataset}", vacio, vacio

    entradas_por_tema = {tema: 0 for tema in list(TEMAS_CONOCIDOS.keys()) + ["Sin clasificar"]}
    total_entradas = 0
    problemas_json = 0

    with open(ruta_dataset, encoding="utf-8") as f:
        lineas = f.readlines()

    for linea in progress.tqdm(lineas, desc="Clasificando entradas"):
        linea = linea.strip()
        if not linea:
            continue
        try:
            data = json.loads(linea)
        except json.JSONDecodeError:
            problemas_json += 1
            continue

        mensajes = data.get("messages", [])
        if len(mensajes) < 2:
            continue

        pregunta = mensajes[0].get("content", "")
        respuesta = mensajes[1].get("content", "")
        tema = _clasificar_tema(f"{pregunta} {respuesta}")
        entradas_por_tema[tema] += 1
        total_entradas += 1

    resumen = (
        f"## Resumen\n\n"
        f"- **Entradas analizadas**: {total_entradas:,}\n"
        f"- **Temas distintos detectados**: {sum(1 for c in entradas_por_tema.values() if c > 0)}"
    )
    if problemas_json:
        resumen += f"\n- ⚠️ Líneas con JSON inválido, omitidas: {problemas_json}"

    sin_clasificar = entradas_por_tema.get("Sin clasificar", 0)
    if total_entradas > 0 and sin_clasificar / total_entradas > 0.15:
        resumen += (
            f"\n- ⚠️ **{sin_clasificar} entradas ({sin_clasificar/total_entradas*100:.0f}%) "
            f"sin clasificar** -- si son muchas, puede que falten temas o palabras clave "
            f"en `TEMAS_CONOCIDOS` que reflejen bien el contenido real del dataset."
        )

    filas = []
    for tema, cantidad in sorted(entradas_por_tema.items(), key=lambda kv: kv[1], reverse=True):
        if cantidad == 0:
            continue
        porcentaje = (cantidad / total_entradas * 100) if total_entradas > 0 else 0
        filas.append({
            "Tema": tema,
            "Entradas": cantidad,
            "Porcentaje": round(porcentaje, 2),
        })
    tabla = pd.DataFrame(filas)
    grafico = tabla[["Tema", "Porcentaje"]].copy() if not tabla.empty else pd.DataFrame(columns=["Tema", "Porcentaje"])

    return resumen, tabla, grafico


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
with gr.Blocks(title="El Cid v3 - Temas del Dataset SFT", analytics_enabled=False) as demo:
    gr.Markdown("# 📚 Qué temas trata el dataset SFT")
    gr.Markdown(
        "Clasifica cada entrada de `profesor_dataset_500M.jsonl` por su CONTENIDO real "
        "(pregunta + respuesta) -- programación, LLMs/IA, ciencia, historia, literatura... "
        "usando coincidencia de palabras clave, mismo criterio simple y transparente que "
        "`elegir_categoria()` en `generar_dataset_ollama_gui.py`. Útil para ver de un vistazo "
        "si el dataset está desequilibrado hacia un solo tema antes de seguir ampliándolo."
    )

    with gr.Row():
        txt_dataset = gr.Textbox(label="Ruta al dataset (.jsonl)", value=DATASET_PATH_DEFECTO, scale=4)
        btn_analizar = gr.Button("🔍 Analizar temas", variant="primary", scale=1)

    out_resumen = gr.Markdown()

    gr.Markdown("### Reparto por tema")
    out_grafico = gr.BarPlot(x="Tema", y="Porcentaje", title="% de entradas por tema", height=400)
    out_tabla = gr.Dataframe(label="Detalle por tema")

    gr.Markdown(
        "*Para añadir un tema nuevo, o mejorar la detección de uno existente, edita "
        "`TEMAS_CONOCIDOS` al principio de este script -- una lista de palabras clave "
        "distintivas por tema, igual que `CATEGORIAS` en `generar_dataset_ollama_gui.py`.*"
    )

    btn_analizar.click(analizar_temas_dataset, inputs=[txt_dataset], outputs=[out_resumen, out_tabla, out_grafico])
    demo.load(analizar_temas_dataset, inputs=[txt_dataset], outputs=[out_resumen, out_tabla, out_grafico])

if __name__ == "__main__":
    demo.queue().launch()
