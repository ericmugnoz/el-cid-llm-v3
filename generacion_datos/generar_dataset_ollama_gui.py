"""
generar_dataset_ollama_gui.py

Interfaz grafica (Gradio) para generar EJEMPLOS DE AJUSTE FINO (formato
P:/THOUGHT:/R:/---, el mismo que usa ampliar_dataset_txt_gui.py) usando
tus modelos locales de Ollama -- pensado para ampliar datasets de SFT de
forma mas eficiente que escribiendolos todos a mano.

Especificas un TEMA libre, y el script elige AUTOMATICAMENTE que modelos
locales son mas adecuados para ese tema (codigo -> modelos de codigo,
matematicas/logica -> modelos de razonamiento, el resto -> modelos
generalistas), por coincidencia simple de palabras clave -- la misma
tecnica transparente ya usada en diagnostico_corpus_gui.py, no una caja
negra. Tambien puedes forzar la categoria a mano si el tema es ambiguo.

Cada generacion se VALIDA con el mismo parser real de
ampliar_dataset_txt_gui.py (parsear_txt) antes de guardarse -- los
bloques mal formados que el modelo pueda producir se descartan, no se
cuentan como ejemplos validos. Dado que el modelo final (El Cid v3) es
pequeno (~530M parametros), la calidad y limpieza de cada ejemplo importa
mas que el volumen bruto.

Guarda los .txt resultantes en carpetas_datos/dataset_generado, listos
para subir a ampliar_dataset_txt_gui.py cuando quieras incorporarlos de
verdad al dataset de ajuste fino.

Pausa segura: igual que en generar_corpus_ollama_gui.py, la generacion en
curso siempre se completa antes de detenerse.

Requiere: pip install requests gradio --break-system-packages
Y que Ollama este corriendo.

Uso:
    python3 generar_dataset_ollama_gui.py
"""
import csv
import json
import os
import random
import re
import time
import unicodedata
from datetime import datetime

import gradio as gr
import requests

from generar_corpus_ollama import llamar_ollama_streaming
from ampliar_dataset_txt_gui import parsear_txt

# ==============================================================================
# FILTROS DE CALIDAD sobre el CONTENIDO de cada bloque -- parsear_txt() ya
# valida que la ESTRUCTURA sea correcta (P:/THOUGHT:/R:/---), pero un
# modelo local puede generar un bloque estructuralmente perfecto con
# contenido inútil: la plantilla sin rellenar ("P: [pregunta]"), o
# respondiendo en inglés cuando se pidió español. Dos problemas de
# contenido distintos, encontrados en la práctica -- cada uno con su
# propio filtro.
# ==============================================================================

# Reutiliza exactamente la misma técnica de detección de idioma (palabras
# funcionales distintivas, con protección contra falsos positivos por
# código) que ya usa analizar_corpus_open_gui.py -- ver ese archivo para
# el porqué del umbral mínimo de coincidencias.
_PALABRAS_ESPANOL = {
    "el", "la", "de", "que", "y", "los", "las", "un", "una", "es", "en",
    "por", "para", "con", "su", "al", "lo", "como", "pero", "sus", "le",
    "ya", "este", "porque", "esta", "cuando", "muy", "sin", "sobre",
    "también", "hasta", "hay", "donde", "desde", "todo", "nos", "uno",
    "les", "ni", "esa", "él", "estas", "algunas", "nosotros",
    "qué", "más", "así", "aquí", "entonces",
}
_PALABRAS_INGLES = {
    "the", "of", "and", "a", "to", "in", "is", "you", "that", "it",
    "he", "was", "for", "on", "are", "as", "with", "his", "they", "at",
    "be", "this", "have", "from", "or", "had", "by", "but", "not",
    "what", "all", "were", "we", "when", "your", "can", "there", "an",
    "which", "she", "do", "how", "their", "will", "would", "about",
    "into", "her", "these", "than",
}


def _registrar_calidad_modelo(modelo, categoria, tema, n_validos, n_placeholder, n_ingles, n_descartados_formato):
    """
    Añade una fila al log CSV de calidad por modelo -- una fila por cada
    tanda generada, con el resultado real (no solo si "funcionó" o no).
    Crea el archivo con cabecera si todavía no existe. Pensado para
    abrirse en Excel/Numbers y ordenar/filtrar por modelo, comparando
    tasas de éxito reales entre ellos para decidir cuáles descartar.
    """
    es_nuevo = not os.path.exists(LOG_CALIDAD_MODELOS)
    total_intentado = n_validos + n_placeholder + n_ingles + n_descartados_formato
    tasa_exito = round(100 * n_validos / total_intentado, 1) if total_intentado > 0 else 0.0
    try:
        with open(LOG_CALIDAD_MODELOS, "a", newline="", encoding="utf-8") as f:
            escritor = csv.writer(f)
            if es_nuevo:
                escritor.writerow([
                    "timestamp", "modelo", "categoria", "tema",
                    "ejemplos_validos", "descartados_plantilla", "descartados_ingles",
                    "descartados_formato_roto", "tasa_exito_pct",
                ])
            escritor.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), modelo, categoria, tema,
                n_validos, n_placeholder, n_ingles, n_descartados_formato, tasa_exito,
            ])
    except OSError:
        pass  # el log es informativo, un fallo al escribirlo no debe detener la generación


def _normalizar_palabra_idioma(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


# NUEVO (bug real encontrado el 16 de septiembre: deepseek-r1 -- modelo de
# origen chino -- mezcló caracteres chinos en medio de frases en español,
# sin que _parece_ingles() lo detectara, ya que solo comprueba palabras
# funcionales del inglés). El chino usa un rango Unicode propio y
# completamente distinto del español, así que una comprobación de rango de
# caracteres es más fiable aquí que una lista de palabras -- no hace falta
# umbral de cantidad, una sola aparición ya es una señal real.
_PATRON_CJK = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]')


def _contiene_caracteres_cjk(texto):
    # CORREGIDO (17 septiembre 2026): con THOUGHT desactivado por defecto,
    # el campo 'thought' de cada bloque es casi siempre None ahora, no una
    # cadena vacía -- antes esto nunca se probaba porque THOUGHT casi
    # siempre tenía contenido. re.search() no acepta None, así que
    # cualquier llamada con thought=None rompía la generación completa a
    # mitad de tanda. None (ausencia de texto) no puede contener
    # caracteres CJK, así que la respuesta correcta es simplemente False.
    if texto is None:
        return False
    return bool(_PATRON_CJK.search(texto))


def _parece_ingles(texto, minimo_coincidencias=3):
    """
    True si el texto parece predominantemente en inglés -- mismo criterio
    que analizar_corpus_open_gui.py: exige un mínimo de coincidencias de
    palabras funcionales (no solo una palabra suelta como "a", que
    también existe en español) y que el inglés supere claramente al
    español, para no marcar como "inglés" un fragmento de código que
    solo tiene alguna palabra clave del lenguaje de programación.
    """
    palabras = set(_normalizar_palabra_idioma(p) for p in texto.split())
    puntuacion_en = len(palabras & _PALABRAS_INGLES)
    puntuacion_es = len(palabras & _PALABRAS_ESPANOL)
    return puntuacion_en >= minimo_coincidencias and puntuacion_en > puntuacion_es


# CORREGIDO (bug real encontrado en un ejemplo ya importado al dataset):
# un caso concreto se coló sin que NINGUNA comprobación existente lo
# detectara -- el texto no era "predominantemente inglés" (el contenido
# real en español, largo, diluía la proporción de palabras en inglés por
# debajo del umbral de _parece_ingles), y tampoco era un marcador corto
# de plantilla vacía (_parece_plantilla_sin_rellenar). Lo que tenía de
# roto era un tercer patrón distinto: el modelo NARRANDO en voz alta su
# propio proceso de generación del formato P:/THOUGHT:/R: -- citando esas
# mismas etiquetas entre comillas dentro del propio texto, en vez de
# usarlas como el delimitador real ("Then "THOUGHT:" I'll include
# reasoning... Answer R: ..."). Es un caso claramente reconocible por sí
# mismo, independiente del idioma dominante del resto del texto.
_PATRON_METACOMENTARIO_FORMATO = re.compile(
    r'"(?:P|THOUGHT|R)\s*:"'  # las etiquetas del propio formato, citadas literalmente
    r'|\bI\'ll\s+(?:include|write|generate|produce|answer)\b'
    r'|\bLet\s+me\s+(?:include|write|generate|produce|answer|think)\b'
    r"|\bWe'll\s+produce\b"
    r'|\bAnswer\s+[PR]\s*:',
    re.IGNORECASE,
)


def _contiene_metacomentario_de_formato(texto):
    """
    True si el texto parece contener al modelo narrando/pensando en voz
    alta sobre el propio formato P:/THOUGHT:/R: en vez de responder
    directamente -- señal fiable de una generación rota, sin importar si
    el resto del texto está mayoritariamente en español o en inglés.
    """
    return bool(_PATRON_METACOMENTARIO_FORMATO.search(texto))


# Fragmentos que delatan una plantilla sin rellenar -- el modelo devolvió
# el marcador literal en vez de generar contenido real.
#
# CORREGIDO (bug real encontrado con datos generados de verdad): la lista
# original solo cubría marcadores en ESPAÑOL ("[pregunta", "<respuesta>"...),
# pero los modelos locales generan con frecuencia el marcador en INGLÉS
# ("<question text>", "[Question]", "(question)", "[some question about...]")
# -- ninguno de esos casos coincidía con la lista antigua, así que se
# colaban al dataset sin que la función los detectara, y lo único que
# los descartaba en la práctica era pura coincidencia (que la respuesta
# generada junto a esa pregunta-plantilla también saliera corta). Ahora
# se usa un patrón que reconoce la palabra "pregunta/respuesta/question/
# answer" encerrada entre cualquier delimitador tipo corchete/paréntesis,
# en español o en inglés, sin depender de una lista cerrada de frases
# exactas.
_PATRON_PLACEHOLDER_DELIMITADO = re.compile(
    r'[\[<(]\s*(?:tu\s+|the\s+|some\s+|a\s+)?'
    r'(pregunta|respuesta|question|answer)'
    r'[^\]\)>]{0,60}[\]\)>]',
    re.IGNORECASE,
)

# Palabras sueltas que, SOLAS (todo el texto es justo eso), delatan lo mismo
# sin necesidad de ningún delimitador alrededor -- ej. una línea que dice
# literalmente "pregunta" y nada más.
_PALABRAS_PLACEHOLDER_SUELTAS = {"pregunta", "respuesta", "question", "answer"}

# Patrones adicionales que no siguen el patrón "palabra entre delimitadores"
# (instrucciones de plantilla del tipo "escribe aquí", no una palabra
# concreta encerrada entre corchetes) -- se conservan de la versión
# anterior, que sí los detectaba correctamente.
_PATRONES_PLACEHOLDER_LITERALES = [
    "insertar aquí", "tu pregunta aquí", "tu respuesta aquí",
    "escribe aquí", "completa aquí",
]


def _parece_plantilla_sin_rellenar(texto, longitud_minima=8):
    """
    True si el texto es sospechosamente corto, o contiene un marcador de
    plantilla sin rellenar -- ya sea encerrado entre corchetes/paréntesis
    ("<question text>", "[Question]", "(question)"...), como palabra
    suelta sin nada más ("pregunta"), o una instrucción de plantilla
    literal ("escribe aquí"), en español o en inglés.
    """
    texto_limpio = texto.strip()
    if len(texto_limpio) < longitud_minima:
        return True
    texto_lower = texto_limpio.lower()
    if texto_lower in _PALABRAS_PLACEHOLDER_SUELTAS:
        return True
    if any(patron in texto_lower for patron in _PATRONES_PLACEHOLDER_LITERALES):
        return True
    return bool(_PATRON_PLACEHOLDER_DELIMITADO.search(texto_limpio))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_SALIDA = os.path.join(BASE_DIR, "datos", "carpetas_datos", "dataset_generado")
os.makedirs(CARPETA_SALIDA, exist_ok=True)

# NUEVO: log CSV con el resultado de CADA tanda generada, para poder
# comparar manualmente qué modelos locales producen buenos resultados y
# cuáles conviene descartar, en vez de fiarse de la impresión general.
# Un archivo por PROYECTO (no por tanda), en modo append -- así se puede
# abrir en Excel/Numbers y ordenar/filtrar por modelo en cualquier momento,
# incluso a mitad de una sesión de generación larga.
LOG_CALIDAD_MODELOS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "log_calidad_modelos.csv")
os.makedirs(os.path.dirname(LOG_CALIDAD_MODELOS), exist_ok=True)

# ==============================================================================
# CATEGORÍAS: palabras clave para clasificar el TEMA automáticamente, y
# los modelos óptimos para cada una -- misma idea que
# generar_corpus_ollama_gui.py, adaptada aquí a clasificación automática
# en vez de categorías fijas elegidas a mano.
# ==============================================================================
CATEGORIAS = {
    "código": {
        "keywords": [
            "código", "codigo", "programación", "programacion", "python",
            "función", "funcion", "algoritmo", "variable", "clase", "bucle",
            "programar", "depurar", "debug", "software", "javascript", "sql",
            "api", "base de datos", "estructura de datos", "compilador",
            "git", "framework", "librería", "libreria",
        ],
        "modelos": ["deepcoder:14b", "qwen2.5-coder:14b"],
    },
    "razonamiento": {
        "keywords": [
            "matemáticas", "matematicas", "lógica", "logica", "cálculo",
            "calculo", "demostrar", "demostración", "demostracion",
            "ecuación", "ecuacion", "física", "fisica", "química", "quimica",
            "razonamiento", "problema", "teorema", "probabilidad",
            "estadística", "estadistica", "geometría", "geometria",
        ],
        "modelos": ["deepseek-r1:14b"],
    },
    "narrativa": {
        "keywords": [],  # categoría por defecto, sin palabras clave propias
        # NUEVO: se añaden variantes más grandes de las mismas familias ya
        # usadas (Gemma, Qwen) -- gemma3:27b, qwen3.5:27b y qwen3.8:27b-mlx
        # confirmadas como instaladas localmente. "qwen3.6" se deja fuera
        # por ahora: el icono de descarga en Ollama indica que todavía no
        # está descargado de verdad, así que usarlo fallaría.
        "modelos": [
            "gemma4:12b", "gemma4", "gemma3:27b",
            "qwen3:14b-q4_K_M", "qwen3.5:27b", "qwen3.8:27b-mlx",
        ],
    },
}



# ==============================================================================
# BASE DE CONOCIMIENTO SOBRE LLMs EN GENERAL -- para el perfil "Experto en LLMs",
# pensado para especializar un modelo pequeño (como El Cid v3, 530M) en temas
# de arquitectura de modelos de lenguaje, comparaciones entre modelos reales,
# y programación de LLMs. Igual que con la ficha técnica de El Cid v3, sin
# esto los modelos generadores locales inventarían o mezclarían datos sobre
# arquitecturas y comparaciones que no dominan con precisión.
# ==============================================================================
CONOCIMIENTO_LLM_GENERAL = """
CONOCIMIENTO TÉCNICO DE REFERENCIA SOBRE LLMs (úsalo para dar respuestas precisas):

ARQUITECTURA:
- Los LLMs modernos casi siempre son Transformers decoder-only (GPT, LLaMA, Mistral,
  Qwen, Gemma, DeepSeek, El Cid v3), frente a los encoder-decoder (T5) o solo-encoder
  (BERT), pensados para entender texto, no generarlo.
- Atención (attention): mecanismo central, permite que cada token pese la relevancia de
  todos los demás. La atención CAUSAL (con máscara triangular) es la que usan los modelos
  generativos -- cada token solo ve los anteriores.
- RoPE (Rotary Position Embeddings): rota los vectores query/key según la posición, en vez
  de sumar un embedding de posición aprendido. Usado por LLaMA, Mistral, Qwen, El Cid v3.
- SwiGLU: activación con compuerta multiplicativa, mejor rendimiento que ReLU/GELU a
  igualdad de parámetros. Usado por LLaMA, PaLM, El Cid v3.
- RMSNorm: normalización más barata que LayerNorm (no resta la media, solo normaliza por
  RMS). Usado por LLaMA y la mayoría de LLMs modernos.
- Modelos DENSOS (todos los parámetros se usan siempre) vs MIXTURE OF EXPERTS/MoE (solo se
  activan unos pocos "expertos" por token, permite modelos enormes con coste por token
  menor). DeepSeek-R1 (versión completa) usa MoE; Gemma, LLaMA, El Cid v3 son densos.
- Ventana de contexto: tokens máximos que el modelo puede procesar a la vez. El coste de
  la atención completa crece de forma CUADRÁTICA con la longitud de la secuencia.
- Caché KV: guarda los cálculos de clave/valor de tokens ya procesados, evitando
  recalcularlos en cada nuevo token generado -- acelera mucho la generación, sobre todo
  con contextos largos.

ENTRENAMIENTO:
- Preentrenamiento: aprender de un corpus masivo de texto, prediciendo el siguiente token.
  Da conocimiento general y comprensión del lenguaje.
- Ajuste fino / SFT (Supervised Fine-Tuning): ajustar el modelo ya preentrenado sobre
  ejemplos de pregunta-respuesta, para enseñar comportamiento conversacional.
- RLHF / RLAIF: aprendizaje por refuerzo a partir de preferencias humanas o de IA, usado
  para alinear el comportamiento del modelo más allá del SFT básico.
- DeepSeek-R1 incorpora una etapa de aprendizaje por refuerzo específica para mejorar el
  razonamiento paso a paso (chain-of-thought extenso) sobre una base ya preentrenada.
- Warmup del learning rate: empezar con LR bajo y subirlo gradualmente al inicio del
  entrenamiento, para no desestabilizar el modelo con gradientes iniciales ruidosos.
- Tokenización BPE (Byte-Pair Encoding): la técnica más común para convertir texto en
  tokens, aprendida estadísticamente sobre un corpus. Si ese corpus es mayoritariamente
  en un idioma, otros idiomas tienden a tokenizar de forma menos eficiente.

COMPARACIONES ENTRE MODELOS REALES (usa esta información tal cual, con honestidad sobre
lo que no se sabe públicamente):
- DeepSeek-R1: modelo chino, con énfasis en razonamiento mediante RL: la versión completa
  usa arquitectura MoE, a escala de cientos de miles de millones de parámetros totales
  (aunque solo una fracción se activa por token). Existen versiones "destiladas" más
  pequeñas para hacerlo más accesible en hardware modesto.
- Gemma: familia de modelos de pesos abiertos de Google, arquitectura densa, en varios
  tamaños. "Pesos abiertos" no siempre equivale a "open source" en sentido estricto: puede
  incluir licencias con restricciones de uso, sin publicar necesariamente el corpus ni el
  código de entrenamiento completo.
- Claude (Anthropic) y GPT (OpenAI): modelos comerciales de código y arquitectura NO
  públicos en detalle -- no inventes cifras exactas de parámetros ni detalles internos que
  no se han publicado oficialmente; es más honesto decir que esos detalles no son públicos
  que inventar una cifra.
- El Cid v3: ~530 millones de parámetros, denso, RoPE + SwiGLU + RMSNorm, entrenado desde
  cero por una sola persona (Eric Muñoz) con fines educativos y de código abierto real
  (código, corpus documentado y proceso, todo público).
- Diferencias de ESCALA: los modelos comerciales grandes (GPT-4, Claude, Gemini) operan en
  escalas de cientos de miles de millones de parámetros o arquitecturas MoE más complejas
  -- un modelo de 530M como El Cid v3 no compite en capacidad general con ellos, pero
  puede ser muy competente en tareas específicas y especializadas.

PROGRAMACIÓN DE LLMs (PyTorch):
- Un bucle de entrenamiento mínimo: forward pass (calcular logits y pérdida) -> backward
  pass (calcular gradientes) -> gradient clipping (evitar gradientes explosivos) ->
  optimizer.step() (actualizar pesos).
- Frameworks/librerías comunes: PyTorch (el más usado en investigación), tiktoken/
  sentencepiece (tokenización), transformers de Hugging Face (modelos preentrenados).
- Buenas prácticas reales: guardar checkpoints periódicos, vigilar NaN/Inf en la pérdida
  (señal de inestabilidad), usar mixed precision (bf16/fp16) para acelerar sin perder
  demasiada precisión, hacer benchmark del batch_size óptimo antes de un entrenamiento
  largo en vez de asumir un valor.
"""

# NUEVO (causa raíz encontrada el 15 de septiembre, tras un ajuste fino donde el 47% del
# dataset resultó ser redundante): CONOCIMIENTO_LLM_GENERAL se inyectaba COMPLETO en cada
# prompt, sin importar el tema pedido -- el modelo local, viendo ~20 conceptos concretos y
# bien desarrollados en cada llamada, gravitaba hacia repetirlos una y otra vez aunque el
# "tema" nominal fuera otra cosa. Los mismos ~20 conceptos de este bloque coincidían casi
# exactamente con los grupos de redundancia detectados después. Ahora el bloque se trocea
# por subtema, y solo se inyecta el fragmento relevante al tema real de cada tanda (ver
# seleccionar_fragmentos_relevantes) -- el resto de la referencia simplemente no se manda,
# así que no puede "tirar" del modelo hacia temas que no se han pedido.
CONOCIMIENTO_LLM_FRAGMENTOS = {
    "arquitectura_general": (
        ["decoder-only", "decoder only", "encoder-decoder", "encoder decoder", "bert", "t5", "solo-encoder"],
        "- Los LLMs modernos casi siempre son Transformers decoder-only (GPT, LLaMA, Mistral, Qwen, "
        "Gemma, DeepSeek, El Cid v3), frente a los encoder-decoder (T5) o solo-encoder (BERT), "
        "pensados para entender texto, no generarlo."
    ),
    "atencion": (
        ["atención", "attention", "causal", "self-attention"],
        "- Atención (attention): mecanismo central, permite que cada token pese la relevancia de "
        "todos los demás. La atención CAUSAL (con máscara triangular) es la que usan los modelos "
        "generativos -- cada token solo ve los anteriores."
    ),
    "rope": (
        ["rope", "rotary", "posición", "posicional", "embeddings de posición"],
        "- RoPE (Rotary Position Embeddings): rota los vectores query/key según la posición, en vez "
        "de sumar un embedding de posición aprendido. Usado por LLaMA, Mistral, Qwen, El Cid v3."
    ),
    "swiglu": (
        ["swiglu", "activación", "relu", "gelu", "compuerta"],
        "- SwiGLU: activación con compuerta multiplicativa, mejor rendimiento que ReLU/GELU a "
        "igualdad de parámetros. Usado por LLaMA, PaLM, El Cid v3."
    ),
    "rmsnorm": (
        ["rmsnorm", "normalización", "layernorm", "layer norm"],
        "- RMSNorm: normalización más barata que LayerNorm (no resta la media, solo normaliza por "
        "RMS). Usado por LLaMA y la mayoría de LLMs modernos."
    ),
    "moe": (
        ["moe", "mixture of experts", "denso", "expertos", "denso vs"],
        "- Modelos DENSOS (todos los parámetros se usan siempre) vs MIXTURE OF EXPERTS/MoE (solo se "
        "activan unos pocos \"expertos\" por token, permite modelos enormes con coste por token "
        "menor). DeepSeek-R1 (versión completa) usa MoE; Gemma, LLaMA, El Cid v3 son densos."
    ),
    "contexto": (
        ["ventana de contexto", "context window", "contexto largo", "longitud de secuencia"],
        "- Ventana de contexto: tokens máximos que el modelo puede procesar a la vez. El coste de "
        "la atención completa crece de forma CUADRÁTICA con la longitud de la secuencia."
    ),
    "cache_kv": (
        ["caché kv", "cache kv", "kv cache", "clave/valor", "clave y valor"],
        "- Caché KV: guarda los cálculos de clave/valor de tokens ya procesados, evitando "
        "recalcularlos en cada nuevo token generado -- acelera mucho la generación, sobre todo "
        "con contextos largos."
    ),
    "preentrenamiento": (
        ["preentrenamiento", "pretrain", "pre-entrenamiento", "corpus masivo"],
        "- Preentrenamiento: aprender de un corpus masivo de texto, prediciendo el siguiente token. "
        "Da conocimiento general y comprensión del lenguaje."
    ),
    "sft": (
        ["ajuste fino", "sft", "supervised fine", "fine-tuning", "fine tuning"],
        "- Ajuste fino / SFT (Supervised Fine-Tuning): ajustar el modelo ya preentrenado sobre "
        "ejemplos de pregunta-respuesta, para enseñar comportamiento conversacional."
    ),
    "rlhf": (
        ["rlhf", "rlaif", "refuerzo", "retroalimentación humana", "aprendizaje por refuerzo"],
        "- RLHF / RLAIF: aprendizaje por refuerzo a partir de preferencias humanas o de IA, usado "
        "para alinear el comportamiento del modelo más allá del SFT básico.\n"
        "- DeepSeek-R1 incorpora una etapa de aprendizaje por refuerzo específica para mejorar el "
        "razonamiento paso a paso (chain-of-thought extenso) sobre una base ya preentrenada."
    ),
    "warmup": (
        ["warmup", "calentamiento", "learning rate"],
        "- Warmup del learning rate: empezar con LR bajo y subirlo gradualmente al inicio del "
        "entrenamiento, para no desestabilizar el modelo con gradientes iniciales ruidosos."
    ),
    "tokenizacion": (
        ["tokeniza", "bpe", "byte-pair", "byte pair", "vocabulario"],
        "- Tokenización BPE (Byte-Pair Encoding): la técnica más común para convertir texto en "
        "tokens, aprendida estadísticamente sobre un corpus. Si ese corpus es mayoritariamente "
        "en un idioma, otros idiomas tienden a tokenizar de forma menos eficiente."
    ),
    "comparaciones_modelos": (
        ["deepseek", "gemma", "claude", "gpt", "comparar modelos", "modelos comerciales", "pesos abiertos", "open source"],
        "COMPARACIONES ENTRE MODELOS REALES (usa esta información tal cual, con honestidad sobre "
        "lo que no se sabe públicamente):\n"
        "- DeepSeek-R1: modelo chino, con énfasis en razonamiento mediante RL: la versión completa "
        "usa arquitectura MoE, a escala de cientos de miles de millones de parámetros totales "
        "(aunque solo una fracción se activa por token). Existen versiones \"destiladas\" más "
        "pequeñas para hacerlo más accesible en hardware modesto.\n"
        "- Gemma: familia de modelos de pesos abiertos de Google, arquitectura densa, en varios "
        "tamaños. \"Pesos abiertos\" no siempre equivale a \"open source\" en sentido estricto: puede "
        "incluir licencias con restricciones de uso, sin publicar necesariamente el corpus ni el "
        "código de entrenamiento completo.\n"
        "- Claude (Anthropic) y GPT (OpenAI): modelos comerciales de código y arquitectura NO "
        "públicos en detalle -- no inventes cifras exactas de parámetros ni detalles internos que "
        "no se han publicado oficialmente; es más honesto decir que esos detalles no son públicos "
        "que inventar una cifra.\n"
        "- Diferencias de ESCALA: los modelos comerciales grandes (GPT-4, Claude, Gemini) operan en "
        "escalas de cientos de miles de millones de parámetros o arquitecturas MoE más complejas "
        "-- un modelo de 530M como El Cid v3 no compite en capacidad general con ellos, pero "
        "puede ser muy competente en tareas específicas y especializadas."
    ),
    "elcid": (
        ["el cid", "eric muñoz", "este proyecto", "530m", "500m"],
        "- El Cid v3: ~530 millones de parámetros, denso, RoPE + SwiGLU + RMSNorm, entrenado desde "
        "cero por una sola persona (Eric Muñoz) con fines educativos y de código abierto real "
        "(código, corpus documentado y proceso, todo público)."
    ),
    "programacion_llm": (
        ["bucle de entrenamiento", "pytorch", "gradient clipping", "mixed precision", "checkpoint",
         "training loop", "optimizer", "backward", "forward pass"],
        "PROGRAMACIÓN DE LLMs (PyTorch):\n"
        "- Un bucle de entrenamiento mínimo: forward pass (calcular logits y pérdida) -> backward "
        "pass (calcular gradientes) -> gradient clipping (evitar gradientes explosivos) -> "
        "optimizer.step() (actualizar pesos).\n"
        "- Frameworks/librerías comunes: PyTorch (el más usado en investigación), tiktoken/"
        "sentencepiece (tokenización), transformers de Hugging Face (modelos preentrenados).\n"
        "- Buenas prácticas reales: guardar checkpoints periódicos, vigilar NaN/Inf en la pérdida "
        "(señal de inestabilidad), usar mixed precision (bf16/fp16) para acelerar sin perder "
        "demasiada precisión, hacer benchmark del batch_size óptimo antes de un entrenamiento "
        "largo en vez de asumir un valor."
    ),
}

_FRAGMENTO_GENERICO_LLM = (
    "- Estás generando contenido sobre LLMs (modelos de lenguaje) en general -- arquitectura, "
    "entrenamiento, o comparación entre modelos reales, según lo que pida el tema concreto."
)


def seleccionar_fragmentos_relevantes(tema, max_fragmentos=2):
    """
    Selecciona SOLO los fragmentos de CONOCIMIENTO_LLM_FRAGMENTOS relevantes
    al tema concreto de esta tanda, por coincidencia de palabras clave --
    mismo principio simple y auditable que elegir_categoria(). Si ningún
    fragmento coincide, se usa un fragmento genérico breve en vez de mandar
    los ~20 conceptos completos sin ninguna relación con lo pedido.
    """
    tema_normalizado = tema.lower()
    puntuaciones = []
    for nombre, (keywords, texto) in CONOCIMIENTO_LLM_FRAGMENTOS.items():
        puntuacion = sum(1 for kw in keywords if kw in tema_normalizado)
        if puntuacion > 0:
            puntuaciones.append((puntuacion, nombre, texto))

    if not puntuaciones:
        return _FRAGMENTO_GENERICO_LLM

    puntuaciones.sort(key=lambda x: -x[0])
    fragmentos_elegidos = [texto for _, _, texto in puntuaciones[:max_fragmentos]]
    return "\n".join(fragmentos_elegidos)

# Perfiles orientados al USUARIO: cada perfil corresponde a una categoría
# interna, pero con un nombre e instrucción de "personalidad" pensados
# para el tipo de modelo resultante que se quiere entrenar. Útil sobre
# todo para modelos pequeños (mejor especializarse en un perfil que
# mezclar) -- "Generalista / Mixto" rota entre los tres, pensado para
# modelos más grandes que sí pueden absorber más diversidad.
PERFILES = {
    "Programador": {
        "categoria": "código",
        "instruccion_persona": (
            "Responde como un programador experto y práctico: respuestas "
            "técnicamente precisas, con ejemplos de código cuando aporten "
            "claridad, directas y sin rodeos innecesarios."
        ),
    },
    "Escritor": {
        "categoria": "narrativa",
        "instruccion_persona": (
            "Responde como un escritor con sensibilidad literaria: cuida el "
            "uso del lenguaje, la fluidez narrativa y la calidad expresiva, "
            "más allá de la mera corrección."
        ),
    },
    "Científico": {
        "categoria": "razonamiento",
        "instruccion_persona": (
            "Responde como un científico riguroso: muestra el razonamiento "
            "de forma explícita y ordenada, sé preciso, y reconoce la "
            "incertidumbre cuando exista en vez de inventar certeza."
        ),
    },
    "Experto en LLMs": {
        "categoria": "razonamiento",
        "instruccion_persona": (
            "Estás generando ejemplos de entrenamiento para especializar un modelo pequeño "
            "(530M parámetros) en EXPLICAR arquitectura de modelos de lenguaje, comparar "
            "LLMs reales entre sí, y programación de LLMs.\n"
            "Reglas adicionales para estos ejemplos concretos:\n"
            "- Usa el conocimiento técnico de referencia que se te da más abajo tal cual, sin "
            "inventar cifras ni detalles sobre modelos comerciales cuyos internals no son públicos.\n"
            "- Cuando compares modelos, sé honesto sobre qué se sabe públicamente y qué no "
            "-- nunca inventes parámetros exactos de modelos cerrados como GPT o Claude.\n"
            "- Incluye ejemplos con código Python real cuando la pregunta sea de "
            "programación (bucles de entrenamiento, tokenización, etc.), no solo teoría.\n"
            "- Varía entre preguntas conceptuales (qué es X y por qué), comparativas "
            "(diferencia entre X e Y) y prácticas (cómo se implementa X)."
        ),
    },
    # NUEVO: perfil Cotidiano -- genera conversación práctica de la vida real,
    # en prosa sin markdown, con respuestas útiles y directas. Pensado para
    # compensar el sesgo del dataset hacia LLMs/IA y dar más diversidad temática.
    "Cotidiano": {
        "categoria": "narrativa",
        "instruccion_persona": (
            "Estás generando ejemplos de conversación cotidiana práctica para entrenar "
            "un modelo de lenguaje en español. Reglas estrictas para estos ejemplos:\n"
            "- Las preguntas deben ser de la vida real: hogar, trabajo, relaciones, "
            "cocina, salud básica, tecnología doméstica, viajes, dinero personal, etc.\n"
            "- Las respuestas deben escribirse en PROSA CONTINUA, sin listas con guiones, "
            "sin encabezados markdown (## o **), sin bullet points. Solo párrafos naturales.\n"
            "- Las respuestas deben ser concretas y útiles, no genéricas ni vagas. "
            "Si la pregunta tiene una respuesta práctica, dala directamente.\n"
            "- Varía la longitud: preguntas simples merecen respuestas cortas, "
            "preguntas complejas merecen más detalle, pero nunca padding innecesario."
        ),
    },
    # NUEVO: perfil Historia y Cultura -- conocimiento histórico, cultural, geográfico
    # y social, con rigor pero sin academicismo innecesario.
    "Historia y Cultura": {
        "categoria": "razonamiento",
        "instruccion_persona": (
            "Responde como un divulgador riguroso de historia y cultura: preciso con "
            "los hechos, claro en la explicación, y capaz de situar los eventos en "
            "su contexto sin simplificar en exceso ni caer en el academicismo. "
            "Cuando algo no se sabe con certeza, dilo explícitamente en vez de inventar."
        ),
    },
    # NUEVO: perfil Ciencia Aplicada -- explica ciencia de forma accesible,
    # desmitifica creencias populares, conecta la teoría con la vida real.
    "Ciencia Aplicada": {
        "categoria": "razonamiento",
        "instruccion_persona": (
            "Responde como un divulgador científico riguroso pero accesible: explica "
            "los conceptos con analogías claras cuando ayudan, desmitifica creencias "
            "populares cuando sean incorrectas, y conecta la teoría con fenómenos "
            "cotidianos. Reconoce siempre la incertidumbre científica real."
        ),
    },
    # NUEVO: perfil Psicología y Comportamiento -- bienestar, relaciones, comunicación,
    # desarrollo personal con base real, sin pseudociencia.
    "Psicología y Comportamiento": {
        "categoria": "narrativa",
        "instruccion_persona": (
            "Responde sobre psicología, comportamiento humano y bienestar desde una "
            "perspectiva informada y empática, sin recurrir a pseudociencia ni a "
            "consejos de autoayuda vacíos. Cuando algo tenga respaldo científico real, "
            "dilo; cuando sea más subjetivo o contextual, también. "
            "Escribe en prosa natural, sin listas ni encabezados markdown."
        ),
    },
}

# NUEVO: banco ampliado de temas específicos para "Experto en LLMs" -- disponible como
# respaldo/complemento cuando no se escriben temas a mano ni se autogeneran, y sobre todo
# como fuente para la rotación automática (ver elegir_tema_con_rotacion): con más temas
# concretos entre los que repartir la generación, es menos probable que unos pocos
# conceptos absorban la mayoría de las tandas, incluso sin la protección del contador.
TEMAS_LLM_AMPLIADOS = [
    "Diferencia entre tokenización a nivel de palabra, subpalabra y carácter",
    "Por qué el weight tying comparte los pesos entre el embedding y la capa de salida",
    "Qué es la temperatura al generar texto y cómo afecta a la aleatoriedad",
    "Qué es el top-k sampling y en qué se diferencia del top-p (nucleus sampling)",
    "Cómo funciona el beam search frente al muestreo aleatorio en generación de texto",
    "Qué es el overfitting en el contexto del ajuste fino y cómo se detecta",
    "Diferencia entre un modelo 'base' y un modelo 'instruct' o 'chat'",
    "Qué es el few-shot learning y en qué se diferencia del ajuste fino",
    "Qué es un adaptador LoRA y qué ventaja de memoria ofrece frente al ajuste fino completo",
    "Cómo se mide la calidad de un dataset de ajuste fino antes de entrenar con él",
    "Qué son las leyes de escala (scaling laws) en el entrenamiento de LLMs",
    "Por qué el tamaño del corpus y el número de parámetros deben crecer de forma proporcionada",
    "Qué es la cuantización de un modelo y qué compromiso implica",
    "Diferencia entre precisión fp32, fp16 y bf16 en el entrenamiento",
    "Qué es el gradient accumulation y qué problema práctico resuelve",
    "Cómo afecta el tamaño del batch al ruido del gradiente durante el entrenamiento",
    "Qué es un dataset de validación y por qué se reserva aparte del de entrenamiento",
    "Qué es la perplejidad y cómo se relaciona con la pérdida (loss)",
    "Diferencia entre un dataset sintético generado por IA y uno anotado por humanos",
    "Qué riesgos tiene entrenar con datos generados por otro LLM sin verificar",
    "Cómo se decide cuántas épocas de ajuste fino son razonables para un dataset pequeño",
    "Qué es el catastrophic forgetting al encadenar rondas de ajuste fino",
    "Por qué se recomienda un learning rate mucho más bajo en el ajuste fino que en el preentrenamiento",
    "Qué es un tokenizador compartido entre preentrenamiento y ajuste fino, y por qué debe coincidir",
    "Cómo afecta la longitud del contexto al coste de memoria durante la inferencia",
    "Qué es el formato ChatML y para qué sirven los tokens especiales de inicio/fin de turno",
    "Diferencia entre entrenar desde cero y continuar un checkpoint existente",
    "Qué es un benchmark de evaluación de LLMs y qué mide realmente",
    "Por qué comparar solo el número de parámetros entre dos modelos puede ser engañoso",
    "Qué significa que un modelo sea multilingüe y qué limita su rendimiento en idiomas minoritarios",
    "Cómo se relaciona el tamaño del vocabulario del tokenizador con la eficiencia en distintos idiomas",
    "Qué es el data leakage entre el conjunto de entrenamiento y el de evaluación",
    "Qué papel juega la deduplicación del corpus en la calidad final de un modelo",
    "Diferencia entre inferencia en CPU, GPU y aceleradores especializados",
    "Qué es el paralelismo de datos frente al paralelismo de modelo al entrenar",
    "Cómo se recupera un entrenamiento tras un corte inesperado, usando checkpoints",
    "Qué es un dataset desequilibrado y qué problema causa al entrenar",
    "Por qué un modelo pequeño puede superar a uno grande en una tarea muy específica",
    "Qué es la destilación de conocimiento entre un modelo grande y uno pequeño",
    "Cómo elegir entre ampliar el corpus de preentrenamiento o hacer más ajuste fino",
]

# NUEVO: banco de temas para el perfil "Cotidiano" -- vida real, conversación práctica,
# temas que el modelo encontrará con frecuencia en uso real cotidiano.
TEMAS_COTIDIANO = [
    "cómo organizar el tiempo libre cuando hay demasiadas cosas que hacer",
    "cómo hablar con un familiar mayor sobre tecnología que no entiende",
    "cómo decir que no a un plan sin generar conflicto",
    "cómo gestionar el dinero cuando los ingresos son irregulares",
    "cómo preparar una semana de comidas sin que sea pesado",
    "cómo mantener el orden en casa con poco tiempo disponible",
    "cómo elegir entre dos opciones cuando no tienes información suficiente",
    "cómo ayudar a un amigo que está pasando un mal momento sin ser invasivo",
    "cómo prepararse para una conversación difícil con alguien cercano",
    "cómo aprender algo nuevo por cuenta propia sin perder la motivación",
    "cómo gestionar el estrés antes de una decisión importante",
    "cómo organizar una mudanza sin que sea un caos",
    "cómo elegir un regalo cuando no conoces bien los gustos de alguien",
    "qué hacer cuando una reunión se desvía del tema y nadie la conduce",
    "cómo hablar de dinero con la pareja sin que sea una discusión",
    "cómo preparar una cena para invitados con poco tiempo y presupuesto",
    "cómo mantener el contacto con amigos cuando todos tenéis poco tiempo",
    "cómo recuperarse de un mal inicio de semana sin que afecte al resto",
    "cómo detectar si un contrato o acuerdo tiene cláusulas problemáticas",
    "cómo negociar algo pequeño (alquiler, precio de un servicio) sin incomodidad",
    "cómo explicar un problema técnico a alguien que no sabe del tema",
    "cómo crear hábitos nuevos que realmente se mantengan",
    "qué hacer cuando llevas tiempo procrastinando algo importante",
    "cómo priorizar cuando todo parece urgente a la vez",
    "cómo hacer una compra grande (mueble, electrodoméstico) sin arrepentirse",
    "cómo gestionar una queja formal a una empresa o servicio",
    "cómo enseñar algo a alguien sin que lo sienta como una clase",
    "cómo recuperar energía después de una semana muy intensa",
    "cómo preparar un viaje de varios días sin olvidar cosas importantes",
    "cómo cocinar algo con lo que hay en la nevera sin receta fija",
    "cómo establecer límites con un compañero de trabajo que invade tu espacio",
    "cómo gestionar un problema de convivencia en casa con alguien difícil",
    "qué hacer cuando no te llamas bien con el jefe pero no puedes cambiar de trabajo",
    "cómo preparar una entrevista de trabajo en poco tiempo",
    "cómo responder a críticas sin ponerte a la defensiva",
    "cómo concentrarse cuando hay muchas distracciones",
    "cómo hacer ejercicio de forma constante cuando no tienes motivación",
    "cómo manejar una situación incómoda en una reunión social",
    "cómo ahorrar dinero en el supermercado sin sacrificar demasiada calidad",
    "cómo organizarse para estudiar cuando tienes trabajo y poco tiempo",
]

# NUEVO: banco de temas para el perfil "Historia y Cultura"
TEMAS_HISTORIA_CULTURA = [
    "por qué cayó el Imperio Romano de Occidente",
    "qué fue la Ilustración y cómo cambió la forma de pensar en Europa",
    "cómo influyó la Ruta de la Seda en el intercambio cultural entre civilizaciones",
    "qué diferencia hay entre el Renacimiento italiano y el nórdico",
    "por qué la Revolución Francesa tuvo consecuencias tan duraderas",
    "cómo vivía la gente común en la Edad Media, más allá de los castillos",
    "qué fueron las Cruzadas y por qué tuvieron tanto impacto duradero",
    "cómo surgió el islam y cómo se expandió tan rápido en sus primeros siglos",
    "qué fue el colonialismo y cómo sigue afectando al mundo actual",
    "por qué la Primera Guerra Mundial no fue la 'última guerra'",
    "cómo funcionaba la esclavitud en la América colonial y por qué fue tan difícil abolirla",
    "qué fue la Guerra Fría y cómo afectó a países que no eran EEUU ni URSS",
    "cómo surgió la democracia moderna y por qué es tan diferente a la griega",
    "qué papel tuvieron las mujeres en la historia que los libros suelen ignorar",
    "cómo cambió el mundo la invención de la imprenta",
    "qué fue el Holocausto y cómo fue posible que ocurriera en Europa moderna",
    "por qué la descolonización africana no trajo la estabilidad que se esperaba",
    "cómo influyó la crisis del 29 en el surgimiento del fascismo europeo",
    "qué fue la Revolución Industrial y cómo transformó la vida cotidiana",
    "por qué la cultura pop estadounidense domina el mundo desde el siglo XX",
    "qué fue Al-Ándalus y por qué su legado sigue siendo tan debatido",
    "cómo surgió el nacionalismo y por qué fue tan explosivo en el siglo XIX",
    "qué diferencias hay entre las principales religiones abrahámicas",
    "cómo surgió el capitalismo moderno y qué lo diferencia del mercantilismo",
    "qué fue la Reforma protestante y cómo rompió la unidad cristiana de Europa",
    "por qué el Imperio Otomano duró tanto y por qué terminó colapsando",
    "qué fue la Conquista de América y qué consecuencias tuvo para las poblaciones indígenas",
    "cómo funciona el sistema de castas y por qué persiste en la India moderna",
    "qué fue la Inquisición española y cuánto hay de mito en su historia",
    "por qué la Revolución Rusa derivó en estalinismo en vez de en la utopía prometida",
]

# NUEVO: banco de temas para el perfil "Ciencia Aplicada"
TEMAS_CIENCIA_APLICADA = [
    "por qué los objetos caen aunque la Tierra esté girando",
    "cómo funciona la vacunación y por qué la inmunidad de rebaño es importante",
    "qué es la evolución por selección natural y qué no es",
    "por qué el agua sube por un tubo delgado aunque la gravedad tire hacia abajo",
    "cómo funciona el efecto placebo y qué nos dice sobre el cerebro",
    "por qué el cielo es azul pero el sol parece amarillo o rojo al atardecer",
    "qué es la radiactividad y por qué algunos materiales la emiten",
    "cómo funciona un motor eléctrico comparado con uno de combustión",
    "por qué algunos medicamentos tienen efectos secundarios aunque estén bien diseñados",
    "qué es la entropía en términos simples y por qué los cuartos se desordenan solos",
    "cómo funciona el sistema inmunitario cuando detecta una infección",
    "por qué los antibióticos no funcionan contra los virus",
    "qué es la mecánica cuántica y en qué se diferencia de la física clásica",
    "cómo funciona la resonancia magnética (MRI) para ver dentro del cuerpo",
    "por qué los aviones no caen aunque pesen cientos de toneladas",
    "qué es el efecto invernadero y cómo se diferencia del cambio climático",
    "cómo funciona el GPS para saber exactamente dónde estás",
    "por qué dormimos y qué le pasa al cerebro mientras dormimos",
    "qué es el ADN y cómo determina las características de un organismo",
    "cómo funciona la fotosíntesis a nivel molecular, más allá de la definición básica",
    "qué es la presión arterial y por qué cambia durante el día",
    "por qué algunas personas son intolerantes a la lactosa y otras no",
    "cómo funciona la memoria a corto y largo plazo en el cerebro",
    "qué es un agujero negro y cómo sabemos que existen si no podemos verlos",
    "por qué el sonido viaja más lento que la luz aunque ambos son ondas",
    "qué es el efecto placebo comparado con el nocebo y cuál tiene más fuerza",
    "cómo funcionan las baterías de litio y por qué se degradan con el tiempo",
    "por qué las estaciones del año existen y cómo varían según la latitud",
    "qué son los probióticos realmente y qué dice la ciencia sobre su utilidad",
    "cómo funciona la inteligencia artificial generativa desde el punto de vista físico del hardware",
]

# NUEVO: banco de temas para el perfil "Psicología y Comportamiento"
TEMAS_PSICOLOGIA = [
    "por qué procrastinamos aunque sabemos que perjudica",
    "qué es el sesgo de confirmación y cómo afecta a las decisiones cotidianas",
    "cómo funciona la motivación intrínseca frente a la extrínseca",
    "qué es el síndrome del impostor y cómo se manifiesta en personas competentes",
    "por qué las primeras impresiones son tan persistentes aunque sean incorrectas",
    "qué es la inteligencia emocional y qué evidencia científica hay detrás",
    "cómo funciona el duelo y por qué no sigue siempre las etapas que se describen",
    "por qué el estrés crónico daña la salud física además de la mental",
    "qué es la rumiación y cómo romper el ciclo de pensamientos repetitivos",
    "cómo afectan las redes sociales a la percepción propia y la autoestima",
    "qué dice la psicología sobre los hábitos y cómo se forman realmente",
    "por qué nos cuesta tanto pedir ayuda aunque la necesitemos",
    "qué es el efecto espectador y por qué la gente no interviene en emergencias",
    "cómo funciona la empatía a nivel neurológico y cuáles son sus límites",
    "por qué las personas toman decisiones irracionales aunque sepan que lo son",
    "qué es la resiliencia y cómo se desarrolla, más allá de las frases motivacionales",
    "cómo influye el lenguaje en la forma en que pensamos y percibimos el mundo",
    "qué es la disonancia cognitiva y cómo la resuelven las personas",
    "por qué el miedo a lo desconocido es mayor que el miedo a riesgos conocidos",
    "cómo afecta el sueño a las emociones y la toma de decisiones",
    "qué es el apego y cómo influye en las relaciones adultas",
    "por qué recordamos mejor las experiencias negativas que las positivas",
    "qué diferencia hay entre introversión real y timidez social",
    "cómo funciona la autorregulación emocional y por qué falla bajo estrés",
    "qué dice la psicología sobre la felicidad y cómo difiere de lo que intuimos",
    "por qué los grupos toman decisiones más arriesgadas que los individuos",
    "qué es la psicología positiva y qué parte de ella tiene base científica sólida",
    "cómo influye el entorno físico en el estado de ánimo y la productividad",
    "por qué las adicciones son tan difíciles de superar aunque la persona quiera",
    "qué es la teoría del aprendizaje social y cómo aprendemos de otros sin que nos lo enseñen",
]
# ver la explicación completa en el panel de la interfaz. Cifras
# aproximadas, no una fórmula exacta.
TAMANOS_ORIENTATIVOS_SFT = {
    "500M": "1.000 - 5.000 ejemplos",
    "1B": "2.000 - 8.000 ejemplos",
    "7B": "10.000 - 50.000 ejemplos",
    "14B": "20.000 - 80.000 ejemplos",
    "27B": "30.000 - 120.000 ejemplos",
}


def generar_temas_automaticos_para_dataset(modelo, perfil, n_temas=15, timeout_segundos=60):
    """
    Igual que generar_temas_automaticos() en generar_corpus_ollama_gui.py,
    pero adaptado al contexto de un perfil de DATASET (no de categoría de
    corpus) -- le pide a un modelo local que invente temas nuevos y
    específicos según el perfil elegido (Programador, Científico,
    Experto en LLMs...), en vez de depender de la lista fija precargada
    en la interfaz. Devuelve lista vacía si algo falla.
    """
    descripciones_por_perfil = {
        "Programador": "programación y desarrollo de software, pensados para preguntas técnicas con respuesta práctica",
        "Escritor": "escritura creativa y narrativa, pensados para ejercicios de estilo y redacción",
        "Científico": "ciencia, matemáticas y razonamiento riguroso",
        "Experto en LLMs": "arquitectura de modelos de lenguaje, comparación entre LLMs reales, y programación de LLMs en Python",
        "Cotidiano": "vida cotidiana práctica: hogar, trabajo, relaciones, cocina, salud básica, tecnología doméstica, viajes, dinero personal, convivencia y hábitos",
        "Historia y Cultura": "historia, cultura, civilizaciones, geografía humana, arte y su impacto en el mundo actual",
        "Ciencia Aplicada": "fenómenos científicos cotidianos explicados de forma accesible: física, biología, química, astronomía, tecnología y medicina",
        "Psicología y Comportamiento": "psicología práctica, comportamiento humano, bienestar emocional, relaciones interpersonales y sesgos cognitivos",
    }
    descripcion = descripciones_por_perfil.get(perfil, "conocimiento general útil para entrenar un modelo de lenguaje")

    prompt = (
        f"Genera exactamente {n_temas} temas distintos y específicos sobre "
        f"{descripcion}. Cada tema debe ser una frase corta (entre 5 y 15 palabras), "
        f"sin numeración ni viñetas ni explicaciones adicionales, uno por línea. "
        f"No repitas ideas parecidas entre sí."
    )
    try:
        texto = ""
        for evento in llamar_ollama_streaming(modelo, prompt, num_tokens=500, temperatura=0.9, timeout_segundos=timeout_segundos):
            if evento["tipo"] == "completo":
                texto = evento["texto"]
    except Exception:
        return []

    # CORREGIDO (bug real encontrado el 15 de septiembre): antes, CUALQUIER línea no
    # vacía de la respuesta del modelo se aceptaba como "tema" -- sin comprobar longitud,
    # idioma, ni si en realidad era el modelo razonando en voz alta sobre qué temas
    # inventar ("I should make sure each topic is unique...", "Let me list them out...")
    # en vez de darlos directamente. Con un modelo que no seguía bien la instrucción
    # (visto con qwen2.5-coder), esas líneas de metacomentario -- a menudo larguísimas,
    # párrafos enteros -- se colaban como "temas", y como esta función solo se llama UNA
    # VEZ al principio para las cientos de tandas de toda la sesión, un solo fallo aquí
    # contaminaba el resto de una tanda larga entera.
    MAX_PALABRAS_TEMA = 20  # el prompt pide 5-15 palabras; se da algo de margen, no el doble
    temas_generados = []
    for linea in texto.splitlines():
        linea = linea.strip(" \t-*•0123456789.).")
        linea = linea.strip()
        if not linea:
            continue
        n_palabras = len(linea.split())
        if n_palabras == 0 or n_palabras > MAX_PALABRAS_TEMA:
            continue  # demasiado corta (vacía) o demasiado larga para ser un tema real, no un párrafo
        if _parece_ingles(linea, minimo_coincidencias=2):
            continue  # se pidió en español; una línea mayormente en inglés no es un tema válido aquí
        temas_generados.append(linea)

    return temas_generados[:n_temas]


def elegir_categoria(tema):
    """
    Elige la categoría (y por tanto los modelos) más adecuada para un
    tema libre, por coincidencia de palabras clave -- técnica simple y
    transparente: cualquiera puede mirar la lista de palabras y entender
    por qué se eligió esa categoría, sin caja negra de por medio.
    """
    tema_normalizado = tema.lower()
    mejor_categoria = "narrativa"
    mejor_puntuacion = 0
    for nombre, datos in CATEGORIAS.items():
        puntuacion = sum(1 for kw in datos["keywords"] if kw in tema_normalizado)
        if puntuacion > mejor_puntuacion:
            mejor_puntuacion = puntuacion
            mejor_categoria = nombre
    return mejor_categoria


def construir_prompt_dataset(tema, n_ejemplos, incluir_thought=False, instruccion_persona="", fragmento_conocimiento="", temas_a_evitar=None):
    """
    Construye el prompt que pide a Ollama ejemplos en formato P:/R:/---.

    DECISIÓN DE ARQUITECTURA (17 septiembre 2026): se elimina el bloque
    THOUGHT por defecto. Los modelos pequeños (~530M) no tienen capacidad
    real para chain-of-thought genuino -- el THOUGHT memorizaba patrones
    formales sin contenido real y causaba contaminación de estilo entre
    categorías del dataset. El parámetro incluir_thought se conserva por
    compatibilidad pero ya no se usa en la práctica.
    """
    ejemplo = (
        "P: ¿Cuál es la capital de Francia?\n"
        "R: La capital de Francia es París.\n"
        "---"
    )

    linea_persona = f"{instruccion_persona}\n\n" if instruccion_persona else ""
    linea_conocimiento = f"{fragmento_conocimiento}\n\n" if fragmento_conocimiento else ""

    linea_evitar = ""
    if temas_a_evitar:
        lista_evitar = ", ".join(f'"{t}"' for t in temas_a_evitar[:10])
        linea_evitar = (
            f"IMPORTANTE: estos temas YA tienen suficientes ejemplos en el dataset, "
            f"EVITA generar contenido sobre ellos aunque parezcan relacionados con el tema "
            f"pedido: {lista_evitar}.\n\n"
        )

    return (
        f"{linea_persona}"
        f"{linea_conocimiento}"
        f"{linea_evitar}"
        f"Genera exactamente {n_ejemplos} ejemplos de entrenamiento DISTINTOS "
        f"entre sí sobre el tema: \"{tema}\".\n\n"
        f"Este es el FORMATO exacto que debes seguir (el ejemplo es sobre "
        f"geografía SOLO para mostrar la estructura -- tu tema real es "
        f"\"{tema}\", NO geografía ni capitales):\n\n{ejemplo}\n\n"
        f"RECUERDA: el tema de tus {n_ejemplos} ejemplos es \"{tema}\".\n\n"
        f"Reglas estrictas:\n"
        f"- Cada ejemplo empieza con 'P:' seguido de la pregunta.\n"
        f"- Después va 'R:' seguido de la respuesta final, completa y correcta.\n"
        f"- Cada ejemplo termina con '---' solo en su propia línea.\n"
        f"- Las {n_ejemplos} preguntas deben cubrir aspectos DIFERENTES del tema.\n"
        f"- Escribe TODO en español, con calidad real y respuestas correctas.\n"
        f"- Las respuestas deben ser en PROSA CONTINUA, sin listas con guiones "
        f"ni encabezados markdown (## o **).\n"
        f"- No escribas nada antes del primer 'P:' ni después del último '---'.\n"
    )


# ==============================================================================
# REGISTRO PERSISTENTE DE TEMAS GENERADOS (NUEVO)
# ==============================================================================
# Petición explícita tras el sobreajuste del 15 de septiembre: llevar la cuenta de
# cuántas veces se ha generado contenido sobre cada tema, para poder (a) decírselo
# al modelo explícitamente ("evita estos temas, ya están cubiertos") y (b) rotar
# AUTOMÁTICAMENTE hacia otro tema cuando uno alcanza el límite, en vez de seguir
# insistiendo. Persiste entre sesiones (archivo JSON), no solo durante una tanda --
# la sobrerrepresentación de hoy se acumuló a lo largo de VARIAS sesiones de
# generación, no en una sola.
RUTA_REGISTRO_TEMAS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "registro_temas_dataset.json")
LIMITE_REPETICION_TEMA = 3  # a partir de aquí, se considera "suficientemente cubierto"


def cargar_registro_temas():
    if not os.path.exists(RUTA_REGISTRO_TEMAS):
        return {}
    try:
        with open(RUTA_REGISTRO_TEMAS, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}  # un registro corrupto no debe impedir generar -- se empieza de cero


def guardar_registro_temas(registro):
    os.makedirs(os.path.dirname(RUTA_REGISTRO_TEMAS), exist_ok=True)
    try:
        with open(RUTA_REGISTRO_TEMAS, "w", encoding="utf-8") as f:
            json.dump(registro, f, ensure_ascii=False, indent=2)
    except OSError:
        pass  # el registro es una mejora, no algo crítico -- un fallo aquí no debe detener la generación


def _clave_tema(perfil, tema):
    """ Normaliza tema (minúsculas, sin espacios de sobra) para que pequeñas variaciones de mayúsculas/espacios no creen entradas duplicadas en el registro. """
    return f"{perfil}::{tema.strip().lower()}"


def incrementar_tema(registro, perfil, tema):
    clave = _clave_tema(perfil, tema)
    registro[clave] = registro.get(clave, 0) + 1
    return registro


def contador_tema(registro, perfil, tema):
    return registro.get(_clave_tema(perfil, tema), 0)


def elegir_tema_con_rotacion(temas_lista, registro, perfil, limite=LIMITE_REPETICION_TEMA):
    """
    Elige un tema al azar de temas_lista, evitando los que ya alcanzaron el
    límite de repetición -- si TODOS los temas de la lista ya están al
    límite, se elige igualmente el MENOS repetido de todos (nunca se
    bloquea la generación por completo), pero se avisa de que sería buen
    momento para añadir temas nuevos a la lista.

    Devuelve (tema_elegido, hubo_rotacion: bool, todos_saturados: bool).
    """
    temas_disponibles = [t for t in temas_lista if contador_tema(registro, perfil, t) < limite]

    if temas_disponibles:
        elegido = random.choice(temas_disponibles)
        hubo_rotacion = len(temas_disponibles) < len(temas_lista)
        return elegido, hubo_rotacion, False

    # Todos saturados -- se elige el menos repetido de todos, en vez de bloquear
    elegido = min(temas_lista, key=lambda t: contador_tema(registro, perfil, t))
    return elegido, True, True




# Bandera de pausa compartida -- mismo patrón que los otros scripts con GUI.
_estado_pausa = {"solicitada": False}


def solicitar_pausa():
    _estado_pausa["solicitada"] = True
    return "⏳ Pausa solicitada. Terminará la generación en curso y se detendrá antes de empezar la siguiente..."


def cargar_temas_desde_fuentes(archivos, ruta_carpeta, texto_directo):
    """
    Combina temas de tres fuentes posibles (archivos .txt subidos, carpeta
    con archivos .txt, y texto escrito directamente) y devuelve una lista
    deduplicada de temas, manteniendo el orden de aparición.

    Formato esperado de los .txt: un tema por línea, líneas en blanco
    ignoradas, líneas que empiezan con '#' tratadas como comentarios.
    """
    temas = []
    vistos = set()

    def añadir(tema):
        t = tema.strip()
        if t and not t.startswith("#") and t not in vistos:
            temas.append(t)
            vistos.add(t)

    # 1. Archivos subidos directamente en la interfaz (lista de rutas temporales)
    if archivos:
        for archivo in (archivos if isinstance(archivos, list) else [archivos]):
            ruta = archivo if isinstance(archivo, str) else getattr(archivo, "name", None)
            if ruta and os.path.isfile(ruta):
                try:
                    with open(ruta, encoding="utf-8", errors="replace") as f:
                        for linea in f:
                            añadir(linea)
                except Exception:
                    pass  # archivo ilegible, se ignora sin detener el proceso

    # 2. Carpeta escrita a mano -- carga todos los .txt que encuentre dentro
    if ruta_carpeta and os.path.isdir(ruta_carpeta.strip()):
        for nombre in sorted(os.listdir(ruta_carpeta.strip())):
            if nombre.lower().endswith(".txt"):
                ruta_archivo = os.path.join(ruta_carpeta.strip(), nombre)
                try:
                    with open(ruta_archivo, encoding="utf-8", errors="replace") as f:
                        for linea in f:
                            añadir(linea)
                except Exception:
                    pass

    # 3. Texto escrito directamente en el textarea (respaldo / complemento)
    for linea in (texto_directo or "").splitlines():
        añadir(linea)

    return temas


# NUEVO (petición del usuario, 17 de septiembre): en vez de escribir la
# ruta de la carpeta de bancos de temas a ciegas, se lista de verdad qué
# .txt hay dentro de bancos_de_temas/, para elegir con un desplegable de
# selección múltiple -- "🔄 Actualizar lista" detecta archivos añadidos
# después, sin reiniciar la interfaz.
CARPETA_BANCOS_TEMAS = os.path.join(BASE_DIR, "datos", "bancos_de_temas")


def listar_bancos_de_temas(carpeta=CARPETA_BANCOS_TEMAS):
    if not os.path.isdir(carpeta):
        return []
    return sorted(f for f in os.listdir(carpeta) if f.lower().endswith(".txt"))


def _etiqueta_amigable(nombre_archivo):
    """ 'bancos_temas_ciencia_aplicada.txt' -> 'Ciencia Aplicada' """
    base = nombre_archivo
    for prefijo in ("bancos_temas_", "banco_temas_", "temas_"):
        if base.startswith(prefijo):
            base = base[len(prefijo):]
            break
    base = base.rsplit(".", 1)[0]
    etiqueta = base.replace("_", " ").strip().title()
    # .title() capitaliza mal algunas siglas ("Llms" en vez de "LLMs") --
    # se corrigen las conocidas a mano, con la capitalización exacta deseada.
    CORRECCIONES = {"Llm": "LLM", "Llms": "LLMs", "Ia": "IA", "Rag": "RAG", "Cot": "CoT"}
    for buscar, reemplazar in CORRECCIONES.items():
        etiqueta = re.sub(rf"\b{buscar}\b", reemplazar, etiqueta)
    return etiqueta


def opciones_bancos_de_temas(carpeta=CARPETA_BANCOS_TEMAS):
    """ Lista de etiquetas legibles (solo texto) para el Dropdown -- una
    versión con tuplas (etiqueta, archivo) como choices dejaba el
    desplegable vacío en la versión de Gradio instalada (multiselect +
    tuplas no se renderizaba bien). Con texto plano, resolver_archivo_de_etiqueta()
    hace la conversión inversa cuando hace falta el nombre de archivo real. """
    return [_etiqueta_amigable(f) for f in listar_bancos_de_temas(carpeta)]


def resolver_archivo_de_etiqueta(etiqueta, carpeta=CARPETA_BANCOS_TEMAS):
    """ Inversa de _etiqueta_amigable: dada una etiqueta ya elegida en el
    Dropdown, encuentra el nombre de archivo real que la produjo. """
    for nombre_archivo in listar_bancos_de_temas(carpeta):
        if _etiqueta_amigable(nombre_archivo) == etiqueta:
            return nombre_archivo
    return None


def generar_dataset_gui(
    tema, temas_archivos, bancos_seleccionados, perfil, instruccion_personalizada, categoria_personalizada,
    n_ejemplos_por_generacion, incluir_thought,
    num_tokens, temperatura, limite_generaciones, generaciones_por_modelo,
    autogenerar_temas=False, modelo_especifico="(usar categoría de arriba)",
    progress=gr.Progress(),
):
    _estado_pausa["solicitada"] = False  # por si quedó activada de una sesión anterior

    # Combinar temas de las tres fuentes: archivos subidos, carpeta, y textarea
    # Los bancos elegidos en el desplegable llegan como etiquetas legibles
    # ("Ciencia Aplicada") -- se resuelven a su nombre de archivo real antes
    # de combinarlos con las otras dos fuentes (archivos subidos y texto
    # escrito a mano), exactamente igual que se combinaban antes.
    rutas_bancos_elegidos = []
    for etiqueta in (bancos_seleccionados or []):
        nombre_archivo = resolver_archivo_de_etiqueta(etiqueta)
        if nombre_archivo:
            rutas_bancos_elegidos.append(os.path.join(CARPETA_BANCOS_TEMAS, nombre_archivo))
    archivos_combinados = list(temas_archivos or []) + rutas_bancos_elegidos
    temas_lista = cargar_temas_desde_fuentes(archivos_combinados, None, tema)
    log = []

    # NUEVO (petición explícita: "si no se pierde todo"): hasta ahora, solo
    # se conservaban las últimas 30 líneas EN MEMORIA para no saturar la
    # caja de texto de Gradio -- útil para la interfaz, pero significa que
    # en una generación larga (toda una noche, cientos de tandas) el
    # histórico real de qué pasó se perdía casi por completo en cuanto
    # avanzaba lo suficiente. Ahora cada línea se escribe también, completa,
    # a un archivo con marca de tiempo -- la interfaz sigue mostrando solo
    # lo último (por legibilidad), pero el archivo conserva todo.
    CARPETA_LOGS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "dataset_logs")
    os.makedirs(CARPETA_LOGS, exist_ok=True)
    ruta_log_archivo = os.path.join(
        CARPETA_LOGS, f"generar_dataset_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    )

    def registrar(msg):
        log.append(msg)
        try:
            with open(ruta_log_archivo, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
                f.flush()
        except OSError:
            pass  # el log a archivo es una comodidad extra, un fallo aquí no debe detener la generación
        return "\n".join(log[-30:])

    # Si se activó "autogenerar temas con IA", no hace falta que el usuario
    # haya escrito nada -- los temas se generarán más abajo, una vez se
    # sepa qué modelo usar según el perfil elegido. Si NO está activado,
    # sigue haciendo falta al menos un tema escrito a mano, como siempre.
    if not autogenerar_temas and not temas_lista:
        yield registrar("❌ Escribe al menos un tema antes de generar (o marca 'Autogenerar temas con IA')."), ""
        return

    tema = temas_lista[0] if temas_lista else ""  # se usa solo para elegir categoría/perfil automático, no para generar

    # Construir la lista de "sesiones" (modelo, categoría, instrucción de
    # personalidad) según el perfil elegido:
    #   - Automático: se detecta la categoría por palabras clave del tema,
    #     sin instrucción de personalidad añadida (comportamiento de siempre).
    #   - Programador / Escritor / Científico: un único perfil, sus propios
    #     modelos y su instrucción de personalidad correspondiente.
    #   - Personalizado: tu propia instrucción de personalidad, con la
    #     categoría de modelos que tú elijas.
    #   - Generalista / Mixto: combina los TRES perfiles fijos -- sus
    #     modelos y personalidades respectivas -- pensado para modelos
    #     objetivo más grandes, que se benefician de más diversidad que un
    #     modelo pequeño.
    if perfil == "Automático (por palabras clave)":
        categoria_auto = elegir_categoria(tema)
        sesiones = [(m, categoria_auto, "") for m in CATEGORIAS[categoria_auto]["modelos"]]
        yield registrar(f"📁 Guardando en: {CARPETA_SALIDA}"), ""
        yield registrar(f"Temas: {len(temas_lista)} → Categoría detectada (por el primero): {categoria_auto}"), ""
    elif perfil == "Personalizado":
        instruccion_personalizada = (instruccion_personalizada or "").strip()
        if not instruccion_personalizada:
            yield registrar("❌ Escribe una instrucción de personalidad para el perfil Personalizado."), ""
            return
        cat = categoria_personalizada
        # NUEVO: si se eligió un modelo concreto (no el valor por defecto
        # "usar categoría de arriba"), se usa SOLO ese modelo, ignorando
        # la categoría -- útil para probar un modelo recién descargado sin
        # que rote entre varios de la misma categoría.
        if modelo_especifico and modelo_especifico != "(usar categoría de arriba)":
            sesiones = [(modelo_especifico, cat, instruccion_personalizada)]
            yield registrar(f"📁 Guardando en: {CARPETA_SALIDA}"), ""
            yield registrar(f"Temas: {len(temas_lista)} → Perfil: Personalizado → Modelo concreto: {modelo_especifico}"), ""
            yield registrar(
                f"   ℹ️ Con un modelo concreto elegido, el control 'Rondas antes de cambiar de modelo' "
                f"no tiene efecto -- solo hay un modelo en juego, así que todas las tandas se generan con "
                f"'{modelo_especifico}', sin ninguna rotación."
            ), ""
        else:
            sesiones = [(m, cat, instruccion_personalizada) for m in CATEGORIAS[cat]["modelos"]]
            yield registrar(f"📁 Guardando en: {CARPETA_SALIDA}"), ""
            yield registrar(f"Temas: {len(temas_lista)} → Perfil: Personalizado → Categoría de modelos: {cat}"), ""
        yield registrar(f"Instrucción: \"{instruccion_personalizada}\""), ""
    elif perfil == "Generalista / Mixto":
        sesiones = []
        for nombre_perfil, datos_perfil in PERFILES.items():
            cat = datos_perfil["categoria"]
            for m in CATEGORIAS[cat]["modelos"]:
                sesiones.append((m, cat, datos_perfil["instruccion_persona"]))
        yield registrar(f"📁 Guardando en: {CARPETA_SALIDA}"), ""
        yield registrar(f"Temas: {len(temas_lista)} → Perfil: Generalista/Mixto "
                         f"(rotando Programador + Escritor + Científico)"), ""
    else:
        datos_perfil = PERFILES[perfil]
        cat = datos_perfil["categoria"]
        sesiones = [(m, cat, datos_perfil["instruccion_persona"]) for m in CATEGORIAS[cat]["modelos"]]
        yield registrar(f"📁 Guardando en: {CARPETA_SALIDA}"), ""
        yield registrar(f"Temas: {len(temas_lista)} → Perfil: {perfil} → Categoría: {cat}"), ""

    # NUEVO: autogeneración de temas con IA -- se hace AQUÍ, ya con
    # 'sesiones' construido, porque hace falta saber qué modelo usar para
    # pedirle que invente los temas. Si falla (Ollama no responde, etc.),
    # se cae de vuelta a los temas escritos a mano si los hubiera; si no
    # hay ningún respaldo posible, se detiene con un error claro en vez de
    # arrancar sin ningún tema con el que generar nada.
    if autogenerar_temas:
        modelo_para_temas = sesiones[0][0] if sesiones else None
        if modelo_para_temas is None:
            yield registrar("❌ No hay ningún modelo disponible para autogenerar temas con este perfil."), ""
            return
        yield registrar(f"🎲 Autogenerando temas con IA usando '{modelo_para_temas}' (perfil: {perfil})..."), ""
        temas_autogenerados = generar_temas_automaticos_para_dataset(modelo_para_temas, perfil, n_temas=15)
        if temas_autogenerados:
            temas_lista = temas_autogenerados
            yield registrar(f"   ✅ {len(temas_lista)} temas nuevos generados: {temas_lista}"), ""
        elif temas_lista:
            yield registrar(f"   ⚠️ La autogeneración falló -- usando los {len(temas_lista)} temas escritos a mano como respaldo."), ""
        else:
            yield registrar("❌ La autogeneración de temas falló y no hay ningún tema escrito a mano como respaldo."), ""
            return

    limite = int(limite_generaciones) if limite_generaciones and limite_generaciones > 0 else None
    generaciones_por_modelo = max(1, int(generaciones_por_modelo))
    n_ejemplos_por_generacion = max(1, int(n_ejemplos_por_generacion))

    # NUEVO: registro persistente de temas ya generados, y ampliación del banco de temas
    # para "Experto en LLMs" -- si hay pocos temas propios (escritos a mano o
    # autogenerados), se añaden los del banco ampliado como opciones extra para rotar,
    # sin descartar los que ya había. Esto da más "sitio" entre el que repartir la
    # generación, en vez de que unos pocos temas absorban toda la tanda.
    registro_temas = cargar_registro_temas()

    # Mapa de bancos de temas por perfil -- cada perfil tiene su banco de respaldo
    # que se añade automáticamente cuando el usuario no ha escrito temas a mano o
    # hay pocos. Mismo mecanismo que ya existía para "Experto en LLMs".
    BANCOS_POR_PERFIL = {
        "Experto en LLMs": TEMAS_LLM_AMPLIADOS,
        "Cotidiano": TEMAS_COTIDIANO,
        "Historia y Cultura": TEMAS_HISTORIA_CULTURA,
        "Ciencia Aplicada": TEMAS_CIENCIA_APLICADA,
        "Psicología y Comportamiento": TEMAS_PSICOLOGIA,
    }
    banco = BANCOS_POR_PERFIL.get(perfil)
    if banco and len(temas_lista) < 15:
        temas_extra = [t for t in banco if t not in temas_lista]
        temas_lista = temas_lista + temas_extra
        yield registrar(f"   ➕ Banco de temas ampliado con {len(temas_extra)} temas adicionales (perfil {perfil})."), ""

    contador = 0
    total_validos = 0
    total_descartados = 0
    indice_modelo = 0
    fallos_consecutivos = 0
    MAX_FALLOS_CONSECUTIVOS = 5  # tras esta cantidad de fallos seguidos, se detiene en vez de reintentar para siempre

    while limite is None or contador < limite:
        modelo, categoria, instruccion_persona = sesiones[indice_modelo % len(sesiones)]
        yield registrar(f"\n🔄 Modelo '{modelo}' ({categoria}) — {generaciones_por_modelo} tandas seguidas..."), ""

        for _ in range(generaciones_por_modelo):
            if limite is not None and contador >= limite:
                break

            # Pausa segura: solo entre generaciones, nunca a mitad de una.
            if _estado_pausa["solicitada"]:
                resumen = (f"⏸️ Pausado tras {contador} tandas. "
                            f"Ejemplos válidos guardados: {total_validos} "
                            f"(descartados por formato incorrecto: {total_descartados}).")
                yield registrar(resumen), ""
                return

            # NUEVO: rotación automática -- evita temas que ya alcanzaron el límite de
            # repetición, en vez de simplemente elegir al azar entre todos por igual.
            tema_de_esta_tanda, hubo_rotacion, todos_saturados = elegir_tema_con_rotacion(
                temas_lista, registro_temas, perfil
            )
            if todos_saturados:
                # NUEVO: si los temas se autogeneraron al principio, no basta con avisar
                # -- se pide una tanda NUEVA de temas al modelo actual y se añaden a la
                # lista (sin descartar los anteriores), para que la rotación tenga sitio
                # real hacia el que moverse. Si los temas eran escritos a mano, seguimos
                # solo avisando, porque no hay ningún "más" que generar automáticamente.
                if autogenerar_temas:
                    yield registrar(
                        f"   ⚠️ Todos los temas ya alcanzaron {LIMITE_REPETICION_TEMA} repeticiones -- "
                        f"pidiendo temas nuevos a '{modelo}' antes de seguir..."
                    ), ""
                    temas_frescos = generar_temas_automaticos_para_dataset(modelo, perfil, n_temas=15)
                    temas_nuevos_de_verdad = [t for t in temas_frescos if t not in temas_lista]
                    if temas_nuevos_de_verdad:
                        temas_lista = temas_lista + temas_nuevos_de_verdad
                        yield registrar(f"   ✅ {len(temas_nuevos_de_verdad)} temas nuevos añadidos a la rotación."), ""
                        tema_de_esta_tanda, _, todos_saturados = elegir_tema_con_rotacion(temas_lista, registro_temas, perfil)
                    else:
                        yield registrar(f"   ⚠️ No se consiguieron temas nuevos válidos -- se sigue con el menos repetido."), ""
                else:
                    yield registrar(
                        f"   ⚠️ Todos los temas de la lista ya alcanzaron {LIMITE_REPETICION_TEMA} repeticiones -- "
                        f"usando el menos repetido de todos modos. Añade más temas a mano si esto se repite mucho."
                    ), ""
            elif hubo_rotacion:
                yield registrar(f"   🔀 Rotando: algunos temas ya estaban en el límite, elegido entre los disponibles."), ""

            # NUEVO: solo el fragmento de conocimiento relevante al tema real de esta
            # tanda, no el bloque completo -- y la lista de temas ya saturados, para que
            # el modelo los evite explícitamente aunque el tema pedido esté relacionado.
            fragmento = seleccionar_fragmentos_relevantes(tema_de_esta_tanda) if perfil in ("Experto en LLMs", "Generalista / Mixto") else ""
            temas_saturados = [t for t in temas_lista if contador_tema(registro_temas, perfil, t) >= LIMITE_REPETICION_TEMA and t != tema_de_esta_tanda]

            prompt = construir_prompt_dataset(
                tema_de_esta_tanda, n_ejemplos_por_generacion, incluir_thought, instruccion_persona,
                fragmento_conocimiento=fragmento, temas_a_evitar=temas_saturados,
            )

            if limite is not None:
                progress((contador + 1) / limite, desc=f"Tanda {contador + 1}/{limite} — '{modelo}'")
            else:
                progress(0, desc=f"Tanda {contador + 1} — '{modelo}'")

            yield registrar(f"[{contador + 1}] '{modelo}' sobre \"{tema_de_esta_tanda}\"..."), ""

            try:
                texto = ""
                for evento in llamar_ollama_streaming(
                    modelo, prompt, num_tokens=int(num_tokens), temperatura=temperatura
                ):
                    if evento["tipo"] == "progreso":
                        # NUEVO: la actualización en vivo va a la DESCRIPCIÓN de la
                        # barra de progreso, no a una línea nueva del log de texto --
                        # así el cuadro de progreso se queda solo con los hitos
                        # importantes (inicio de tanda, resultado, errores), en vez
                        # de llenarse con una línea nueva cada segundo.
                        fraccion = (contador + 1) / limite if limite is not None else 0
                        progress(fraccion, desc=(
                            f"Tanda {contador + 1} — '{modelo}' — "
                            f"{evento['palabras']} palabras ({evento['segundos']:.0f}s)"
                        ))
                    else:
                        texto = evento["texto"]
            except requests.exceptions.ConnectionError:
                yield registrar("❌ No se pudo conectar con Ollama -- ¿está corriendo?"), ""
                return
            except requests.exceptions.Timeout:
                fallos_consecutivos += 1
                yield registrar(f"⏱️ Tiempo agotado con '{modelo}', se omite esta tanda."), ""
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    yield registrar(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                                     f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar."), ""
                    return
                continue
            except requests.exceptions.HTTPError as e:
                fallos_consecutivos += 1
                yield registrar(f"⚠️ Error de Ollama con '{modelo}': {e}. ¿Está instalado? (ollama list)"), ""
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    yield registrar(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                                     f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar."), ""
                    return
                continue
            except Exception as e:
                fallos_consecutivos += 1
                yield registrar(f"⚠️ Error inesperado con '{modelo}': {e}"), ""
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    yield registrar(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                                     f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar."), ""
                    return
                continue

            if not texto.strip():
                yield registrar("   ⚠️ Generación vacía, se omite."), ""
                continue

            fallos_consecutivos = 0  # una generación con contenido real reinicia el contador
            # --- VALIDACIÓN: mismo parser real de ampliar_dataset_txt_gui.py ---
            bloques_estructura_ok = parsear_txt(texto)

            # NUEVO: filtros de CONTENIDO -- parsear_txt() ya garantiza que la
            # estructura es correcta, pero no que el contenido tenga sentido.
            # Se descartan aquí los bloques con plantilla sin rellenar o con
            # contenido predominantemente en inglés (se pidió español).
            bloques = []
            n_descartados_placeholder = 0
            n_descartados_ingles = 0
            n_descartados_cjk = 0
            for pregunta, thought, respuesta in bloques_estructura_ok:
                if _parece_plantilla_sin_rellenar(pregunta) or _parece_plantilla_sin_rellenar(respuesta):
                    n_descartados_placeholder += 1
                    continue
                # NUEVO (bug real encontrado el 16 de septiembre: varios ejemplos
                # de RoPE tenían el THOUGHT en inglés y la respuesta R: en español
                # -- este filtro solo comprobaba respuesta, nunca thought, así
                # que un THOUGHT entero en inglés pasaba sin ningún aviso).
                if _parece_ingles(f"{thought} {respuesta}"):
                    n_descartados_ingles += 1
                    continue
                if _contiene_caracteres_cjk(pregunta) or _contiene_caracteres_cjk(thought) or _contiene_caracteres_cjk(respuesta):
                    n_descartados_cjk += 1
                    continue
                bloques.append((pregunta, thought, respuesta))

            n_validos = len(bloques)
            # Estimación aproximada de cuántos bloques se pretendían generar,
            # para poder reportar cuántos se "perdieron" por formato incorrecto
            n_descartados_aprox = max(0, n_ejemplos_por_generacion - n_validos)
            # Separado del total anterior: cuántos se perdieron por no superar
            # ni siquiera el parser de ESTRUCTURA (P:/THOUGHT:/R:/---), antes
            # de llegar a los filtros de contenido (plantilla/inglés) -- para
            # el log de calidad por modelo, interesa distinguir "el modelo no
            # sabe seguir el formato" de "el modelo sigue el formato pero el
            # contenido es malo", son problemas distintos.
            n_descartados_formato_roto = max(0, n_ejemplos_por_generacion - len(bloques_estructura_ok))
            total_validos += n_validos
            total_descartados += n_descartados_aprox

            # NUEVO: registrar el resultado de ESTA tanda en el log de
            # calidad por modelo, tanto si fue un éxito como si no -- para
            # que la tasa de éxito comparada entre modelos sea justa (un
            # modelo que falla siempre debe verse mal en el log, no
            # quedar fuera de él por no haber generado nada guardable).
            _registrar_calidad_modelo(
                modelo, categoria, tema_de_esta_tanda,
                # NUEVO: los descartes por chino/japonés/coreano se suman al mismo contador que
                # los de inglés para el CSV (evita tener que migrar el esquema en tres archivos
                # distintos que lo leen) -- conceptualmente ambos son "el modelo no respondió
                # en español", que es lo que esa columna mide de fondo.
                n_validos, n_descartados_placeholder, n_descartados_ingles + n_descartados_cjk, n_descartados_formato_roto,
            )

            if n_descartados_placeholder or n_descartados_ingles or n_descartados_cjk:
                yield registrar(
                    f"   🧹 Filtrados por calidad: {n_descartados_placeholder} plantilla sin rellenar, "
                    f"{n_descartados_ingles} en inglés"
                    + (f", {n_descartados_cjk} con chino/japonés/coreano mezclado" if n_descartados_cjk else "")
                ), ""

            if n_validos == 0:
                yield registrar(f"   ⚠️ 0 bloques válidos extraídos de esta tanda "
                                 f"(el modelo no siguió el formato, o todo se filtró por calidad). Se descarta."), ""
                contador += 1
                continue

            # Reconstruir el .txt SOLO con los bloques válidos, en el formato
            # exacto que espera ampliar_dataset_txt_gui.py
            lineas_salida = []
            for pregunta, thought, respuesta in bloques:
                lineas_salida.append(f"P: {pregunta}")
                if thought:
                    lineas_salida.append(f"THOUGHT:\n{thought}")
                lineas_salida.append(f"R: {respuesta}")
                lineas_salida.append("---")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            nombre_archivo = f"dataset_{contador:04d}_{categoria}_{timestamp}.txt"
            ruta = os.path.join(CARPETA_SALIDA, nombre_archivo)
            with open(ruta, "w", encoding="utf-8") as f:
                f.write("\n".join(lineas_salida))

            yield registrar(f"   ✅ {nombre_archivo} -- {n_validos} ejemplos válidos"
                             + (f", {n_descartados_aprox} descartados" if n_descartados_aprox else "")), ""

            # NUEVO: registrar este tema como "generado una vez más" -- persiste a
            # archivo en cada tanda (no solo al final) para que una interrupción a
            # mitad no pierda el conteo acumulado hasta ese punto.
            incrementar_tema(registro_temas, perfil, tema_de_esta_tanda)
            guardar_registro_temas(registro_temas)

            contador += 1

        indice_modelo += 1

    resumen_final = (
        f"\n✅ Terminado. {contador} tandas generadas.\n"
        f"   Ejemplos válidos totales: {total_validos}\n"
        f"   Descartados por formato incorrecto: {total_descartados}\n"
        f"   Guardados en: {CARPETA_SALIDA}\n"
        f"   Súbelos a ampliar_dataset_txt_gui.py cuando quieras incorporarlos."
    )
    yield registrar(resumen_final), ""


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
def construir_interface():
    with gr.Blocks(title="El Cid v3 - Generador de Dataset SFT (Ollama)", analytics_enabled=False) as demo:
        gr.Markdown("# 📚 Generador de Ejemplos de Ajuste Fino — Ollama")
        gr.Markdown(
            "Genera ejemplos en formato `P:/THOUGHT:/R:/---` (el mismo de "
            "`ampliar_dataset_txt_gui.py`) usando tus modelos locales de Ollama. "
            "Escribe un tema libre; el script elige automáticamente los modelos "
            "más adecuados según de qué trate. Cada tanda se valida con el "
            "parser real antes de guardarse -- los bloques mal formados se descartan."
        )

        with gr.Accordion("❓ ¿Cómo funciona la elección de perfil y modelos?", open=False):
            gr.Markdown(
                """
    Cada **perfil** determina qué "personalidad" tendrán las respuestas generadas, y qué
    modelos locales se usan para escribirlas:

    - **Programador** → instrucciones técnicas y precisas, con código de ejemplo cuando aporte
      claridad. Usa los modelos de código (`deepcoder`, `qwen2.5-coder`).
    - **Escritor** → cuida el lenguaje y la fluidez narrativa. Usa los modelos generalistas
      (`gemma4`, `qwen3`).
    - **Científico** → razonamiento explícito y riguroso, honesto sobre la incertidumbre. Usa
      el modelo de razonamiento (`deepseek-r1`).
    - **Experto en LLMs** → el modelo objetivo aprende a explicar arquitectura de modelos de
      lenguaje (atención, RoPE, SwiGLU, RMSNorm, MoE...), comparar LLMs reales entre sí
      (DeepSeek-R1, Gemma, El Cid v3, con honestidad sobre lo que no es público de modelos
      cerrados como GPT o Claude), y programación de LLMs en PyTorch -- con una base de
      conocimiento técnico real incrustada en el prompt, no inventada. Especializar un modelo
      pequeño en este tipo de contenido, junto con programación en Python, es una combinación
      con sentido para un modelo de 530M como El Cid v3. Usa los modelos de razonamiento.
    - **Personalizado** → escribe tu propia instrucción de personalidad libremente (por
      ejemplo, "historiador naval", "profesor de matemáticas para niños", lo que necesites), y
      elige tú mismo qué categoría de modelos usar para escribirla.
    - **Generalista / Mixto** → combina los tres perfiles fijos anteriores, rotando entre todos sus
      modelos y personalidades. Pensado para cuando el modelo objetivo es lo bastante grande
      como para beneficiarse de más diversidad, en vez de especializarse en uno solo.
    - **Automático (por palabras clave)** → detecta la categoría según el tema que escribas,
      sin aplicar ninguna instrucción de personalidad extra (comportamiento más neutro).

    **¿Por qué especializar en vez de mezclar?** Con un modelo objetivo pequeño, especializarse
    en un solo perfil (por ejemplo, solo Programador) suele dar mejores resultados que
    mezclarlo todo -- la capacidad limitada del modelo se concentra en hacer bien una cosa, en
    vez de repartirse entre varias. Con un modelo objetivo grande, hay más capacidad de sobra
    para absorber diversidad, así que "Generalista / Mixto" tiene más sentido.
    """
            )

        with gr.Accordion("📏 ¿Cuántos ejemplos hacen falta según el tamaño del modelo?", open=False):
            gr.Markdown(
                "Cifras **orientativas**, no una fórmula exacta -- la calidad y diversidad de "
                "los ejemplos importa tanto o más que la cantidad bruta. Sirven como referencia "
                "de a qué escala apuntar según el tamaño del modelo que vayas a entrenar:\n\n"
                + "\n".join(f"- **{tam}**: {rango}" for tam, rango in TAMANOS_ORIENTATIVOS_SFT.items())
                + "\n\nSi tu modelo objetivo es pequeño (como El Cid v3, 530M), prioriza calidad "
                "y un perfil especializado (Programador, Escritor o Científico) antes que "
                "volumen bruto o el modo Generalista/Mixto."
            )

        with gr.Row():
            with gr.Column(scale=3):
                # NUEVO (petición del usuario, 17 de septiembre): reemplaza el
                # textarea enorme de temas por un sistema de carga de archivos .txt
                # y carpeta, más cómodo que pegar listas largas a mano. Los tres
                # métodos se pueden usar juntos -- sus temas se combinan.
                gr.Markdown("### 📂 Fuentes de temas")
                temas_archivos_input = gr.File(
                    label="Sube uno o varios archivos .txt de temas (un tema por línea)",
                    file_types=[".txt"],
                    file_count="multiple",
                )
                # CORREGIDO (17 septiembre, mismo día): antes había que escribir
                # la ruta de la carpeta de bancos de temas a mano, sin ver qué
                # archivos había dentro de verdad. Ahora se listan los .txt
                # reales de bancos_de_temas/ con un desplegable de selección
                # múltiple -- los bancos elegidos se combinan con las otras dos
                # fuentes exactamente igual que antes (archivos subidos y texto
                # escrito a mano), sin cambiar ese comportamiento.
                with gr.Row():
                    temas_bancos_input = gr.Dropdown(
                        label="O elige uno o varios bancos de temas ya preparados (bancos_de_temas/)",
                        choices=opciones_bancos_de_temas(),
                        multiselect=True,
                        scale=4,
                    )
                    btn_actualizar_bancos = gr.Button("🔄", size="sm", scale=0)
                btn_actualizar_bancos.click(
                    lambda: gr.Dropdown(choices=opciones_bancos_de_temas()),
                    outputs=[temas_bancos_input],
                )
                tema_input = gr.Textbox(
                    label="O escribe temas directamente (uno por línea) — opcional si ya subes archivos",
                    placeholder="cómo organizar el tiempo libre\ncómo hablar con un familiar mayor sobre tecnología\n...",
                    lines=4,
                )

            perfil_dropdown = gr.Dropdown(
                label="Perfil del modelo objetivo (y modelos a usar)",
                choices=[
                    "Automático (por palabras clave)",
                    "Programador",
                    "Escritor",
                    "Científico",
                    "Experto en LLMs",
                    "Cotidiano",
                    "Historia y Cultura",
                    "Ciencia Aplicada",
                    "Psicología y Comportamiento",
                    "Personalizado",
                    "Generalista / Mixto",
                ],
                value="Experto en LLMs",
                scale=1,
            )

        with gr.Row():
            instruccion_personalizada_input = gr.Textbox(
                label="Instrucción de personalidad (solo si el perfil es 'Personalizado')",
                placeholder="Ej: Responde como un historiador especializado en historia naval, con precisión de fechas y contexto...",
                scale=2,
            )
            categoria_personalizada_dropdown = gr.Dropdown(
                label="Categoría de modelos a usar (solo si el perfil es 'Personalizado' y no eliges un modelo concreto abajo)",
                choices=["código", "razonamiento", "narrativa"],
                value="narrativa",
                scale=1,
            )
            # NUEVO: modelos extra descargados por el usuario -- se escriben a mano
            # (uno por línea) y se añaden automáticamente al dropdown de modelo concreto.
            # Útil cuando se descarga un modelo nuevo con 'ollama pull' y no aparece
            # todavía en la lista predefinida.
            modelos_extra_input = gr.Textbox(
                label="➕ Modelos extra instalados (uno por línea, se añaden al selector de abajo)",
                placeholder="llama3.2:3b\nphi4:latest\nmistral:7b-instruct\n...",
                lines=3,
                scale=1,
            )

            def actualizar_modelos(modelos_extra_texto):
                modelos_base = ["(usar categoría de arriba)"] + sorted({
                    m for datos_cat in CATEGORIAS.values() for m in datos_cat["modelos"]
                })
                extras = [m.strip() for m in (modelos_extra_texto or "").splitlines() if m.strip()]
                todos = modelos_base + [m for m in extras if m not in modelos_base]
                return gr.Dropdown(choices=todos)

            # NUEVO: permite elegir un modelo CONCRETO en vez de toda una
            # categoría -- útil cuando quieres usar exactamente un modelo (por
            # ejemplo, uno recién descargado) sin que rote entre varios. Con
            # "(usar categoría de arriba)" seleccionado (el valor por defecto),
            # el comportamiento es el de siempre: todos los modelos de la
            # categoría elegida.
            modelo_especifico_dropdown = gr.Dropdown(
                label="O elige un modelo CONCRETO (opcional, anula la categoría de arriba)",
                choices=["(usar categoría de arriba)"] + sorted({
                    m for datos_cat in CATEGORIAS.values() for m in datos_cat["modelos"]
                }),
                value="(usar categoría de arriba)",
                scale=2,
            )
            modelos_extra_input.change(
                fn=actualizar_modelos,
                inputs=[modelos_extra_input],
                outputs=[modelo_especifico_dropdown],
            )

        autogenerar_checkbox = gr.Checkbox(
            value=False,
            label="🎲 Autogenerar temas con IA según el perfil elegido (en vez de usar los temas escritos arriba)",
        )
        gr.Markdown(
            "Con esto marcado, el propio modelo local inventa temas nuevos ajustados al perfil "
            "seleccionado en cada tanda -- útil para no quedarte encajado con los mismos temas "
            "de siempre, sobre todo al generar miles de ejemplos. Si la autogeneración fallara, "
            "cae de vuelta a los temas escritos arriba (si los hay)."
        )

        with gr.Row():
            n_ejemplos_slider = gr.Slider(1, 10, value=3, step=1, label="Ejemplos por tanda de generación")
            thought_checkbox = gr.Checkbox(
                value=False,
                label="Incluir razonamiento (THOUGHT) — desactivado: modelos de 530M no se benefician del chain-of-thought"
            )

        with gr.Row():
            tokens_slider = gr.Slider(200, 4000, value=1500, step=100, label="Tokens por tanda")
            temp_slider = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperatura")
            limite_input = gr.Number(value=20, label="Límite de tandas (0 = sin límite)")
            por_modelo_slider = gr.Slider(
                1, 20, value=5, step=1,
                label="Tandas seguidas por modelo antes de cambiar (solo un modelo cabe en memoria a la vez)"
            )

        with gr.Row():
            btn_iniciar = gr.Button("▶️ Iniciar / Reanudar Generación", variant="primary")
            btn_pausar = gr.Button("⏸️ Pausar (termina la tanda en curso primero)", variant="stop")

        out_pausa = gr.Textbox(label="Estado de la pausa")
        out_log = gr.Textbox(label="Progreso", lines=18)

        btn_iniciar.click(
            generar_dataset_gui,
            inputs=[
                tema_input, temas_archivos_input, temas_bancos_input,
                perfil_dropdown, instruccion_personalizada_input, categoria_personalizada_dropdown,
                n_ejemplos_slider, thought_checkbox,
                tokens_slider, temp_slider, limite_input, por_modelo_slider,
                autogenerar_checkbox, modelo_especifico_dropdown,
            ],
            outputs=[out_log, out_pausa],
        )
        btn_pausar.click(solicitar_pausa, outputs=out_pausa)


    return demo


if __name__ == "__main__":
    demo = construir_interface()
    demo.queue().launch()
