"""
generar_corpus_ollama.py

Genera "libros" de texto original usando tus modelos locales de Ollama,
rotando entre varios modelos y temas distintos para maximizar diversidad
(evita el problema de "todo suena parecido" de usar un solo modelo con
un solo estilo de forma repetida). Cada generación se guarda como un
.txt independiente en carpetas_datos/libros_nuevos, listo para procesar
con entrenar_gui.py -- que ya se encarga de la deduplicación y la
escritura segura al corpus, sin necesidad de duplicar esa lógica aquí.

IMPORTANTE sobre el volumen realista: generar texto es mucho más lento
que descargarlo (ver conversación) -- esto NO es una fuente de volumen
rápido, es un complemento de contenido original que se acumula poco a
poco si lo dejas corriendo de fondo durante días o semanas.

Requiere: pip install requests --break-system-packages
Y que Ollama esté corriendo (normalmente ya lo está si tienes la app
abierta; si no, 'ollama serve' en otra terminal).

CONFIGURA tus modelos y temas en las listas de abajo antes de lanzarlo.

Uso:
    python3 generar_corpus_ollama.py                  # corre indefinidamente
    python3 generar_corpus_ollama.py --limite 50       # se detiene tras 50 generaciones
"""
import argparse
import json
import os
import random
import time
import unicodedata
from datetime import datetime

import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_SALIDA = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open")
os.makedirs(CARPETA_SALIDA, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"

# ==============================================================================
# CONFIGURACIÓN -- edita esto con tus propios modelos y temas antes de lanzarlo
#
# Organizado por CATEGORÍAS: cada modelo se empareja solo con temas y estilos
# de SU MISMA categoría, para no pedirle a un modelo de código que escriba
# una novela de piratas, ni a uno narrativo que explique un algoritmo.
# ==============================================================================
CATEGORIAS = {
    "código": {
        "modelos": ["deepcoder:14b", "qwen2.5-coder:14b"],
        "temas": [
            # Banco 1 -- Fundamentos
            "estructuras de datos y algoritmos en Python, con ejemplos",
            "buenas prácticas de programación orientada a objetos",
            "programación funcional y sus ventajas frente a la imperativa",
            "manejo de excepciones y errores de forma robusta",
            "tipado estático frente a dinámico, ventajas e inconvenientes",
            "recursividad y cuándo conviene usarla",
            # Banco 2 -- Desarrollo web y APIs
            "diseño de una API REST bien estructurada",
            "autenticación y autorización en aplicaciones web",
            "bases de datos relacionales frente a NoSQL",
            "caché y su papel en el rendimiento de aplicaciones",
            "websockets y comunicación en tiempo real",
            "diseño de esquemas de bases de datos",
            # Banco 3 -- Sistemas y arquitectura
            "el diseño de una arquitectura de software distribuida",
            "microservicios frente a arquitecturas monolíticas",
            "contenedores y orquestación con Docker y Kubernetes",
            "patrones de diseño de software más usados",
            "balanceo de carga y escalabilidad horizontal",
            "sistemas de colas de mensajes",
            # Banco 4 -- Calidad y mantenimiento
            "cómo depurar errores comunes en programas concurrentes",
            "testing automatizado: unitario, integración y end-to-end",
            "refactorización de código heredado",
            "control de versiones con Git y buenas prácticas de commits",
            "integración continua y despliegue continuo (CI/CD)",
            "revisión de código y buenas prácticas de equipo",
            # Banco 5 -- Rendimiento y seguridad
            "optimización de rendimiento en aplicaciones Python",
            "seguridad informática básica para desarrolladores",
            "gestión de memoria y recolección de basura",
            "concurrencia y paralelismo: hilos, procesos, async/await",
            "criptografía aplicada en el desarrollo de software",
            "análisis de complejidad algorítmica (notación Big-O)",
        ],
        "estilos": [
            "en formato de manual técnico, con ejemplos concretos paso a paso",
            "en formato de artículo explicativo detallado, con subtítulos",
        ],
    },
    "razonamiento": {
        "modelos": ["deepseek-r1:14b", "phi4-reasoning:14b"],
        "temas": [
            # Banco 1 -- Matemáticas fundamentales
            "un problema de lógica resuelto paso a paso con su razonamiento completo",
            "el análisis matemático de un problema de optimización",
            "resolución de ecuaciones diferenciales aplicadas a la física",
            "probabilidad y estadística aplicada a la toma de decisiones",
            "teoría de números y sus aplicaciones prácticas",
            "álgebra lineal y transformaciones geométricas",
            # Banco 2 -- Ciencia y demostración
            "una demostración explicada de un concepto científico complejo",
            "el método científico aplicado a un experimento concreto",
            "las leyes de la termodinámica explicadas con ejemplos",
            "mecánica cuántica básica, explicada con analogías",
            "razonamiento causal frente a correlación en ciencia",
            "el análisis de un problema de física clásica paso a paso",
            # Banco 3 -- Lógica y filosofía
            "falacias lógicas comunes y cómo identificarlas",
            "teoría de juegos aplicada a decisiones estratégicas",
            "lógica proposicional y tablas de verdad",
            "paradojas filosóficas y su resolución razonada",
            "el problema de la inducción explicado",
            "silogismos y razonamiento deductivo",
            # Banco 4 -- Optimización y algoritmos matemáticos
            "programación lineal y optimización de recursos",
            "teoría de grafos aplicada a problemas reales",
            "algoritmos de búsqueda y su análisis matemático",
            "criptografía matemática y números primos",
            "geometría computacional aplicada",
            "teoría de la información y entropía",
            # Banco 5 -- Aplicaciones prácticas
            "análisis financiero cuantitativo paso a paso",
            "estadística bayesiana aplicada a un caso concreto",
            "modelos matemáticos de fenómenos naturales",
            "razonamiento espacial y problemas de geometría",
            "teoría del caos y sistemas dinámicos",
            "lógica difusa y sus aplicaciones prácticas",
        ],
        "estilos": [
            "en formato de artículo explicativo detallado, con subtítulos",
            "en formato de manual técnico, con ejemplos concretos paso a paso",
        ],
    },
    "narrativa": {
        "modelos": ["gemma4:12b", "gemma4", "qwen3:14b-q4_K_M"],
        "temas": [
            # Banco 1 -- Aventura y fantasía
            "una aventura de piratas en el Caribe del siglo XVIII",
            "un reino de fantasía con dragones y magia antigua",
            "un viaje de exploración por tierras desconocidas",
            "una búsqueda épica en un mundo de fantasía medieval",
            "una historia de supervivencia en una isla desierta",
            "un relato de ciencia ficción sobre exploración espacial",
            # Banco 2 -- Misterio y drama
            "una historia de misterio ambientada en un pueblo costero",
            "un relato policiaco con una investigación compleja",
            "un drama familiar ambientado en distintas generaciones",
            "una historia de intriga política en una corte histórica ficticia",
            "un relato de suspense psicológico",
            "una historia de juicio con giros inesperados",
            # Banco 3 -- Historia y cultura
            "un episodio histórico relevante narrado con detalle",
            "la vida cotidiana en una civilización antigua",
            "una biografía novelada de un personaje histórico ficticio",
            "las tradiciones culturales de una región concreta",
            "el impacto de un descubrimiento científico en su época",
            "la historia de una ciudad a través de los siglos",
            # Banco 4 -- Ciencia y naturaleza (divulgación)
            "la explicación divulgativa de un fenómeno natural",
            "un relato sobre la vida de una especie animal concreta",
            "la exploración de un ecosistema poco conocido",
            "el ciclo de vida de una estrella, explicado de forma narrativa",
            "un viaje divulgativo por el cuerpo humano",
            "el cambio climático explicado de forma accesible",
            # Banco 5 -- Reflexión y sociedad
            "una reflexión filosófica sobre el paso del tiempo",
            "un ensayo narrativo sobre la naturaleza humana",
            "una historia de superación personal",
            "una reflexión sobre el impacto de la tecnología en la sociedad",
            "una historia intergeneracional sobre tradición y cambio",
            "un relato costumbrista de la vida en un pueblo pequeño",
        ],
        "estilos": [
            "en formato de novela, con diálogo y descripción narrativa",
            "en formato de cuento corto con un giro final",
        ],
    },
}

TAMANO_BANCO_TEMAS = 6  # cuantos temas seguidos forman un "banco" antes de rotar
MAX_FALLOS_CONSECUTIVOS = 5  # tras esta cantidad de fallos seguidos, se detiene en vez de reintentar para siempre

TOKENS_POR_GENERACION = 1500  # longitud aproximada de cada "libro" generado en el modo de una sola llamada
TIMEOUT_SEGUNDOS = 180  # margen generoso -- generar es lento, no hay prisa
TEMPERATURA = 0.85  # más alta = más variedad entre generaciones

# NUEVO: modo de generación POR SECCIONES -- en vez de una única llamada a
# Ollama con un tope de tokens fijo (que es exactamente el techo real de
# longitud de cada "libro" generado hasta ahora), se pide primero un índice
# de secciones y luego se genera cada sección por separado, concatenando el
# resultado. Da libros más largos de forma fiable, y además más coherentes
# que simplemente subir el tope de tokens de una sola llamada -- pedirle a
# un modelo local que mantenga hilo y no se repita durante miles de tokens
# seguidos en una sola pasada es mucho más propenso a divagar o repetirse
# que dejarle desarrollar una sección concreta y acotada cada vez.
N_SECCIONES_POR_DEFECTO = 5
TOKENS_POR_SECCION_POR_DEFECTO = 900


def _normalizar_nombre(texto):
    """ Convierte un texto libre en algo seguro para nombre de archivo. """
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = texto.lower().replace(" ", "_")
    return "".join(c for c in texto if c.isalnum() or c == "_")[:40]


def llamar_ollama_streaming(modelo, prompt, num_tokens=TOKENS_POR_GENERACION,
                             temperatura=TEMPERATURA, timeout_segundos=TIMEOUT_SEGUNDOS):
    """
    Función de bajo nivel: envía UN prompt cualquiera a Ollama en modo
    streaming y va produciendo (yield) actualizaciones de progreso a
    medida que llegan tokens nuevos, en vez de bloquear en silencio hasta
    el final.

    Separada de generar_texto_streaming() para que otros scripts (como
    generar_dataset_ollama_gui.py) puedan reutilizar exactamente esta
    misma mecánica de streaming con SU PROPIO prompt (por ejemplo, en
    formato P:/THOUGHT:/R:/---), sin duplicar la lógica de conexión.

    Produce diccionarios de dos tipos:
      {"tipo": "progreso", "palabras": N, "segundos": S, "texto_parcial": "..."}
      {"tipo": "completo", "texto": "...", "tokens_generados": N,
       "duracion_total": S, "tokens_por_seg": V}
    El último siempre es "completo".
    """
    respuesta = requests.post(
        OLLAMA_URL,
        json={
            "model": modelo,
            "prompt": prompt,
            "stream": True,
            "options": {"num_predict": num_tokens, "temperature": temperatura},
        },
        timeout=timeout_segundos,
        stream=True,
    )
    respuesta.raise_for_status()

    texto_acumulado = ""
    t0 = time.time()
    ultimo_reporte = t0

    for linea in respuesta.iter_lines():
        if not linea:
            continue
        chunk = json.loads(linea)
        texto_acumulado += chunk.get("response", "")

        ahora = time.time()
        # Reportar como mucho una vez por segundo -- suficiente para ver
        # progreso real sin saturar la interfaz con demasiadas actualizaciones
        if ahora - ultimo_reporte >= 1.0:
            yield {
                "tipo": "progreso",
                "palabras": len(texto_acumulado.split()),
                "segundos": ahora - t0,
                "texto_parcial": texto_acumulado,
            }
            ultimo_reporte = ahora

        if chunk.get("done"):
            eval_count = chunk.get("eval_count", 0)
            eval_duration_ns = chunk.get("eval_duration", 0)
            tokens_por_seg = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns else 0.0
            yield {
                "tipo": "completo",
                "texto": texto_acumulado,
                "tokens_generados": eval_count,
                "duracion_total": time.time() - t0,
                "tokens_por_seg": tokens_por_seg,
            }
            return


def generar_texto_streaming(modelo, tema, estilo, num_tokens=TOKENS_POR_GENERACION,
                             temperatura=TEMPERATURA, timeout_segundos=TIMEOUT_SEGUNDOS):
    """
    Construye el prompt de "texto original sobre un tema, en un estilo
    concreto" y delega en llamar_ollama_streaming() para la mecánica real
    de conexión y streaming.
    """
    prompt = (
        f"Escribe un texto original y extenso sobre: {tema}. "
        f"Hazlo {estilo}. Escribe en español, con calidad real, "
        f"sin repetirte, desarrollando el contenido en profundidad "
        f"a lo largo de varios párrafos."
    )
    yield from llamar_ollama_streaming(modelo, prompt, num_tokens, temperatura, timeout_segundos)


def generar_texto(modelo, tema, estilo, num_tokens=TOKENS_POR_GENERACION,
                   temperatura=TEMPERATURA, timeout_segundos=TIMEOUT_SEGUNDOS):
    """
    Versión simple (sin progreso intermedio) para quien solo quiera el
    texto final -- por debajo, usa el mismo streaming, solo que descarta
    las actualizaciones de progreso y devuelve directamente el resultado.
    """
    for evento in generar_texto_streaming(modelo, tema, estilo, num_tokens, temperatura, timeout_segundos):
        if evento["tipo"] == "completo":
            return evento["texto"]
    return ""


def _generar_indice_secciones(modelo, tema, n_secciones, temperatura, timeout_segundos):
    """
    Pide un índice de N secciones para un tema, con la misma validación
    real que generar_temas_automaticos_para_dataset() en
    generar_dataset_ollama_gui.py (longitud razonable, no parece
    metacomentario del modelo pensando en voz alta) -- mismo tipo de fallo
    que se encontró y corrigió ahí, así que se aplica la misma defensa
    aquí desde el principio, en vez de esperar a que vuelva a pasar.
    """
    prompt = (
        f"Genera un índice de exactamente {n_secciones} secciones para un texto extenso "
        f"sobre: {tema}. Cada sección debe ser un título corto y descriptivo (3-8 palabras), "
        f"sin numeración ni viñetas ni explicaciones adicionales, uno por línea. "
        f"Las secciones deben cubrir aspectos DISTINTOS del tema, sin solaparse entre sí."
    )
    try:
        texto = ""
        for evento in llamar_ollama_streaming(modelo, prompt, num_tokens=300, temperatura=temperatura, timeout_segundos=timeout_segundos):
            if evento["tipo"] == "completo":
                texto = evento["texto"]
    except Exception:
        return []

    MAX_PALABRAS_TITULO = 12
    secciones = []
    for linea in texto.splitlines():
        linea = linea.strip(" \t-*•0123456789.).")
        linea = linea.strip()
        if not linea:
            continue
        n_palabras = len(linea.split())
        if n_palabras == 0 or n_palabras > MAX_PALABRAS_TITULO:
            continue
        secciones.append(linea)

    return secciones[:n_secciones]


def generar_libro_por_secciones_streaming(modelo, tema, estilo, n_secciones=N_SECCIONES_POR_DEFECTO,
                                            tokens_por_seccion=TOKENS_POR_SECCION_POR_DEFECTO,
                                            temperatura=TEMPERATURA, timeout_segundos=TIMEOUT_SEGUNDOS):
    """
    Genera un "libro" mucho más largo que generar_texto_streaming(),
    dividiendo el trabajo en secciones en vez de una única llamada con un
    tope de tokens fijo:

      1. Se pide un índice de N secciones sobre el tema.
      2. Se genera cada sección por separado, informando al modelo de
         qué otras secciones existen (para que no repita contenido que
         le toca a otra), y concatenando el resultado con un encabezado
         por sección.

    Si el índice falla o sale demasiado corto (menos de 2 secciones
    válidas tras la validación), se cae de vuelta a una única sección
    con el tema completo -- nunca se bloquea la generación por esto.

    Produce los mismos dos tipos de evento que llamar_ollama_streaming(),
    para que el código que ya consume ese streaming (la GUI, el CLI) no
    tenga que tratarlo de forma distinta:
      {"tipo": "progreso", "palabras": N, "segundos": S, "texto_parcial": "..."}
      {"tipo": "completo", "texto": "...", "tokens_generados": N,
       "duracion_total": S, "tokens_por_seg": V}
    """
    t0 = time.time()
    yield {"tipo": "progreso", "palabras": 0, "segundos": 0.0, "texto_parcial": ""}

    secciones = _generar_indice_secciones(modelo, tema, n_secciones, temperatura, timeout_segundos)
    if len(secciones) < 2:
        # Índice fallido o demasiado corto -- una sola sección con el tema
        # completo, en vez de bloquear la generación por esto.
        secciones = [tema]

    lista_secciones_texto = ", ".join(secciones)
    partes_texto = []
    tokens_generados_total = 0
    palabras_acumuladas = 0

    for i, titulo_seccion in enumerate(secciones):
        prompt = (
            f"Estás escribiendo un texto extenso sobre \"{tema}\", dividido en varias "
            f"secciones: {lista_secciones_texto}. Escribe SOLO el contenido de la sección "
            f"\"{titulo_seccion}\" -- no repitas contenido que corresponde a las otras "
            f"secciones listadas, ni escribas un título ni una introducción general al "
            f"tema completo, solo el desarrollo de esta sección concreta. "
            f"Hazlo {estilo}. Escribe en español, con calidad real, desarrollando el "
            f"contenido en profundidad a lo largo de varios párrafos."
        )
        try:
            texto_seccion = ""
            for evento in llamar_ollama_streaming(modelo, prompt, num_tokens=tokens_por_seccion,
                                                    temperatura=temperatura, timeout_segundos=timeout_segundos):
                if evento["tipo"] == "progreso":
                    palabras_acumuladas_seccion = evento["palabras"]
                    yield {
                        "tipo": "progreso",
                        "palabras": palabras_acumuladas + palabras_acumuladas_seccion,
                        "segundos": time.time() - t0,
                        "texto_parcial": f"[Sección {i+1}/{len(secciones)}: {titulo_seccion}] " + evento["texto_parcial"],
                    }
                else:  # "completo"
                    texto_seccion = evento["texto"].strip()
                    tokens_generados_total += evento["tokens_generados"]
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            # Una sección que falla no debe tirar todo el libro -- se anota
            # y se sigue con las demás secciones, mejor un libro con una
            # sección de menos que perder todo el trabajo ya generado.
            texto_seccion = ""

        if texto_seccion:
            partes_texto.append(f"## {titulo_seccion}\n\n{texto_seccion}")
            palabras_acumuladas += len(texto_seccion.split())

    texto_final = "\n\n".join(partes_texto)
    duracion_total = time.time() - t0
    velocidad = tokens_generados_total / duracion_total if duracion_total > 0 else 0.0

    yield {
        "tipo": "completo",
        "texto": texto_final,
        "tokens_generados": tokens_generados_total,
        "duracion_total": duracion_total,
        "tokens_por_seg": velocidad,
        "n_secciones_reales": len(partes_texto),
    }


def _dividir_en_bancos(lista_temas, tamano_banco=TAMANO_BANCO_TEMAS):
    """
    Divide una lista de temas en bancos consecutivos de tamaño fijo.
    Cada vez que se completa una vuelta entera por todas las sesiones
    (todos los modelos de todas las categorías activas), se avanza al
    siguiente banco -- da variedad automática sin tocar nada a mano.
    """
    if not lista_temas:
        return [[]]
    return [lista_temas[i:i + tamano_banco] for i in range(0, len(lista_temas), tamano_banco)]


def main():
    parser = argparse.ArgumentParser(description="Genera corpus original con modelos locales de Ollama.")
    parser.add_argument(
        "--limite", type=int, default=None,
        help="Detener tras N generaciones (por defecto: sin límite, corre indefinidamente)"
    )
    parser.add_argument(
        "--generaciones-por-modelo", type=int, default=5,
        help="Generaciones seguidas con el mismo modelo antes de cambiar al siguiente "
             "(importante en máquinas donde solo cabe un modelo grande en memoria a la vez)"
    )
    parser.add_argument(
        "--por-secciones", action="store_true",
        help="Generar cada libro por secciones (índice + una llamada por sección) en vez de "
             "una sola llamada con tope de tokens fijo -- libros más largos y coherentes, más lento."
    )
    parser.add_argument(
        "--n-secciones", type=int, default=N_SECCIONES_POR_DEFECTO,
        help=f"Nº de secciones por libro si --por-secciones está activado (por defecto: {N_SECCIONES_POR_DEFECTO})"
    )
    parser.add_argument(
        "--tokens-por-seccion", type=int, default=TOKENS_POR_SECCION_POR_DEFECTO,
        help=f"Tokens por sección si --por-secciones está activado (por defecto: {TOKENS_POR_SECCION_POR_DEFECTO})"
    )
    args = parser.parse_args()

    categorias_validas = {
        nombre: datos for nombre, datos in CATEGORIAS.items()
        if datos["modelos"] and datos["temas"]
    }
    if not categorias_validas:
        print("❌ No hay ninguna categoría con modelos Y temas configurados. Revisa CATEGORIAS.")
        return

    # Una "sesión" = un modelo concreto, con los temas/estilos de SU
    # categoría. El orden de sesiones se baraja UNA vez al principio, no
    # en cada generación -- así cada modelo se usa varias veces seguidas
    # antes de que Ollama tenga que cargar el siguiente modelo distinto en
    # memoria (importante si solo cabe un modelo grande a la vez).
    sesiones = []
    for nombre_categoria, datos_categoria in categorias_validas.items():
        for modelo in datos_categoria["modelos"]:
            sesiones.append((modelo, nombre_categoria, datos_categoria))
    random.shuffle(sesiones)

    bancos_por_categoria = {
        nombre: _dividir_en_bancos(datos["temas"])
        for nombre, datos in categorias_validas.items()
    }
    generaciones_por_modelo = max(1, args.generaciones_por_modelo)

    print(f"Categorías activas: {list(categorias_validas.keys())}")
    print(f"Guardando en: {CARPETA_SALIDA}")
    print(f"Generaciones seguidas por modelo antes de cambiar: {generaciones_por_modelo}")
    print(f"Límite: {'sin límite (Ctrl+C para parar)' if args.limite is None else args.limite}\n")

    contador = 0
    fallos_consecutivos = 0
    indice_sesion = 0
    ciclo_anterior = -1

    try:
        while args.limite is None or contador < args.limite:
            ciclo_actual = indice_sesion // len(sesiones)
            if ciclo_actual != ciclo_anterior:
                if ciclo_anterior >= 0:
                    print("\n🔀 Vuelta completa por todos los modelos terminada -- "
                          "rotando al siguiente banco de temas en cada categoría.")
                ciclo_anterior = ciclo_actual

            modelo, nombre_categoria, datos_categoria = sesiones[indice_sesion % len(sesiones)]
            estilos_categoria = datos_categoria["estilos"] or ["de forma clara y desarrollada"]
            bancos_categoria = bancos_por_categoria[nombre_categoria]
            banco_activo = bancos_categoria[ciclo_actual % len(bancos_categoria)]

            print(f"\n🔄 Modelo '{modelo}' ({nombre_categoria}) -- {generaciones_por_modelo} "
                  f"generaciones seguidas [banco {ciclo_actual % len(bancos_categoria) + 1}/{len(bancos_categoria)}]...")

            for _ in range(generaciones_por_modelo):
                if args.limite is not None and contador >= args.limite:
                    break

                tema = random.choice(banco_activo)
                estilo = random.choice(estilos_categoria)

                print(f"[{contador + 1}] ({nombre_categoria}) Generando con '{modelo}' sobre '{tema}' ({estilo})...")

                try:
                    texto = ""
                    n_secciones_reales = None
                    if args.por_secciones:
                        generador_eventos = generar_libro_por_secciones_streaming(
                            modelo, tema, estilo, n_secciones=args.n_secciones,
                            tokens_por_seccion=args.tokens_por_seccion,
                        )
                    else:
                        generador_eventos = generar_texto_streaming(modelo, tema, estilo)
                    for evento in generador_eventos:
                        if evento["tipo"] == "progreso":
                            print(f"   ... {evento['palabras']} palabras "
                                  f"({evento['segundos']:.0f}s transcurridos)")
                        else:  # "completo"
                            texto = evento["texto"]
                            duracion = evento["duracion_total"]
                            velocidad = evento["tokens_por_seg"]
                            n_secciones_reales = evento.get("n_secciones_reales")
                except requests.exceptions.ConnectionError:
                    print("❌ No se pudo conectar con Ollama -- ¿está corriendo? (prueba 'ollama serve' en otra terminal)")
                    return
                except requests.exceptions.Timeout:
                    fallos_consecutivos += 1
                    print(f"⏱️  Tiempo agotado ({TIMEOUT_SEGUNDOS}s) con '{modelo}', se omite esta generación.")
                    if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                        print(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                              f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar.")
                        return
                    continue
                except requests.exceptions.HTTPError as e:
                    fallos_consecutivos += 1
                    print(f"⚠️ Error de Ollama con '{modelo}': {e}. "
                          f"¿Está el modelo instalado? Comprueba con 'ollama list'.")
                    if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                        print(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                              f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar.")
                        return
                    continue
                except Exception as e:
                    fallos_consecutivos += 1
                    print(f"⚠️ Error inesperado generando con '{modelo}': {e}")
                    if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                        print(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                              f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar.")
                        return
                    continue

                if not texto.strip():
                    print("   ⚠️ Generación vacía, se omite.")
                    continue

                fallos_consecutivos = 0  # una generación con contenido real reinicia el contador

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                nombre_archivo = (
                    f"generado_{contador:04d}_{_normalizar_nombre(nombre_categoria)}_"
                    f"{_normalizar_nombre(modelo)}_{timestamp}.txt"
                )
                ruta_salida = os.path.join(CARPETA_SALIDA, nombre_archivo)

                with open(ruta_salida, "w", encoding="utf-8") as f:
                    f.write(texto)

                n_palabras = len(texto.split())
                info_secciones = f", {n_secciones_reales} secciones" if n_secciones_reales else ""
                print(f"   ✅ Guardado: {nombre_archivo} (~{n_palabras} palabras{info_secciones}, "
                      f"{duracion:.1f}s, ~{velocidad:.1f} tokens/seg)")

                contador += 1

            indice_sesion += 1
    except KeyboardInterrupt:
        print(f"\n⏹️  Interrumpido. {contador} textos generados hasta ahora -- todos guardados, nada se pierde.")
        return

    print(f"\n✅ Terminado. {contador} textos generados en total.")
    print(f"   Ahora puedes procesarlos con entrenar_gui.py (pestaña 'Procesar Libros').")


if __name__ == "__main__":
    main()
