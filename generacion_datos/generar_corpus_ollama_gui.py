"""
generar_corpus_ollama_gui.py

Interfaz grafica (Gradio) para generar corpus original con tus modelos
locales de Ollama, organizados por CATEGORIA: cada modelo se empareja
solo con temas y estilos de su misma categoria (codigo, razonamiento,
narrativa), para que un modelo de codigo nunca reciba el encargo de
escribir una novela, ni uno narrativo tenga que explicar un algoritmo.

Reutiliza generar_texto() y _normalizar_nombre() de
generar_corpus_ollama.py -- misma logica de generacion, sin duplicarla.

Guarda cada texto en carpetas_datos/corpus_open (NO en libros_nuevos):
al ser contenido generado por ti, no descargado de fuentes con licencias
mixtas, se mantiene en su propia carpeta separada -- tu decides despues
si lo incorporas al corpus de entrenamiento principal o lo conservas
aparte como un corpus propio, potencialmente publicable.

Pausa segura: al pulsar "Pausar", la generacion EN CURSO siempre termina
completa antes de detenerse -- la bandera de pausa solo se comprueba
ANTES de empezar una generacion nueva, nunca a mitad de una.

Requiere: pip install requests gradio --break-system-packages
Y que Ollama este corriendo.

Uso:
    python3 generar_corpus_ollama_gui.py
"""
import os
import random
import time
from datetime import datetime

import gradio as gr
import requests

from generar_corpus_ollama import generar_texto_streaming, generar_libro_por_secciones_streaming, llamar_ollama_streaming, _normalizar_nombre

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_SALIDA = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open")
os.makedirs(CARPETA_SALIDA, exist_ok=True)

# ==============================================================================
# VALORES POR DEFECTO -- cada categoría empareja sus propios modelos con
# sus propios temas y estilos, para mantener coherencia (un modelo de
# código nunca recibe un tema de fantasía, y viceversa).
# ==============================================================================
DEFECTOS = {
    "código": {
        "modelos": "deepcoder:14b\nqwen2.5-coder:14b",
        "temas": (
            # Banco 1 -- Fundamentos
            "estructuras de datos y algoritmos en Python, con ejemplos\n"
            "buenas prácticas de programación orientada a objetos\n"
            "programación funcional y sus ventajas frente a la imperativa\n"
            "manejo de excepciones y errores de forma robusta\n"
            "tipado estático frente a dinámico, ventajas e inconvenientes\n"
            "recursividad y cuándo conviene usarla\n"
            # Banco 2 -- Desarrollo web y APIs
            "diseño de una API REST bien estructurada\n"
            "autenticación y autorización en aplicaciones web\n"
            "bases de datos relacionales frente a NoSQL\n"
            "caché y su papel en el rendimiento de aplicaciones\n"
            "websockets y comunicación en tiempo real\n"
            "diseño de esquemas de bases de datos\n"
            # Banco 3 -- Sistemas y arquitectura
            "el diseño de una arquitectura de software distribuida\n"
            "microservicios frente a arquitecturas monolíticas\n"
            "contenedores y orquestación con Docker y Kubernetes\n"
            "patrones de diseño de software más usados\n"
            "balanceo de carga y escalabilidad horizontal\n"
            "sistemas de colas de mensajes\n"
            # Banco 4 -- Calidad y mantenimiento
            "cómo depurar errores comunes en programas concurrentes\n"
            "testing automatizado: unitario, integración y end-to-end\n"
            "refactorización de código heredado\n"
            "control de versiones con Git y buenas prácticas de commits\n"
            "integración continua y despliegue continuo (CI/CD)\n"
            "revisión de código y buenas prácticas de equipo\n"
            # Banco 5 -- Rendimiento y seguridad
            "optimización de rendimiento en aplicaciones Python\n"
            "seguridad informática básica para desarrolladores\n"
            "gestión de memoria y recolección de basura\n"
            "concurrencia y paralelismo: hilos, procesos, async/await\n"
            "criptografía aplicada en el desarrollo de software\n"
            "análisis de complejidad algorítmica (notación Big-O)"
        ),
        "estilos": (
            "en formato de manual técnico, con ejemplos concretos paso a paso\n"
            "en formato de artículo explicativo detallado, con subtítulos"
        ),
    },
    "razonamiento": {
        "modelos": "deepseek-r1:14b",
        "temas": (
            # Banco 1 -- Matemáticas fundamentales
            "un problema de lógica resuelto paso a paso con su razonamiento completo\n"
            "el análisis matemático de un problema de optimización\n"
            "resolución de ecuaciones diferenciales aplicadas a la física\n"
            "probabilidad y estadística aplicada a la toma de decisiones\n"
            "teoría de números y sus aplicaciones prácticas\n"
            "álgebra lineal y transformaciones geométricas\n"
            # Banco 2 -- Ciencia y demostración
            "una demostración explicada de un concepto científico complejo\n"
            "el método científico aplicado a un experimento concreto\n"
            "las leyes de la termodinámica explicadas con ejemplos\n"
            "mecánica cuántica básica, explicada con analogías\n"
            "razonamiento causal frente a correlación en ciencia\n"
            "el análisis de un problema de física clásica paso a paso\n"
            # Banco 3 -- Lógica y filosofía
            "falacias lógicas comunes y cómo identificarlas\n"
            "teoría de juegos aplicada a decisiones estratégicas\n"
            "lógica proposicional y tablas de verdad\n"
            "paradojas filosóficas y su resolución razonada\n"
            "el problema de la inducción explicado\n"
            "silogismos y razonamiento deductivo\n"
            # Banco 4 -- Optimización y algoritmos matemáticos
            "programación lineal y optimización de recursos\n"
            "teoría de grafos aplicada a problemas reales\n"
            "algoritmos de búsqueda y su análisis matemático\n"
            "criptografía matemática y números primos\n"
            "geometría computacional aplicada\n"
            "teoría de la información y entropía\n"
            # Banco 5 -- Aplicaciones prácticas
            "análisis financiero cuantitativo paso a paso\n"
            "estadística bayesiana aplicada a un caso concreto\n"
            "modelos matemáticos de fenómenos naturales\n"
            "razonamiento espacial y problemas de geometría\n"
            "teoría del caos y sistemas dinámicos\n"
            "lógica difusa y sus aplicaciones prácticas"
        ),
        "estilos": (
            "en formato de artículo explicativo detallado, con subtítulos\n"
            "en formato de manual técnico, con ejemplos concretos paso a paso"
        ),
    },
    "narrativa": {
        "modelos": "gemma4:12b\ngemma4\nqwen3:14b-q4_K_M",
        "temas": (
            # Banco 1 -- Aventura y fantasía
            "una aventura de piratas en el Caribe del siglo XVIII\n"
            "un reino de fantasía con dragones y magia antigua\n"
            "un viaje de exploración por tierras desconocidas\n"
            "una búsqueda épica en un mundo de fantasía medieval\n"
            "una historia de supervivencia en una isla desierta\n"
            "un relato de ciencia ficción sobre exploración espacial\n"
            # Banco 2 -- Misterio y drama
            "una historia de misterio ambientada en un pueblo costero\n"
            "un relato policiaco con una investigación compleja\n"
            "un drama familiar ambientado en distintas generaciones\n"
            "una historia de intriga política en una corte histórica ficticia\n"
            "un relato de suspense psicológico\n"
            "una historia de juicio con giros inesperados\n"
            # Banco 3 -- Historia y cultura
            "un episodio histórico relevante narrado con detalle\n"
            "la vida cotidiana en una civilización antigua\n"
            "una biografía novelada de un personaje histórico ficticio\n"
            "las tradiciones culturales de una región concreta\n"
            "el impacto de un descubrimiento científico en su época\n"
            "la historia de una ciudad a través de los siglos\n"
            # Banco 4 -- Ciencia y naturaleza (divulgación)
            "la explicación divulgativa de un fenómeno natural\n"
            "un relato sobre la vida de una especie animal concreta\n"
            "la exploración de un ecosistema poco conocido\n"
            "el ciclo de vida de una estrella, explicado de forma narrativa\n"
            "un viaje divulgativo por el cuerpo humano\n"
            "el cambio climático explicado de forma accesible\n"
            # Banco 5 -- Reflexión y sociedad
            "una reflexión filosófica sobre el paso del tiempo\n"
            "un ensayo narrativo sobre la naturaleza humana\n"
            "una historia de superación personal\n"
            "una reflexión sobre el impacto de la tecnología en la sociedad\n"
            "una historia intergeneracional sobre tradición y cambio\n"
            "un relato costumbrista de la vida en un pueblo pequeño"
        ),
        "estilos": (
            "en formato de novela, con diálogo y descripción narrativa\n"
            "en formato de cuento corto con un giro final"
        ),
    },
}

TAMANO_BANCO_TEMAS = 6  # cuantos temas seguidos forman un "banco" antes de rotar
MAX_FALLOS_CONSECUTIVOS = 5  # tras esta cantidad de fallos seguidos, se detiene en vez de reintentar para siempre

# Descripción legible de cada categoría, usada solo para pedirle a un
# modelo local que INVENTE temas nuevos (modo "autogenerar") -- no afecta
# al modo de temas fijos.
CATEGORIA_DESCRIPCIONES = {
    "código": "programación, desarrollo de software, algoritmos y arquitectura de sistemas",
    "razonamiento": "matemáticas, lógica, ciencia y razonamiento paso a paso",
    "narrativa": "literatura, historia, divulgación científica y relatos de ficción",
}


def generar_temas_automaticos(modelo, categoria, n_temas=TAMANO_BANCO_TEMAS, timeout_segundos=60):
    """
    Le pide a un modelo local que INVENTE n_temas temas nuevos y distintos
    dentro de una categoría, en vez de reciclar siempre la misma lista
    escrita a mano. Se usa para el modo "autogenerar temas" -- da
    variedad prácticamente ilimitada con el tiempo, a costa de una
    llamada extra a Ollama antes de cada rotación de banco.

    Devuelve una lista de temas (strings), o una lista vacía si algo falla
    (en cuyo caso quien llame debería usar un banco de respaldo).
    """
    descripcion = CATEGORIA_DESCRIPCIONES.get(categoria, categoria)
    prompt = (
        f"Genera exactamente {n_temas} temas distintos y específicos sobre "
        f"{descripcion}, pensados como punto de partida para escribir textos "
        f"educativos en español. Cada tema debe ser una frase corta (entre 5 y "
        f"15 palabras), sin numeración ni viñetas ni explicaciones adicionales, "
        f"uno por línea. No repitas ideas parecidas entre sí."
    )
    try:
        texto = ""
        for evento in llamar_ollama_streaming(modelo, prompt, num_tokens=400, temperatura=0.9, timeout_segundos=timeout_segundos):
            if evento["tipo"] == "completo":
                texto = evento["texto"]
    except Exception:
        return []

    temas_generados = []
    for linea in texto.splitlines():
        linea = linea.strip(" \t-*•0123456789.).")  # quita numeración/viñetas si el modelo las añade igual
        linea = linea.strip()
        if linea:
            temas_generados.append(linea)
    return temas_generados[:n_temas]

# Bandera de pausa compartida -- mismo patrón que entrenar_gui.py: el
# botón "Pausar" la activa, y el bucle de generación la comprueba SOLO
# entre generaciones completas, nunca a mitad de una.
_estado_pausa = {"solicitada": False}


def solicitar_pausa():
    _estado_pausa["solicitada"] = True
    return "⏳ Pausa solicitada. Terminará la generación en curso y se detendrá antes de empezar la siguiente..."


def _parsear_lineas(texto):
    return [linea.strip() for linea in texto.splitlines() if linea.strip()]


def _dividir_en_bancos(lista_temas, tamano_banco=TAMANO_BANCO_TEMAS):
    """
    Divide una lista de temas en bancos consecutivos de tamaño fijo.
    Ej: 30 temas con tamano_banco=6 -> 5 bancos de 6 temas cada uno.
    Si la lista no es múltiplo exacto del tamaño de banco, el último
    banco simplemente tiene menos temas -- no se pierde ninguno.
    """
    if not lista_temas:
        return [[]]
    return [lista_temas[i:i + tamano_banco] for i in range(0, len(lista_temas), tamano_banco)]


def cargar_temas_corpus(archivos, ruta_carpeta, texto_directo):
    """
    Combina temas de tres fuentes (archivos .txt subidos, carpeta con .txt,
    y texto escrito directamente) igual que en generar_dataset_ollama_gui.py --
    los mismos bancos de temas sirven para ambos generadores.
    Formato esperado: un tema por línea; líneas en blanco y las que
    empiezan con '#' se ignoran (permiten comentarios en los archivos).
    """
    temas = []
    vistos = set()

    def añadir(tema):
        t = tema.strip()
        if t and not t.startswith("#") and t not in vistos:
            temas.append(t)
            vistos.add(t)

    if archivos:
        for archivo in (archivos if isinstance(archivos, list) else [archivos]):
            ruta = archivo if isinstance(archivo, str) else getattr(archivo, "name", None)
            if ruta and os.path.isfile(ruta):
                try:
                    with open(ruta, encoding="utf-8", errors="replace") as f:
                        for linea in f:
                            añadir(linea)
                except Exception:
                    pass

    if ruta_carpeta and os.path.isdir(ruta_carpeta.strip()):
        for nombre in sorted(os.listdir(ruta_carpeta.strip())):
            if nombre.lower().endswith(".txt"):
                try:
                    with open(os.path.join(ruta_carpeta.strip(), nombre), encoding="utf-8", errors="replace") as f:
                        for linea in f:
                            añadir(linea)
                except Exception:
                    pass

    for linea in (texto_directo or "").splitlines():
        añadir(linea)

    return temas


def generar_corpus_gui(
    cod_modelos, cod_temas_archivos, cod_temas_carpeta, cod_temas, cod_estilos, cod_autogenerar,
    raz_modelos, raz_temas_archivos, raz_temas_carpeta, raz_temas, raz_estilos, raz_autogenerar,
    nar_modelos, nar_temas_archivos, nar_temas_carpeta, nar_temas, nar_estilos, nar_autogenerar,
    num_tokens, temperatura, limite, generaciones_por_modelo,
    por_secciones, n_secciones, tokens_por_seccion,
    progress=gr.Progress(),
):
    """
    IMPORTANTE sobre el orden de generación: se agrupan varias generaciones
    SEGUIDAS con el MISMO modelo antes de pasar al siguiente, en vez de
    elegir un modelo al azar en cada generación individual. Esto importa
    de verdad en máquinas que solo pueden tener UN modelo de este tamaño
    cargado en memoria a la vez (por ejemplo, un Mac de 32GB con modelos
    de 14B) -- si el modelo cambiara en cada generación, Ollama tendría
    que descargar y volver a cargar un modelo distinto de varios GB una y
    otra vez, dominando el tiempo total muy por encima de la generación
    real de texto.

    Los flags *_autogenerar activan, por categoría, el modo "autogenerar
    temas con IA": en vez de rotar por los bancos fijos de la lista de
    temas escrita a mano, en cada rotación se le pide a un modelo local
    que INVENTE un banco de temas nuevo -- variedad prácticamente
    ilimitada con el tiempo, a costa de una llamada extra a Ollama por
    rotación. Si la autogeneración falla por cualquier motivo (Ollama
    no responde, etc.), se cae de vuelta al banco fijo correspondiente
    sin interrumpir el proceso.
    """
    _estado_pausa["solicitada"] = False  # por si quedó activada de una sesión anterior

    # Combinar temas de las tres fuentes para cada categoría
    cod_temas_combinados = cargar_temas_corpus(cod_temas_archivos, cod_temas_carpeta, cod_temas)
    raz_temas_combinados = cargar_temas_corpus(raz_temas_archivos, raz_temas_carpeta, raz_temas)
    nar_temas_combinados = cargar_temas_corpus(nar_temas_archivos, nar_temas_carpeta, nar_temas)

    categorias = {
        "código": {
            "modelos": _parsear_lineas(cod_modelos),
            "temas": cod_temas_combinados,
            "estilos": _parsear_lineas(cod_estilos),
            "autogenerar": bool(cod_autogenerar),
        },
        "razonamiento": {
            "modelos": _parsear_lineas(raz_modelos),
            "temas": raz_temas_combinados,
            "estilos": _parsear_lineas(raz_estilos),
            "autogenerar": bool(raz_autogenerar),
        },
        "narrativa": {
            "modelos": _parsear_lineas(nar_modelos),
            "temas": nar_temas_combinados,
            "estilos": _parsear_lineas(nar_estilos),
            "autogenerar": bool(nar_autogenerar),
        },
    }
    categorias_validas = {
        nombre: datos for nombre, datos in categorias.items()
        if datos["modelos"] and (datos["temas"] or datos["autogenerar"])
    }

    if not categorias_validas:
        yield "❌ Ninguna categoría tiene modelos configurados, y ni temas fijos ni autogeneración activada. Rellena al menos una."
        return

    # Una "sesión" = un modelo concreto, con los temas/estilos de SU
    # categoría. El orden de sesiones se baraja UNA vez al principio, no
    # en cada generación -- así cada modelo se usa varias veces seguidas
    # (generaciones_por_modelo) antes de que Ollama tenga que cargar el
    # siguiente modelo distinto en memoria.
    sesiones = []
    for nombre_categoria, datos_categoria in categorias_validas.items():
        for modelo in datos_categoria["modelos"]:
            sesiones.append((modelo, nombre_categoria, datos_categoria))
    random.shuffle(sesiones)

    # Bancos de temas FIJOS por categoría, precomputados una vez -- solo se
    # usan de verdad para las categorías que NO tengan autogenerar activado
    # (o como respaldo si la autogeneración fallara en algún momento).
    bancos_por_categoria = {
        nombre: _dividir_en_bancos(datos["temas"]) if datos["temas"] else [[]]
        for nombre, datos in categorias_validas.items()
    }

    generaciones_por_modelo = max(1, int(generaciones_por_modelo))
    limite = int(limite) if limite and limite > 0 else None
    contador = 0
    log = []

    # NUEVO (petición explícita: "si no se pierde todo"): igual que en
    # generar_dataset_ollama_gui.py y finetune_gui.py -- la interfaz solo
    # muestra las últimas 25 líneas, pero el archivo conserva el histórico
    # completo de toda la sesión, con marca de tiempo propia.
    CARPETA_LOGS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "dataset_logs")
    os.makedirs(CARPETA_LOGS, exist_ok=True)
    ruta_log_archivo = os.path.join(
        CARPETA_LOGS, f"generar_corpus_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    )

    def registrar(msg):
        log.append(msg)
        try:
            with open(ruta_log_archivo, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
                f.flush()
        except OSError:
            pass  # el log a archivo es una comodidad extra, un fallo aquí no debe detener la generación
        return "\n".join(log[-25:])  # solo las últimas 25 líneas, para no saturar la caja

    yield registrar(f"📁 Guardando en: {CARPETA_SALIDA}")
    yield registrar(f"Sesiones (modelo, categoría): {[(m, c) for m, c, _ in sesiones]}")
    yield registrar(f"Generaciones seguidas por modelo antes de cambiar: {generaciones_por_modelo}")
    n_bancos_resumen = {n: len(b) for n, b in bancos_por_categoria.items()}
    yield registrar(f"Bancos de temas por categoría (rotan cada vuelta completa): {n_bancos_resumen}")

    indice_sesion = 0
    ciclo_anterior = -1
    cache_bancos_autogenerados = {}  # (categoria, ciclo) -> lista de temas ya generados
    fallos_consecutivos = 0

    while limite is None or contador < limite:
        ciclo_actual = indice_sesion // len(sesiones)
        if ciclo_actual != ciclo_anterior:
            if ciclo_anterior >= 0:
                yield registrar(
                    f"\n🔀 Vuelta completa por todos los modelos terminada -- "
                    f"rotando al siguiente banco de temas en cada categoría."
                )
            ciclo_anterior = ciclo_actual

        modelo, nombre_categoria, datos_categoria = sesiones[indice_sesion % len(sesiones)]
        estilos_categoria = datos_categoria["estilos"] or ["de forma clara y desarrollada"]

        if datos_categoria["autogenerar"]:
            clave_cache = (nombre_categoria, ciclo_actual)
            if clave_cache not in cache_bancos_autogenerados:
                yield registrar(f"🎲 Autogenerando temas nuevos para '{nombre_categoria}' con '{modelo}'...")
                temas_nuevos = generar_temas_automaticos(modelo, nombre_categoria, n_temas=TAMANO_BANCO_TEMAS)
                if not temas_nuevos:
                    bancos_fijos = bancos_por_categoria[nombre_categoria]
                    temas_nuevos = bancos_fijos[ciclo_actual % len(bancos_fijos)]
                    yield registrar(f"   ⚠️ La autogeneración falló -- usando banco fijo de respaldo.")
                else:
                    yield registrar(f"   ✅ {len(temas_nuevos)} temas nuevos generados: {temas_nuevos}")
                cache_bancos_autogenerados[clave_cache] = temas_nuevos
            banco_activo = cache_bancos_autogenerados[clave_cache]
            etiqueta_banco = "autogenerado con IA"
        else:
            bancos_categoria = bancos_por_categoria[nombre_categoria]
            banco_activo = bancos_categoria[ciclo_actual % len(bancos_categoria)]
            etiqueta_banco = f"fijo {ciclo_actual % len(bancos_categoria) + 1}/{len(bancos_categoria)}"

        if not banco_activo:
            yield registrar(f"⚠️ Sin temas disponibles para '{nombre_categoria}' en este ciclo, se omite esta sesión.")
            indice_sesion += 1
            continue

        yield registrar(f"\n🔄 Cambiando a modelo '{modelo}' ({nombre_categoria}) "
                         f"para {generaciones_por_modelo} generaciones seguidas "
                         f"[banco {etiqueta_banco}]...")

        for _ in range(generaciones_por_modelo):
            if limite is not None and contador >= limite:
                break

            # Comprobación de pausa: SOLO aquí, entre generaciones -- nunca
            # a mitad de una llamada a Ollama ya en curso.
            if _estado_pausa["solicitada"]:
                yield registrar(f"⏸️ Pausado de forma segura tras {contador} generaciones completas. "
                                 f"Pulsa 'Iniciar / Reanudar' de nuevo para continuar.")
                return

            tema = random.choice(banco_activo)
            estilo = random.choice(estilos_categoria)

            if limite is not None:
                progress((contador + 1) / limite, desc=f"Generando {contador + 1}/{limite}")

            yield registrar(f"[{contador + 1}] ({nombre_categoria}) '{modelo}' sobre '{tema}' ({estilo})...")

            try:
                texto = ""
                duracion = 0.0
                velocidad = 0.0
                n_secciones_reales = None
                if por_secciones:
                    generador_eventos = generar_libro_por_secciones_streaming(
                        modelo, tema, estilo, n_secciones=int(n_secciones),
                        tokens_por_seccion=int(tokens_por_seccion), temperatura=temperatura,
                    )
                else:
                    generador_eventos = generar_texto_streaming(
                        modelo, tema, estilo, num_tokens=int(num_tokens), temperatura=temperatura
                    )
                for evento in generador_eventos:
                    if _estado_pausa["solicitada"]:
                        # No interrumpimos la llamada a Ollama en curso (sigue
                        # generando en segundo plano), pero dejamos de bombardear
                        # la interfaz con más actualizaciones -- se detectará y
                        # se detendrá limpiamente en cuanto termine este texto.
                        pass
                    if evento["tipo"] == "progreso":
                        yield registrar(
                            f"   ... {evento['palabras']} palabras generadas "
                            f"({evento['segundos']:.0f}s transcurridos)"
                        )
                    else:  # "completo"
                        texto = evento["texto"]
                        duracion = evento["duracion_total"]
                        velocidad = evento["tokens_por_seg"]
                        n_secciones_reales = evento.get("n_secciones_reales")
            except requests.exceptions.ConnectionError:
                yield registrar("❌ No se pudo conectar con Ollama -- ¿está corriendo? (prueba 'ollama serve' en una terminal)")
                return
            except requests.exceptions.Timeout:
                fallos_consecutivos += 1
                yield registrar(f"⏱️ Tiempo agotado con '{modelo}', se omite esta generación.")
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    yield registrar(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                                     f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar.")
                    return
                continue
            except requests.exceptions.HTTPError as e:
                fallos_consecutivos += 1
                yield registrar(f"⚠️ Error de Ollama con '{modelo}': {e}. ¿Está instalado? (ollama list)")
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    yield registrar(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                                     f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar.")
                    return
                continue
            except Exception as e:
                fallos_consecutivos += 1
                yield registrar(f"⚠️ Error inesperado con '{modelo}': {e}")
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    yield registrar(f"❌ {MAX_FALLOS_CONSECUTIVOS} fallos seguidos -- deteniendo para no quedarse "
                                     f"reintentando indefinidamente sin avanzar. Revisa Ollama y vuelve a lanzar.")
                    return
                continue

            if not texto.strip():
                yield registrar("   ⚠️ Generación vacía, se omite.")
                continue

            fallos_consecutivos = 0  # una generación con contenido real reinicia el contador
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            nombre_archivo = (
                f"generado_{contador:04d}_{_normalizar_nombre(nombre_categoria)}_"
                f"{_normalizar_nombre(modelo)}_{timestamp}.txt"
            )
            with open(os.path.join(CARPETA_SALIDA, nombre_archivo), "w", encoding="utf-8") as f:
                f.write(texto)

            n_palabras = len(texto.split())
            info_secciones = f", {n_secciones_reales} secciones" if n_secciones_reales else ""
            yield registrar(f"   ✅ {nombre_archivo} (~{n_palabras} palabras{info_secciones}, "
                             f"{duracion:.1f}s, ~{velocidad:.1f} tokens/seg)")

            contador += 1

        indice_sesion += 1

    yield registrar(f"\n✅ Terminado. {contador} textos generados en total en {CARPETA_SALIDA}")


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
with gr.Blocks(title="El Cid v3 - Generador de Corpus (Ollama)", analytics_enabled=False) as demo:
    gr.Markdown("# 🖋️ Generador de Corpus Original — Ollama")
    gr.Markdown(
        "Genera texto original con tus modelos locales de Ollama, organizados por "
        "categoría para que cada modelo reciba solo temas de su propia especialidad. "
        "Se guarda en su propia carpeta (`carpetas_datos/corpus_open`), separada de "
        "tu corpus principal."
    )

    with gr.Accordion("❓ Guía: cómo añadir modelos nuevos que descargues más adelante", open=False):
        gr.Markdown(
            """
### Paso a paso

1. **Descarga el modelo nuevo** en una terminal:
   ```
   ollama pull nombre-del-modelo
   ```

2. **Confirma el nombre exacto** con el que quedó instalado:
   ```
   ollama list
   ```
   Copia el nombre tal cual aparece ahí (incluida la parte tras los dos puntos,
   como `:14b` o `:latest` si la tiene) — tiene que coincidir exactamente.

3. **Decide en qué categoría encaja mejor**, según para qué es bueno ese modelo:

   - **Código** → modelos pensados para programar (nombres con "coder", "code")
   - **Razonamiento** → modelos pensados para lógica/matemáticas paso a paso
     (nombres con "reasoning", "r1", modelos que "piensan" antes de responder)
   - **Narrativa** → modelos generalistas, buenos escribiendo de forma fluida
     (la mayoría de modelos base sin especialización concreta)

   Si no estás seguro, **narrativa** es la opción segura por defecto — casi
   cualquier modelo puede escribir texto general razonablemente.

4. **Añade el nombre** en el cuadro "Modelos" de la categoría elegida (más abajo
   en esta misma página), en una línea nueva, sin borrar los que ya había.

5. Pulsa **"Iniciar / Reanudar Generación"** — el modelo nuevo entra a formar
   parte de la rotación desde la siguiente generación, sin necesidad de
   reiniciar nada.

*No hace falta tocar ningún archivo de código para esto — todo se edita aquí mismo.*
"""
        )

    with gr.Accordion("💻 Categoría: Código", open=True):
        cod_modelos = gr.Textbox(label="Modelos de código (uno por línea)",
                                  value=DEFECTOS["código"]["modelos"], lines=3)
        cod_autogenerar = gr.Checkbox(
            value=False,
            label="🎲 Autogenerar temas con IA (en vez de usar las fuentes de temas de abajo)"
        )
        gr.Markdown("**Fuentes de temas de código** — se combinan automáticamente:")
        with gr.Row():
            cod_temas_archivos = gr.File(
                label="Subir archivos .txt de temas",
                file_types=[".txt"], file_count="multiple", scale=1,
            )
            cod_temas_carpeta = gr.Textbox(
                label="O ruta de carpeta con .txt",
                placeholder="/ruta/a/bancos_de_temas/",
                scale=1,
            )
        cod_temas = gr.Textbox(
            label="O escribe temas directamente (uno por línea) — ignorado si autogenerar está activado",
            value=DEFECTOS["código"]["temas"], lines=3,
        )
        cod_estilos = gr.Textbox(label="Estilos de código (uno por línea)",
                                  value=DEFECTOS["código"]["estilos"], lines=2)

    with gr.Accordion("🧮 Categoría: Razonamiento", open=True):
        raz_modelos = gr.Textbox(label="Modelos de razonamiento (uno por línea)",
                                  value=DEFECTOS["razonamiento"]["modelos"], lines=3)
        raz_autogenerar = gr.Checkbox(
            value=False,
            label="🎲 Autogenerar temas con IA (en vez de usar las fuentes de temas de abajo)"
        )
        gr.Markdown("**Fuentes de temas de razonamiento** — se combinan automáticamente:")
        with gr.Row():
            raz_temas_archivos = gr.File(
                label="Subir archivos .txt de temas",
                file_types=[".txt"], file_count="multiple", scale=1,
            )
            raz_temas_carpeta = gr.Textbox(
                label="O ruta de carpeta con .txt",
                placeholder="/ruta/a/bancos_de_temas/",
                scale=1,
            )
        raz_temas = gr.Textbox(
            label="O escribe temas directamente (uno por línea) — ignorado si autogenerar está activado",
            value=DEFECTOS["razonamiento"]["temas"], lines=3,
        )
        raz_estilos = gr.Textbox(label="Estilos de razonamiento (uno por línea)",
                                  value=DEFECTOS["razonamiento"]["estilos"], lines=2)

    with gr.Accordion("📖 Categoría: Narrativa", open=True):
        nar_modelos = gr.Textbox(label="Modelos de narrativa (uno por línea)",
                                  value=DEFECTOS["narrativa"]["modelos"], lines=3)
        nar_autogenerar = gr.Checkbox(
            value=False,
            label="🎲 Autogenerar temas con IA (en vez de usar las fuentes de temas de abajo)"
        )
        gr.Markdown("**Fuentes de temas de narrativa** — se combinan automáticamente:")
        with gr.Row():
            nar_temas_archivos = gr.File(
                label="Subir archivos .txt de temas",
                file_types=[".txt"], file_count="multiple", scale=1,
            )
            nar_temas_carpeta = gr.Textbox(
                label="O ruta de carpeta con .txt",
                placeholder="/ruta/a/bancos_de_temas/",
                scale=1,
            )
        nar_temas = gr.Textbox(
            label="O escribe temas directamente (uno por línea) — ignorado si autogenerar está activado",
            value=DEFECTOS["narrativa"]["temas"], lines=3,
        )
        nar_estilos = gr.Textbox(label="Estilos de narrativa (uno por línea)",
                                  value=DEFECTOS["narrativa"]["estilos"], lines=2)

    with gr.Row():
        tokens_slider = gr.Slider(200, 4000, value=1500, step=100, label="Tokens por generación (modo normal, una sola llamada)")
        temp_slider = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Temperatura (más alto = más variedad)")
        limite_input = gr.Number(value=50, label="Límite de generaciones (0 = sin límite)")
        por_modelo_slider = gr.Slider(
            1, 20, value=5, step=1,
            label="Generaciones seguidas por modelo antes de cambiar (importante: solo un modelo cabe en memoria a la vez)"
        )

    with gr.Row():
        chk_por_secciones = gr.Checkbox(
            value=False,
            label="📖 Generar por secciones (libros más largos y coherentes, en vez de una sola llamada con tope fijo)",
        )
        n_secciones_slider = gr.Slider(2, 10, value=5, step=1, label="Nº de secciones (solo si el modo anterior está activado)")
        tokens_por_seccion_slider = gr.Slider(300, 2000, value=900, step=100, label="Tokens por sección (solo si el modo anterior está activado)")
    gr.Markdown(
        "*El modo por secciones pide primero un índice al modelo, y genera cada sección por separado, "
        "concatenando el resultado -- da libros bastante más largos de forma fiable (con 5 secciones de "
        "900 tokens, hasta ~4.500 tokens por libro, frente al tope de 4.000 de una sola llamada), y además "
        "más coherentes: pedirle a un modelo local que no se repita durante miles de tokens seguidos en una "
        "sola pasada es más propenso a divagar que dejarle desarrollar una sección concreta y acotada cada "
        "vez. Cuesta más llamadas a Ollama por libro (más lento), y con él activado el 'Tokens por generación' "
        "de arriba se ignora.*"
    )

    with gr.Row():
        btn_iniciar = gr.Button("▶️ Iniciar / Reanudar Generación", variant="primary")
        btn_pausar = gr.Button("⏸️ Pausar (termina la generación en curso primero)", variant="stop")

    out_pausa = gr.Textbox(label="Estado de la pausa")
    out_log = gr.Textbox(label="Progreso", lines=15)

    btn_iniciar.click(
        generar_corpus_gui,
        inputs=[
            cod_modelos, cod_temas_archivos, cod_temas_carpeta, cod_temas, cod_estilos, cod_autogenerar,
            raz_modelos, raz_temas_archivos, raz_temas_carpeta, raz_temas, raz_estilos, raz_autogenerar,
            nar_modelos, nar_temas_archivos, nar_temas_carpeta, nar_temas, nar_estilos, nar_autogenerar,
            tokens_slider, temp_slider, limite_input, por_modelo_slider,
            chk_por_secciones, n_secciones_slider, tokens_por_seccion_slider,
        ],
        outputs=out_log,
    )
    btn_pausar.click(solicitar_pausa, outputs=out_pausa)

if __name__ == "__main__":
    demo.queue().launch()
