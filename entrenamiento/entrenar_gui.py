import os
import sys
# Desactiva la restricción conservadora de memoria de PyTorch en Apple Silicon (MPS)
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import shutil
import gradio as gr

# Este script vive en entrenamiento/; modelo.py está en la raíz del proyecto
# y preparar_corpus_bin.py en limpieza_y_mantenimiento/.
_BASE_DIR_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASE_DIR_PROYECTO)
sys.path.insert(0, os.path.join(_BASE_DIR_PROYECTO, "limpieza_y_mantenimiento"))

from modelo import get_tokenizer
# CAMBIO: el motor de entrenamiento real (reanudación, mixed precision,
# scheduler, checkpoints) ya NO vive aquí -- se movió a motor_entrenamiento.py
# para que entrenar_gui.py (local, con GUI) y entrenar_nube.py (para una GPU
# alquilada, sin GUI) compartan EXACTAMENTE la misma lógica, en vez de tener
# dos copias que se puedan desincronizar con el tiempo.
from motor_entrenamiento import bucle_entrenamiento, CHECKPOINT_PTH, DATOS_BIN

# NUEVO: se reutilizan la deduplicación (exacta + difusa MinHash/LSH) y la
# escritura SEGURA al .bin (con flock, capítulo de concurrencia) de
# preparar_corpus_bin.py, en vez de reimplementarlas aquí -- así el índice
# de deduplicación es UNO SOLO, compartido entre la ingesta de libros locales
# y la ingesta a gran escala desde Hugging Face: un libro que coincida con
# algo ya descargado del corpus también se detecta, y viceversa.
from preparar_corpus_bin import (
    DeduplicadorDifuso, escribir_tokens_chunk, contar_tokens_existentes,
    leer_pdf_con_timeout, TiempoAgotadoPDF,
)

# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS LOCALES (solo lo específico de esta GUI: ingesta de libros)
# ==============================================================================
BASE_DIR = _BASE_DIR_PROYECTO

CARPETA_NUEVOS = os.path.join(BASE_DIR, "datos", "carpetas_datos", "libros_nuevos")             # Entrada de libros (.pdf/.txt)
CARPETA_APRENDIDOS = os.path.join(BASE_DIR, "datos", "carpetas_datos", "libros_aprendidos")     # Destino tras la ingesta

os.makedirs(CARPETA_NUEVOS, exist_ok=True)
os.makedirs(CARPETA_APRENDIDOS, exist_ok=True)

# Objetivo Chinchilla-óptimo para este modelo: ~20 tokens de entrenamiento
# por cada parámetro (~530 millones), calculado y explicado en detalle en
# el capítulo 12 del libro. Se usa aquí solo como referencia orientativa
# de progreso, no cambia nada del comportamiento real de la ingesta.
OBJETIVO_CHINCHILLA_TOKENS = 10_600_000_000

enc = get_tokenizer()


def estado_del_corpus():
    """
    Resumen rápido del estado actual del corpus y de la cola de archivos
    pendientes de procesar -- pensado para saber, antes de pulsar el
    botón, cuánto llevas y cuántos archivos hay esperando.
    """
    archivos_pendientes = [f for f in os.listdir(CARPETA_NUEVOS) if f.endswith(('.pdf', '.txt'))]
    tokens_actuales = contar_tokens_existentes()
    progreso_pct = (tokens_actuales / OBJETIVO_CHINCHILLA_TOKENS) * 100
    faltan = max(0, OBJETIVO_CHINCHILLA_TOKENS - tokens_actuales)

    return (
        f"### 📊 Estado actual del corpus\n\n"
        f"- **Tokens acumulados:** {tokens_actuales:,}\n"
        f"- **Objetivo Chinchilla-óptimo:** {OBJETIVO_CHINCHILLA_TOKENS:,} tokens "
        f"(~20 x parámetros del modelo)\n"
        f"- **Progreso:** {progreso_pct:.1f}%" + (
            "" if faltan == 0 else f" -- faltan aproximadamente {faltan:,} tokens\n"
        ) + "\n"
        f"- **Archivos esperando en `libros_nuevos`:** {len(archivos_pendientes)}"
        + (f" ({', '.join(archivos_pendientes[:5])}"
           + (", ..." if len(archivos_pendientes) > 5 else "") + ")" if archivos_pendientes else "")
    )

# ==============================================================================
# 2. EXTRACCIÓN Y CONVERSIÓN DE TEXTO A DATASET BINARIO
# ==============================================================================
def extraer_texto():
    """
    Lee archivos PDF/TXT desde 'carpetas_datos/libros_nuevos', comprueba cada
    uno contra el índice de deduplicación compartido (mismo que usa
    preparar_corpus_bin.py) ANTES de tokenizarlo, y escribe los tokens
    nuevos al final de 'datos_entrenamiento.bin' de forma segura (con
    bloqueo de archivo), sin cargar el .bin existente en memoria.

    CORREGIDO (riesgo real de corrupción): la versión anterior leía el
    .bin COMPLETO con np.fromfile, lo concatenaba en memoria, y volvía a
    escribir el archivo entero con arr.tofile(DATOS_BIN) -- que abre el
    archivo en modo escritura normal (trunca y sobrescribe), NO en modo
    append. Si este botón se pulsaba mientras preparar_corpus_bin.py
    seguía escribiendo en el mismo .bin en otra terminal (protegido con
    flock), esta reescritura completa podía perder o corromper lo que esos
    procesos ya llevaban descargado, porque nunca pedía el bloqueo -- lo
    ignoraba sin más. Ahora se usa escribir_tokens_chunk(), la misma
    función seguirá con flock, que si el archivo está bloqueado por otro
    proceso simplemente espera su turno.
    """
    archivos = [f for f in os.listdir(CARPETA_NUEVOS) if f.endswith(('.pdf', '.txt'))]
    if not archivos:
        return "No hay archivos .pdf o .txt en 'carpetas_datos/libros_nuevos'."

    dedup = DeduplicadorDifuso()
    tokens_nuevos_total = 0
    duplicados = 0
    sin_texto = 0
    errores_lectura = 0
    tiempo_agotado = 0
    procesados = 0

    try:
        for i, file in enumerate(archivos, 1):
            print(f"[{i}/{len(archivos)}] Procesando: {file}")
            path = os.path.join(CARPETA_NUEVOS, file)
            texto = ""
            try:
                if file.endswith('.pdf'):
                    # CORREGIDO (bug real encontrado en producción): antes se
                    # llamaba a pypdf.PdfReader() directamente, sin ningún
                    # límite de tiempo -- un PDF con corrupción severa (miles
                    # de referencias rotas) podía bloquear el procesamiento
                    # de TODO el lote de forma indefinida, sin ningún aviso.
                    texto = leer_pdf_con_timeout(path)
                else:
                    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                        texto = f.read()
            except TiempoAgotadoPDF:
                tiempo_agotado += 1
                print(f"⏱️  {file}: pypdf tardó demasiado intentando abrirlo "
                      f"(probable corrupción severa con muchas referencias "
                      f"rotas). Se omite y se deja en 'libros_nuevos' sin procesar.")
                continue
            except Exception as e:
                errores_lectura += 1
                print(f"⚠️ {file}: error al leerlo ({type(e).__name__}: {e}). "
                      f"Probablemente el archivo esté corrupto o no sea un PDF válido "
                      f"de verdad (por ejemplo, una página web guardada por error con "
                      f"extensión .pdf). Se deja en 'libros_nuevos' sin procesar.")
                continue

            if not texto.strip():
                sin_texto += 1
                print(f"{file}: sin texto extraíble (probablemente un PDF escaneado sin OCR), se omite.")
                continue

            es_dup, motivo = dedup.es_duplicado(texto)
            if es_dup:
                duplicados += 1
                print(f"{file}: contenido duplicado ({motivo}), no se añade al corpus.")
                shutil.move(path, os.path.join(CARPETA_APRENDIDOS, file))
                continue

            dedup.registrar(texto)
            tokens = enc.encode_ordinary(texto)
            n_escritos = escribir_tokens_chunk(tokens)
            tokens_nuevos_total += n_escritos
            procesados += 1

            shutil.move(path, os.path.join(CARPETA_APRENDIDOS, file))
    finally:
        dedup.cerrar()

    total_final = contar_tokens_existentes()
    aviso_escaneados = f" ⚠️ {sin_texto} sin texto extraíble (posibles escaneos)." if sin_texto else ""
    aviso_errores = f" ❌ {errores_lectura} con error de lectura (posibles archivos corruptos)." if errores_lectura else ""
    aviso_timeout = f" ⏱️ {tiempo_agotado} tardaron demasiado (corrupción severa)." if tiempo_agotado else ""
    return (
        f"Procesados {procesados}/{len(archivos)} archivos "
        f"({duplicados} duplicados omitidos).{aviso_escaneados}{aviso_errores}{aviso_timeout} "
        f"Tokens nuevos añadidos: {tokens_nuevos_total:,}. "
        f"Total acumulado en el corpus: {total_final:,}."
    )


# ==============================================================================
# 3. ENVOLTORIO GUI DEL MOTOR DE ENTRENAMIENTO COMPARTIDO
# ==============================================================================
# Bandera compartida y mutable: el botón "Pausar" la pone a True; el propio
# bucle de entrenamiento (dentro de motor_entrenamiento.py) la comprueba
# justo después de cada checkpoint y, si está activada, se detiene solo,
# de forma limpia -- nunca hace falta matar el proceso desde fuera.
_estado_pausa = {"solicitada": False}


def solicitar_pausa():
    """ Conectada al botón 'Pausar tras el próximo checkpoint'. """
    _estado_pausa["solicitada"] = True
    return "⏳ Pausa solicitada. Se detendrá justo después de guardar el próximo checkpoint (puede tardar hasta 500 pasos)..."


def bucle_entrenamiento_gui(epochs, batch_size, lr, progress=gr.Progress()):
    """
    Envoltorio fino sobre motor_entrenamiento.bucle_entrenamiento(): traduce
    el progress_callback genérico a la barra de progreso de Gradio, y
    conecta la bandera de pausa del botón. Toda la lógica real vive en
    motor_entrenamiento.py.
    """
    _estado_pausa["solicitada"] = False  # por si quedó activada de una sesión anterior

    def callback(fraccion, descripcion):
        progress(fraccion, desc=descripcion)

    yield from bucle_entrenamiento(
        epochs, batch_size, lr,
        progress_callback=callback,
        pausa_tras_checkpoint_segundos=0,  # sustituida por el botón real, más útil aquí
        debe_pausar_fn=lambda: _estado_pausa["solicitada"],
    )

# ==============================================================================
# 4. INTERFAZ GRÁFICA DE USUARIO (Gradio UI)
# ==============================================================================
with gr.Blocks(title="El Cid v3 - Pre-entrenamiento Base", analytics_enabled=False) as demo:
    gr.Markdown("# 🏋️ El Cid v3 (500M) - Pre-entrenamiento Base")

    with gr.Tab("📚 1. Procesar Libros"):
        out_estado = gr.Markdown(estado_del_corpus())

        with gr.Accordion("❓ ¿Qué hace exactamente este botón?", open=False):
            gr.Markdown(
                """
- Lee cada archivo `.pdf` o `.txt` de la carpeta `carpetas_datos/libros_nuevos`.
- **Comprueba duplicados** antes de añadir nada: si un libro coincide con
  algo que ya está en el corpus (exactamente igual, o muy parecido aunque
  tenga diferencias de formato), se detecta y se descarta -- así el mismo
  contenido nunca se cuenta dos veces.
- Convierte el texto en tokens y lo añade al final de
  `datos_entrenamiento.bin`, de forma segura aunque haya otras descargas
  escribiendo en el mismo archivo a la vez en otra terminal.
- Si un PDF es un **escaneo sin texto real** (solo imágenes de página, sin
  OCR), no hay forma de extraer su contenido con esta herramienta -- se
  queda visible en `libros_nuevos` en vez de moverse, para que sepas que
  necesita atención aparte.
- Los archivos ya procesados se mueven a `carpetas_datos/libros_aprendidos`,
  para no volver a procesarlos por error.
"""
            )

        btn_procesar = gr.Button("Procesar Libros Nuevos", variant="primary")
        out_procesar = gr.Textbox(label="Estado de la ingesta", lines=4)
        btn_procesar.click(extraer_texto, outputs=out_procesar).then(
            estado_del_corpus, outputs=out_estado
        )

    with gr.Tab("🏋️ 2. Entrenar"):
        gr.Markdown(
            "Configura los hiperparámetros y lanza el pre-entrenamiento. "
            "*Si ya existe un checkpoint guardado, el botón de abajo reanuda "
            "automáticamente desde ahí -- es el mismo botón para empezar o para "
            "continuar tras una pausa.*"
        )
        with gr.Row():
            epochs = gr.Slider(1, 100, value=3, step=1, label="Épocas")
            batch_size = gr.Slider(1, 16, value=1, step=1, label="Batch Size")
            lr = gr.Number(value=3e-4, label="Learning Rate Máximo (Recomendado: 3e-4)")

        with gr.Row():
            btn_entrenar = gr.Button("Iniciar / Reanudar Pre-entrenamiento", variant="primary")
            btn_pausar = gr.Button("⏸️ Pausar tras el próximo checkpoint", variant="stop")

        out_pausa = gr.Textbox(label="Estado de la pausa")
        out_entrenar = gr.Textbox(label="Progreso", lines=6)
        btn_entrenar.click(bucle_entrenamiento_gui, inputs=[epochs, batch_size, lr], outputs=out_entrenar)
        btn_pausar.click(solicitar_pausa, outputs=out_pausa)

demo.queue().launch()
