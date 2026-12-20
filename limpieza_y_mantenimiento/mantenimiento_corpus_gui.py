"""
mantenimiento_corpus_gui.py

Interfaz grafica (Gradio) que reune las tres herramientas de
mantenimiento del corpus en un solo sitio, cada una en su pestana:

  - Versionado: crear/listar/restaurar snapshots del corpus
    (reutiliza versionar_corpus.py, sin duplicar su logica)
  - Vigilancia: comparar el corpus actual contra el ultimo entrenamiento
    y recomendar si merece la pena reentrenar
    (reutiliza vigilar_corpus.py)
  - Incorporar corpus_open: fusionar el contenido generado con Ollama al
    corpus principal, con deduplicacion completa
    (reutiliza preparar_corpus_bin.py via incorporar_corpus_open.py)

Ninguna de las tres opera nada por accion propia -- todo lo dispara la
persona con un boton, con las mismas capas de seguridad que las
versiones de consola (backup automatico antes de restaurar, escritura
atomica, deduplicacion real).

Requiere: pip install gradio pandas --break-system-packages

Uso:
    python3 mantenimiento_corpus_gui.py
"""
import os

import gradio as gr
import pandas as pd

import versionar_corpus
import vigilar_corpus
from preparar_corpus_bin import ingerir_desde_carpeta_local

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_CORPUS_OPEN = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open")
CARPETA_INCORPORADO = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open_incorporado")


# ==============================================================================
# PESTAÑA 1: VERSIONADO
# ==============================================================================
def _tabla_snapshots():
    registro = versionar_corpus._cargar_registro()
    if not registro:
        return pd.DataFrame(columns=["Nombre", "Fecha", "Tokens", "GB", "Nota"])
    filas = [{
        "Nombre": r["nombre"],
        "Fecha": r["fecha"],
        "Tokens": f"{r['tokens']:,}",
        "GB": f"{r['tamano_bytes'] / 1e9:.2f}",
        "Nota": r.get("nota", ""),
    } for r in sorted(registro, key=lambda x: x["fecha"], reverse=True)]
    return pd.DataFrame(filas)


def _opciones_snapshots():
    registro = versionar_corpus._cargar_registro()
    return sorted((r["nombre"] for r in registro), reverse=True)


def accion_crear_snapshot(nota):
    if not os.path.exists(versionar_corpus.DATOS_BIN):
        return "❌ No existe el corpus todavía -- no hay nada que guardar.", _tabla_snapshots(), gr.update(choices=_opciones_snapshots())
    nombre = versionar_corpus.crear_snapshot(nota=nota or "")
    if nombre is None:
        return "❌ No se pudo crear el snapshot.", _tabla_snapshots(), gr.update(choices=_opciones_snapshots())
    return f"✅ Snapshot creado: {nombre}", _tabla_snapshots(), gr.update(choices=_opciones_snapshots())


def accion_actualizar_lista():
    return _tabla_snapshots(), gr.update(choices=_opciones_snapshots())


def accion_restaurar(nombre, confirmado):
    if not nombre:
        return "❌ Elige un snapshot de la lista primero.", _tabla_snapshots()
    if not confirmado:
        return "❌ Marca la casilla de confirmación antes de restaurar.", _tabla_snapshots()
    exito = versionar_corpus.restaurar_snapshot(nombre)
    mensaje = f"✅ Corpus restaurado a '{nombre}' (con backup automático del estado anterior)." if exito \
        else f"❌ No se pudo restaurar '{nombre}'."
    return mensaje, _tabla_snapshots()


# ==============================================================================
# PESTAÑA 2: VIGILANCIA DE REENTRENAMIENTO
# ==============================================================================
def accion_comprobar(umbral):
    resultado = vigilar_corpus.comprobar(umbral_tokens_nuevos=int(umbral))
    lineas = [f"📊 Tokens actuales en el corpus: {resultado['tokens_actuales']:,}"]
    if resultado["hay_estado_previo"]:
        lineas.append(f"📅 Último entrenamiento: {resultado['fecha_ultimo_entrenamiento']} "
                       f"({resultado['tokens_en_ultimo_entrenamiento']:,} tokens)")
    icono = "🔔" if resultado["recomienda_reentrenar"] else "ℹ️"
    lineas.append(f"\n{icono} {resultado['mensaje']}")
    return "\n".join(lineas)


def accion_marcar_entrenado(nota):
    tokens_actuales = vigilar_corpus.contar_tokens_actuales()
    if tokens_actuales == 0:
        return "❌ No existe el corpus todavía."
    estado = vigilar_corpus.guardar_estado(tokens_actuales, nota=nota or "")
    return f"✅ Marcado: {tokens_actuales:,} tokens registrados como 'último entrenamiento' ({estado['fecha_ultimo_entrenamiento']})."


# ==============================================================================
# PESTAÑA 3: INCORPORAR CORPUS_OPEN
# ==============================================================================
def accion_incorporar(objetivo_tokens):
    if not os.path.isdir(CARPETA_CORPUS_OPEN) or not os.listdir(CARPETA_CORPUS_OPEN):
        return (f"⚠️ No hay nada que incorporar en `carpetas_datos/corpus_open` todavía. "
                f"Genera contenido primero con generar_corpus_ollama_gui.py.")

    objetivo = int(objetivo_tokens) if objetivo_tokens and objetivo_tokens > 0 else None
    resultado = ingerir_desde_carpeta_local(
        CARPETA_CORPUS_OPEN, objetivo_tokens=objetivo, mover_a_carpeta=CARPETA_INCORPORADO
    )
    return (
        f"✅ Terminado.\n"
        f"   Tokens nuevos incorporados: {resultado['tokens_nuevos']:,}\n"
        f"   Archivos incorporados: {resultado['archivos_procesados']}\n"
        f"   Duplicados omitidos: {resultado['duplicados_exactos']} exactos + "
        f"{resultado['duplicados_difusos']} difusos\n"
        f"   Archivados en: {CARPETA_INCORPORADO}"
    )


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
with gr.Blocks(title="El Cid v3 - Mantenimiento del Corpus", analytics_enabled=False) as demo:
    gr.Markdown("# 🛠️ Mantenimiento del Corpus")
    gr.Markdown(
        "Versionado, vigilancia de crecimiento, e incorporación de contenido generado -- "
        "todo con las mismas capas de seguridad que las versiones de consola."
    )

    with gr.Tab("📦 Versionado"):
        gr.Markdown(
            "Guarda copias con fecha del corpus. Se conservan solo las 5 más recientes "
            "-- las más antiguas se eliminan automáticamente al crear una nueva."
        )
        with gr.Row():
            nota_snapshot = gr.Textbox(label="Nota (opcional)", placeholder="Ej: antes de mezclar corpus_open", scale=3)
            btn_crear_snapshot = gr.Button("💾 Crear snapshot ahora", variant="primary", scale=1)
        out_snapshot = gr.Textbox(label="Resultado")

        btn_actualizar = gr.Button("🔄 Actualizar lista")
        tabla_snapshots = gr.Dataframe(label="Snapshots disponibles", value=_tabla_snapshots())

        gr.Markdown("### Restaurar un snapshot")
        gr.Markdown(
            "⚠️ Antes de restaurar, se guarda automáticamente el estado actual como snapshot "
            "de emergencia -- restaurar nunca es una operación sin vuelta atrás."
        )
        with gr.Row():
            selector_restaurar = gr.Dropdown(label="Snapshot a restaurar", choices=_opciones_snapshots())
            confirmar_restaurar = gr.Checkbox(label="Confirmo que quiero restaurar")
            btn_restaurar = gr.Button("♻️ Restaurar", variant="stop")
        out_restaurar = gr.Textbox(label="Resultado de la restauración")

        btn_crear_snapshot.click(accion_crear_snapshot, inputs=[nota_snapshot], outputs=[out_snapshot, tabla_snapshots, selector_restaurar])
        btn_actualizar.click(accion_actualizar_lista, outputs=[tabla_snapshots, selector_restaurar])
        btn_restaurar.click(accion_restaurar, inputs=[selector_restaurar, confirmar_restaurar], outputs=[out_restaurar, tabla_snapshots])

    with gr.Tab("🔔 Vigilancia de reentrenamiento"):
        gr.Markdown(
            "Compara el corpus actual contra el tamaño que tenía en el último entrenamiento. "
            "**Nunca lanza nada automáticamente** -- solo informa; la decisión de entrenar sigue "
            "siendo tuya."
        )
        umbral_input = gr.Number(value=vigilar_corpus.UMBRAL_TOKENS_NUEVOS_POR_DEFECTO,
                                  label="Umbral de tokens nuevos para recomendar reentrenar")
        btn_comprobar = gr.Button("🔍 Comprobar estado", variant="primary")
        out_comprobar = gr.Textbox(label="Estado", lines=6)

        gr.Markdown("### Marcar como entrenado manualmente")
        gr.Markdown(
            "Esto ya ocurre automáticamente cuando `entrenar_gui.py`/`entrenar_nube.py` "
            "terminan un entrenamiento con éxito -- usa esto solo si necesitas ajustarlo a mano."
        )
        with gr.Row():
            nota_marcar = gr.Textbox(label="Nota (opcional)", placeholder="Ej: v1, 3 épocas", scale=3)
            btn_marcar = gr.Button("✅ Marcar corpus actual como entrenado", scale=1)
        out_marcar = gr.Textbox(label="Resultado")

        btn_comprobar.click(accion_comprobar, inputs=[umbral_input], outputs=[out_comprobar])
        btn_marcar.click(accion_marcar_entrenado, inputs=[nota_marcar], outputs=[out_marcar])

    with gr.Tab("📥 Incorporar corpus_open"):
        gr.Markdown(
            "Fusiona el contenido generado con `generar_corpus_ollama_gui.py` al corpus "
            "principal, con la misma deduplicación exacta + difusa (MinHash/LSH) que usa "
            "`preparar_corpus_bin.py`. Cada archivo procesado se archiva -- no se reprocesa "
            "la próxima vez."
        )
        objetivo_incorporar = gr.Number(value=0, label="Límite de tokens nuevos a incorporar (0 = sin límite)")
        btn_incorporar = gr.Button("📥 Incorporar ahora", variant="primary")
        out_incorporar = gr.Textbox(label="Resultado", lines=8)

        btn_incorporar.click(accion_incorporar, inputs=[objetivo_incorporar], outputs=[out_incorporar])

if __name__ == "__main__":
    demo.queue().launch()
