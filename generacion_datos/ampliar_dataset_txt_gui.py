import os
import json
import gradio as gr

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "limpieza_y_mantenimiento"))
from preparar_corpus_bin import DeduplicadorDifuso

# ==============================================================================
# CONFIGURACIÓN DE RUTAS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# NUEVO (17 septiembre 2026): antes había una única ruta fija
# (DATASET_PATH), pensada de cuando solo existía un dataset SFT. Desde que
# el proyecto se separó en ajuste fino completo (comportamiento general) +
# tres adaptadores LoRA (identidad, honestidad, experto en LLMs), hacía
# falta poder elegir el destino en cada importación -- antes era imposible
# importar nada a los datasets de LoRA sin editar el código a mano.
DESTINOS = {
    "SFT Generalista (ajuste fino completo)": os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl"),
    "LoRA -- Identidad": os.path.join(BASE_DIR, "datos", "datasets", "lora", "identidad", "dataset_lora_identidad.jsonl"),
    "LoRA -- Honestidad": os.path.join(BASE_DIR, "datos", "datasets", "lora", "honestidad", "dataset_lora_honestidad.jsonl"),
    "LoRA -- Experto en LLMs": os.path.join(BASE_DIR, "datos", "datasets", "lora", "experto_llms", "dataset_lora_experto_llms.jsonl"),
}
DESTINO_POR_DEFECTO = "SFT Generalista (ajuste fino completo)"


def _ruta_indice_dedup(ruta_dataset):
    """
    Cada destino tiene su PROPIO índice de deduplicación difusa, no uno
    compartido -- si "Identidad" y "Honestidad" compartieran el mismo
    índice, importar a uno comprobaría duplicados contra frases del otro,
    que tienen un propósito totalmente distinto y no deberían influirse.
    El nombre del índice se deriva del nombre del archivo de destino, para
    que cada uno tenga el suyo de forma automática sin mantenerlos a mano.
    """
    nombre_base = os.path.splitext(os.path.basename(ruta_dataset))[0]
    return os.path.join(BASE_DIR, "datos", "cache_y_datasets", f"indice_dedup_sft_{nombre_base}.db")

# ==============================================================================
# FORMATO ESPERADO DEL .TXT
# ==============================================================================
# P: <pregunta del usuario>
# THOUGHT: (opcional; puede estar vacía en esta línea y continuar en las
#           líneas siguientes, incluso con pasos numerados 1. 2. 3...)
# R: <respuesta final>
# ---
#
# Reglas del parser:
#  - Los campos P:, THOUGHT: y R: pueden ocupar VARIAS líneas: todo lo que
#    venga después de la etiqueta, hasta la siguiente etiqueta o el "---",
#    se considera parte de ese mismo campo.
#  - THOUGHT: es opcional. Si no aparece, la entrada se guarda sin <thought>.
#  - Las líneas que empiezan por "#" se ignoran (para poder poner notas o
#    comentarios propios en el .txt sin que rompan el parseo).
#  - "---" cierra un bloque y empieza el siguiente.
# ==============================================================================

CAMPO_P = "P:"
CAMPO_THOUGHT = "THOUGHT:"
CAMPO_R = "R:"
DELIMITADOR = "---"


def parsear_txt(texto):
    """
    Parser robusto multi-línea.

    CORREGIDO respecto a agregador_dataset_cot_gui.py: el parser anterior
    solo leía el contenido que estaba en la MISMA línea que "THOUGHT:" o "R:".
    Si el razonamiento venía en varias líneas (como en ejemplo_cot.txt, con
    pasos "1. ...", "2. ...", "3. ..." cada uno en su propia línea), esas
    líneas no empezaban con ninguna etiqueta reconocida y se descartaban en
    silencio, sin ningún aviso ni error. Aquí se acumulan líneas en el campo
    activo hasta encontrar la siguiente etiqueta o el delimitador "---".

    Devuelve una lista de tuplas (pregunta, thought_o_None, respuesta).
    """
    bloques = []
    campo_actual = None
    p_lineas, t_lineas, r_lineas = [], [], []

    def cerrar_bloque():
        # CORREGIDO (bug real encontrado con un dataset con código Python
        # multilínea): antes, P: y R: se unían con " ".join(), que aplasta
        # cualquier salto de línea interno a un espacio -- un código como
        #   class Pila:
        #       def __init__(self):
        #           self.items = []
        # se convertía en una sola línea sin indentación:
        #   "class Pila: def __init__(self): self.items = []"
        # sintácticamente roto e inservible como ejemplo de entrenamiento.
        # THOUGHT: ya usaba "\n".join() correctamente; ahora P: y R: hacen
        # lo mismo, preservando la estructura de cualquier código o texto
        # con saltos de línea significativos.
        p = "\n".join(p_lineas).strip()
        t = "\n".join(t_lineas).strip()
        r = "\n".join(r_lineas).strip()
        if p and r:
            bloques.append((p, t if t else None, r))

    for linea_raw in texto.splitlines():
        linea = linea_raw.strip()

        if not linea:
            # Línea en blanco: no rompe el campo actual, simplemente se ignora
            # (evita que un salto de línea entre párrafos del THOUGHT corte
            # el bloque a medias).
            continue

        if linea.startswith("#"):
            continue  # comentario del usuario, se ignora siempre

        if linea == DELIMITADOR:
            cerrar_bloque()
            campo_actual = None
            p_lineas, t_lineas, r_lineas = [], [], []
            continue

        if linea.startswith(CAMPO_P):
            campo_actual = "P"
            resto = linea[len(CAMPO_P):].strip()
            p_lineas = [resto] if resto else []
            continue

        if linea.startswith(CAMPO_THOUGHT):
            campo_actual = "THOUGHT"
            resto = linea[len(CAMPO_THOUGHT):].strip()
            t_lineas = [resto] if resto else []
            continue

        if linea.startswith(CAMPO_R):
            campo_actual = "R"
            resto = linea[len(CAMPO_R):].strip()
            r_lineas = [resto] if resto else []
            continue

        # Línea de continuación del campo activo (incluye pasos "1. ...", etc.)
        # CORREGIDO: se usa linea_raw (con su indentación original intacta),
        # no la versión recortada 'linea' -- de lo contrario, código Python
        # dentro de una respuesta pierde toda su indentación (cada línea
        # queda pegada al margen izquierdo), quedando sintácticamente roto.
        # 'linea' recortada sigue usándose arriba para detectar marcadores
        # y líneas en blanco, donde la indentación no importa.
        if campo_actual == "P":
            p_lineas.append(linea_raw)
        elif campo_actual == "THOUGHT":
            t_lineas.append(linea_raw)
        elif campo_actual == "R":
            r_lineas.append(linea_raw)
        # Si campo_actual es None (texto suelto antes de cualquier "P:"),
        # se ignora: probablemente son instrucciones o cabecera del archivo.

    # El archivo puede no terminar con "---"; si quedó un bloque abierto y
    # válido, se cierra igualmente al llegar al final.
    cerrar_bloque()

    return bloques


# ==============================================================================
# DEDUPLICACIÓN (mismo criterio que el resto de herramientas del proyecto)
# ==============================================================================
def cargar_pares_existentes(dataset_path):
    existentes = set()
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            for linea in f:
                if linea.strip():
                    try:
                        data = json.loads(linea)
                        msgs = data.get("messages", [])
                        if len(msgs) >= 2:
                            p = msgs[0]["content"].strip()
                            r = msgs[1]["content"].strip()
                            existentes.add((p, r))
                    except Exception:
                        continue
    return existentes


def construir_contenido_assistant(thought, respuesta):
    # DECISIÓN DE ARQUITECTURA (17 septiembre 2026): los modelos pequeños
    # (~530M parámetros) no tienen capacidad real para chain-of-thought
    # genuino. El bloque <thought> no razonaba, memorizaba patrones formales
    # del razonamiento sin contenido real, y causaba "contagio de estilo"
    # entre categorías distintas del dataset. A partir de ahora se usa solo
    # la respuesta final, sin ningún bloque <thought>.
    return respuesta


def obtener_estado(nombre_destino):
    dataset_path = DESTINOS.get(nombre_destino, DESTINOS[DESTINO_POR_DEFECTO])
    if not os.path.exists(dataset_path):
        return f"📊 `{os.path.basename(dataset_path)}` no encontrado todavía (0 registros)."
    cant = 0
    with open(dataset_path, "r", encoding="utf-8") as f:
        cant = sum(1 for linea in f if linea.strip())
    return f"📊 Total acumulado en `{os.path.basename(dataset_path)}`: {cant} conversaciones."


# ==============================================================================
# VISTA PREVIA (no escribe nada, solo para revisar antes de confirmar)
# ==============================================================================
def previsualizar_archivos(archivos):
    if not archivos:
        return "⚠️ Selecciona al menos un archivo .txt."

    lineas_resumen = []
    total_bloques = 0
    total_con_thought = 0

    for archivo_obj in archivos:
        ruta = archivo_obj.name if hasattr(archivo_obj, "name") else archivo_obj
        nombre = os.path.basename(ruta)

        if not os.path.exists(ruta):
            lineas_resumen.append(f"❌ {nombre}: archivo no encontrado.")
            continue

        with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
            texto = f.read()

        bloques = parsear_txt(texto)
        con_thought = sum(1 for _, t, _ in bloques if t)
        total_bloques += len(bloques)
        total_con_thought += con_thought

        lineas_resumen.append(f"📄 {nombre}: {len(bloques)} bloques detectados ({con_thought} con razonamiento CoT).")

        # Muestra un ejemplo del primer bloque parseado, para que el usuario
        # pueda comprobar visualmente que el parser cortó bien los campos
        # antes de escribir nada al dataset compartido.
        if bloques:
            p, t, r = bloques[0]
            preview_p = p if len(p) < 150 else p[:150] + "..."
            preview_r = r if len(r) < 200 else r[:200] + "..."
            lineas_resumen.append(f"   Ejemplo → P: {preview_p}")
            if t:
                preview_t = t if len(t) < 200 else t[:200] + "..."
                lineas_resumen.append(f"             THOUGHT: {preview_t}")
            lineas_resumen.append(f"             R: {preview_r}")

    lineas_resumen.append(f"\n🔎 Total: {total_bloques} bloques válidos en todos los archivos ({total_con_thought} con CoT).")
    lineas_resumen.append("Si se ve correcto, pulsa 'Importar al Dataset'. Esto todavía NO ha guardado nada.")

    return "\n".join(lineas_resumen)


# ==============================================================================
# IMPORTACIÓN REAL (escribe en el dataset compartido, con deduplicación)
# ==============================================================================
def importar_archivos(archivos, nombre_destino):
    if not archivos:
        return "⚠️ Selecciona al menos un archivo .txt.", obtener_estado(nombre_destino)

    dataset_path = DESTINOS.get(nombre_destino, DESTINOS[DESTINO_POR_DEFECTO])
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)

    existentes = cargar_pares_existentes(dataset_path)
    dedup_difuso = DeduplicadorDifuso(
        ruta_indice=_ruta_indice_dedup(dataset_path),
        # Los ejemplos P:/R: son mucho más cortos que los documentos del
        # corpus -- con el shingle de 5 palabras pensado para libros/webs,
        # hasta un solo cambio de redacción hunde la similitud real muy
        # por debajo de lo esperado (verificado: 0.455 real con solo 2
        # palabras distintas en un texto corto). 3 palabras + umbral algo
        # más permisivo detecta bien las repeticiones casi idénticas
        # típicas de un LLM generando "varios ejemplos distintos" y
        # produciendo dos casi iguales, sin ser tan laxo como para
        # confundir preguntas genuinamente distintas.
        tamano_shingle=3,
        # Umbral 0.5 en vez de 0.6: la ESTIMACIÓN vía MinHash (64
        # permutaciones) tiene ruido real -- en pruebas, un caso con
        # Jaccard EXACTO de 0.667 se estimó en 0.594, por debajo de un
        # umbral de 0.6 pese a superarlo de verdad. Se deja margen frente
        # a ese ruido de estimación.
        umbral_jaccard=0.5,
    )
    agregados = 0
    omitidos_exactos = 0
    omitidos_difusos = 0
    vacios = 0
    detalle_archivos = []

    try:
        with open(dataset_path, "a", encoding="utf-8") as f_out:
            for archivo_obj in archivos:
                ruta = archivo_obj.name if hasattr(archivo_obj, "name") else archivo_obj
                nombre = os.path.basename(ruta)

                if not os.path.exists(ruta):
                    detalle_archivos.append(f"❌ {nombre}: archivo no encontrado.")
                    continue

                with open(ruta, "r", encoding="utf-8", errors="ignore") as f_in:
                    texto = f_in.read()

                bloques = parsear_txt(texto)
                if not bloques:
                    vacios += 1
                    detalle_archivos.append(f"⚠️ {nombre}: no se detectó ningún bloque 'P: ... R: ... ---' válido.")
                    continue

                nuevos_de_este_archivo = 0
                for pregunta, thought, respuesta in bloques:
                    contenido_assistant = construir_contenido_assistant(thought, respuesta)

                    # Nivel 1: exacto (par pregunta+respuesta idéntico, como ya había)
                    if (pregunta, contenido_assistant) in existentes:
                        omitidos_exactos += 1
                        continue

                    # Nivel 2: difuso (MinHash + LSH), reutilizando el mismo
                    # sistema que ya protege el corpus general. Detecta ejemplos
                    # "casi iguales" (la misma pregunta reformulada con otras
                    # palabras, respuestas prácticamente idénticas con pequeños
                    # cambios) que la comparación exacta por texto nunca detectaría.
                    texto_comparable = f"{pregunta}\n{contenido_assistant}"
                    es_dup_difuso, _motivo = dedup_difuso.es_duplicado(texto_comparable)
                    if es_dup_difuso:
                        omitidos_difusos += 1
                        continue
                    dedup_difuso.registrar(texto_comparable)

                    entrada = {
                        "messages": [
                            {"role": "user", "content": pregunta},
                            {"role": "assistant", "content": contenido_assistant},
                        ]
                    }
                    f_out.write(json.dumps(entrada, ensure_ascii=False) + "\n")
                    existentes.add((pregunta, contenido_assistant))
                    agregados += 1
                    nuevos_de_este_archivo += 1

                detalle_archivos.append(f"✅ {nombre}: {nuevos_de_este_archivo} nuevas de {len(bloques)} detectadas.")
    finally:
        dedup_difuso.conn.close()

    resumen = (
        "\n".join(detalle_archivos)
        + f"\n\n📥 Importación completada en «{nombre_destino}»."
        + f"\n  • Nuevas conversaciones añadidas: {agregados}"
        + f"\n  • Duplicados exactos omitidos: {omitidos_exactos}"
        + f"\n  • Duplicados similares (difusos) omitidos: {omitidos_difusos}"
        + (f"\n  • Archivos sin bloques válidos: {vacios}" if vacios else "")
    )

    return resumen, obtener_estado(nombre_destino)


# ==============================================================================
# INTERFAZ GRÁFICA (Gradio UI)
# ==============================================================================
def construir_interface():
    with gr.Blocks(title="Ampliar Dataset SFT desde TXT", analytics_enabled=False) as demo:
        gr.Markdown("# 📚 Ampliar Dataset SFT desde archivos .txt")
        gr.Markdown(
            "Sube uno o varios archivos `.txt` en formato P:/R:/--- (o P:/THOUGHT:/R:/--- "
            "de archivos antiguos -- el THOUGHT se descarta automáticamente al importar, "
            "ver la nota de arquitectura del 17 de septiembre):\n\n"
            "```text\n"
            "P: ¿Pregunta aquí?\n"
            "R: Respuesta final aquí.\n"
            "---\n"
            "```\n"
            "Elige primero a qué dataset va destinado -- **generalista** para comportamiento "
            "conversacional general (sin identidad/honestidad/LLMs mezclados), o uno de los "
            "tres de **LoRA** si el contenido es de ese comportamiento específico. "
            "Las líneas que empiezan por `#` se ignoran (puedes usarlas para notas)."
        )

        dropdown_destino = gr.Dropdown(
            label="Dataset de destino",
            choices=list(DESTINOS.keys()),
            value=DESTINO_POR_DEFECTO,
        )

        lbl_estado = gr.Markdown(obtener_estado(DESTINO_POR_DEFECTO))

        file_input = gr.File(
            label="Selecciona uno o varios archivos .txt",
            file_types=[".txt"],
            file_count="multiple",
        )

        with gr.Row():
            btn_preview = gr.Button("🔍 Vista Previa (no guarda nada)")
            btn_importar = gr.Button("📥 Importar al Dataset", variant="primary")

        out_logs = gr.Textbox(label="Resultado", lines=14)

        # Cambiar el destino actualiza de inmediato el contador de "Total
        # acumulado", sin necesidad de pulsar ningún botón -- así se ve al
        # momento cuántas entradas tiene ya el dataset elegido antes de
        # decidir importar nada.
        dropdown_destino.change(obtener_estado, inputs=[dropdown_destino], outputs=[lbl_estado])

        btn_preview.click(previsualizar_archivos, inputs=[file_input], outputs=[out_logs])
        btn_importar.click(importar_archivos, inputs=[file_input, dropdown_destino], outputs=[out_logs, lbl_estado])


    return demo


if __name__ == "__main__":
    demo = construir_interface()
    demo.queue().launch()
