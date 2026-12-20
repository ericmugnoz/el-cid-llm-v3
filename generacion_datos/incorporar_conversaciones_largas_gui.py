"""
incorporar_conversaciones_largas_gui.py

Versión con interfaz gráfica (Gradio) de incorporar_conversaciones_largas.py
-- añade filtros de seguridad/calidad antes de importar cualquier
conversación multi-turno al dataset generalista, con vista previa
obligatoria antes de escribir nada (mismo principio que
ampliar_dataset_txt_gui.py: nunca escribir sin haber revisado antes).

Por qué hacían falta filtros aquí y no solo confiar en el generador: un
archivo .jsonl de conversaciones puede venir de generar_conversaciones_largas_ollama_gui.py
(que ya valida bastante), pero también de un archivo editado a mano,
descargado, o producido con otra herramienta -- este importador no debe
asumir que lo que llega ya está limpio.

Reutiliza los mismos filtros de contenido que generar_dataset_ollama_gui.py
(plantilla sin rellenar, inglés, caracteres CJK) para no mantener una
tercera copia de esa lógica, y añade uno nuevo: detección de respuestas
cortadas a media frase -- encontrado el 17 de septiembre de 2026 en una
conversación real generada, cortada por límite de tokens a mitad de
palabra ("...concent").

Uso:
    python3 incorporar_conversaciones_largas_gui.py
"""
import os
import re
import json
import shutil
from datetime import datetime

import gradio as gr

from generar_dataset_ollama_gui import _parece_plantilla_sin_rellenar, _parece_ingles, _contiene_caracteres_cjk

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_GENERALISTA = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")


def _parece_cortada_a_medio_frase(texto):
    """
    Encontrado el 17 de septiembre de 2026: una conversación generada por
    generar_conversaciones_largas_ollama_gui.py se cortó a mitad de palabra
    por límite de tokens (terminaba en "...concent"). Una respuesta que no
    acaba en puntuación de cierre de frase es, casi siempre, una señal de
    corte por límite de tokens, no una respuesta breve legítima -- las
    respuestas breves legítimas también suelen cerrar con punto.
    """
    texto = (texto or "").strip()
    if not texto:
        return True
    return not re.search(r'[.!?…”\'")\]]\s*$', texto)


def _validar_estructura(conversacion):
    """ Devuelve (es_valida, motivo) -- estructura mínima correcta:
    al menos 2 turnos completos, alternancia user/assistant, sin mensajes
    vacíos. Mismo criterio que incorporar_conversaciones_largas.py (CLI). """
    msgs = conversacion.get("messages", [])
    if len(msgs) < 4 or len(msgs) % 2 != 0:
        return False, f"se esperaban al menos 2 turnos completos (4+ mensajes en pares), tiene {len(msgs)}"
    roles = [m.get("role") for m in msgs]
    esperado = ["user", "assistant"] * (len(roles) // 2)
    if roles != esperado:
        return False, f"los roles no alternan user/assistant correctamente ({roles})"
    for m in msgs:
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return False, "hay un mensaje vacío o sin texto"
    return True, None


def _analizar_conversacion(conversacion):
    """
    Lista de avisos encontrados (vacía si no hay ninguno). Solo informa --
    la interfaz decide qué hacer con las que tienen avisos, según el
    checkbox elegido al importar.
    """
    avisos = []
    es_valida, motivo = _validar_estructura(conversacion)
    if not es_valida:
        avisos.append(f"❌ Estructura inválida: {motivo}")
        return avisos  # sin estructura válida, no tiene sentido seguir analizando contenido

    for m in conversacion["messages"]:
        texto = m["content"]
        if "THOUGHT" in texto or "<thought>" in texto.lower():
            avisos.append(f"⚠️ Contiene THOUGHT en un mensaje de {m['role']}")
        if _parece_plantilla_sin_rellenar(texto):
            avisos.append(f"⚠️ Parece plantilla sin rellenar en un mensaje de {m['role']}")
        if _contiene_caracteres_cjk(texto):
            avisos.append(f"⚠️ Contiene caracteres CJK en un mensaje de {m['role']}")
        if m["role"] == "assistant" and _parece_cortada_a_medio_frase(texto):
            cola = texto.strip()[-40:]
            avisos.append(f"⚠️ Respuesta parece cortada a media frase: \"...{cola}\"")

    texto_completo = " ".join(m["content"] for m in conversacion["messages"])
    if _parece_ingles(texto_completo):
        avisos.append("⚠️ El conjunto de la conversación parece predominantemente en inglés")

    return avisos


def cargar_conversaciones_existentes():
    """ Igual que en incorporar_conversaciones_largas.py: compara la
    conversación COMPLETA, no solo el primer turno -- dos conversaciones
    que empiecen igual pero sigan distinto no son duplicadas entre sí. """
    existentes = set()
    if os.path.exists(RUTA_GENERALISTA):
        with open(RUTA_GENERALISTA, encoding="utf-8") as f:
            for linea in f:
                if linea.strip():
                    try:
                        data = json.loads(linea)
                        clave = tuple((m["role"], m["content"].strip()) for m in data.get("messages", []))
                        existentes.add(clave)
                    except Exception:
                        continue
    return existentes


def _leer_conversaciones(ruta):
    conversaciones = []
    lineas_invalidas = 0
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            if not linea.strip():
                continue
            try:
                conversaciones.append(json.loads(linea))
            except json.JSONDecodeError:
                lineas_invalidas += 1
    return conversaciones, lineas_invalidas


def previsualizar(archivo):
    if not archivo:
        return "⚠️ Sube un archivo .jsonl primero."

    ruta = archivo.name if hasattr(archivo, "name") else archivo
    if not os.path.exists(ruta):
        return f"❌ No se encontró el archivo: {ruta}"

    conversaciones, lineas_invalidas = _leer_conversaciones(ruta)
    if not conversaciones:
        return "❌ El archivo no contiene ninguna línea JSON válida."

    existentes = cargar_conversaciones_existentes()
    resumen = []
    n_limpias = n_con_avisos = n_duplicadas = 0

    for i, conv in enumerate(conversaciones, 1):
        clave = tuple((m.get("role"), (m.get("content") or "").strip()) for m in conv.get("messages", []))
        n_turnos = len(conv.get("messages", [])) // 2
        primera_pregunta = (conv["messages"][0]["content"][:70] if conv.get("messages") else "?")

        if clave in existentes:
            n_duplicadas += 1
            resumen.append(f"Conversación {i}: 🔁 ya existe en el dataset (duplicado exacto)")
            continue

        avisos = _analizar_conversacion(conv)
        if avisos:
            n_con_avisos += 1
            resumen.append(f"Conversación {i} ({n_turnos} turnos, \"{primera_pregunta}...\"):")
            for a in avisos:
                resumen.append(f"    {a}")
        else:
            n_limpias += 1
            resumen.append(f"Conversación {i} ({n_turnos} turnos, \"{primera_pregunta}...\"): ✅ sin avisos")

    cabecera = (
        f"📊 {len(conversaciones)} conversaciones en el archivo"
        + (f" ({lineas_invalidas} líneas con JSON inválido, ignoradas)" if lineas_invalidas else "")
        + f"\n   ✅ Limpias: {n_limpias}  |  ⚠️ Con avisos: {n_con_avisos}  |  🔁 Ya existentes: {n_duplicadas}\n\n"
        "Esto es solo vista previa -- nada se ha guardado todavía.\n\n"
    )
    return cabecera + "\n".join(resumen)


def importar(archivo, omitir_con_avisos):
    if not archivo:
        return "⚠️ Sube un archivo .jsonl primero.", None

    ruta = archivo.name if hasattr(archivo, "name") else archivo
    if not os.path.exists(ruta):
        return f"❌ No se encontró el archivo: {ruta}", None

    conversaciones, _ = _leer_conversaciones(ruta)
    existentes = cargar_conversaciones_existentes()
    a_escribir = []
    omitidas_estructura = omitidas_avisos = omitidas_duplicadas = 0

    for conv in conversaciones:
        es_valida, _motivo = _validar_estructura(conv)
        if not es_valida:
            omitidas_estructura += 1
            continue

        clave = tuple((m["role"], m["content"].strip()) for m in conv["messages"])
        if clave in existentes:
            omitidas_duplicadas += 1
            continue

        if omitir_con_avisos and _analizar_conversacion(conv):
            omitidas_avisos += 1
            continue

        existentes.add(clave)
        a_escribir.append(conv)

    if a_escribir:
        os.makedirs(os.path.dirname(RUTA_GENERALISTA), exist_ok=True)
        if os.path.exists(RUTA_GENERALISTA):
            marca = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(RUTA_GENERALISTA, f"{RUTA_GENERALISTA}.backup_antes_de_conversaciones_largas_{marca}")
        with open(RUTA_GENERALISTA, "a", encoding="utf-8") as f_out:
            for conv in a_escribir:
                f_out.write(json.dumps(conv, ensure_ascii=False) + "\n")

    resumen = (
        f"✅ {len(a_escribir)} conversaciones añadidas a {os.path.basename(RUTA_GENERALISTA)}.\n"
        f"   🔁 Omitidas por ser duplicados exactos: {omitidas_duplicadas}\n"
        f"   ❌ Omitidas por estructura inválida: {omitidas_estructura}\n"
        + (f"   ⚠️ Omitidas por tener avisos de calidad (filtro activado): {omitidas_avisos}\n" if omitir_con_avisos else
           "   ℹ️ Filtro de avisos DESACTIVADO -- se importaron también las que tenían avisos.\n")
    )
    return resumen, (RUTA_GENERALISTA if a_escribir else None)


def construir_interface():
    with gr.Blocks(title="El Cid v3 - Incorporar Conversaciones Largas", analytics_enabled=False) as demo:
        gr.Markdown("# 💬 Incorporar Conversaciones Multi-turno al Dataset Generalista")
        gr.Markdown(
            "Versión con interfaz de `incorporar_conversaciones_largas.py`, con filtros de "
            "seguridad y **vista previa obligatoria antes de guardar nada**. Acepta archivos "
            "`.jsonl` generados por `generar_conversaciones_largas_ollama_gui.py`, escritos a mano, "
            "o de cualquier otra fuente -- nunca se asume que el contenido ya viene limpio.\n\n"
            "**Filtros aplicados**: estructura (turnos alternados user/assistant), THOUGHT "
            "residual, plantillas sin rellenar, caracteres CJK inesperados, contenido "
            "predominantemente en inglés, y **respuestas cortadas a media frase** por límite de "
            "tokens (encontrado el 17 de septiembre de 2026 en una generación real: "
            "\"...concent\", cortada a mitad de la palabra 'concentran')."
        )

        archivo_input = gr.File(label="Archivo .jsonl de conversaciones", file_types=[".jsonl"])

        with gr.Row():
            btn_preview = gr.Button("🔍 Vista Previa (no guarda nada)")
            check_omitir_avisos = gr.Checkbox(
                label="Omitir automáticamente las que tengan avisos de calidad",
                value=True,
            )
            btn_importar = gr.Button("📥 Importar al Dataset Generalista", variant="primary")

        out_resultado = gr.Textbox(label="Resultado", lines=24)
        out_archivo = gr.File(label="Dataset actualizado", visible=True)

        btn_preview.click(previsualizar, inputs=[archivo_input], outputs=[out_resultado])
        btn_importar.click(importar, inputs=[archivo_input, check_omitir_avisos], outputs=[out_resultado, out_archivo])

    return demo


if __name__ == "__main__":
    app = construir_interface()
    app.queue().launch(share=False)
