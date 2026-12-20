"""
generar_conversaciones_largas_ollama_gui.py

Genera conversaciones MULTI-TURNO (2-4 intercambios usuario/asistente, con
continuidad real entre turnos) usando modelos locales de Ollama -- el
complemento de generar_dataset_ollama_gui.py, que solo produce pares
sueltos de un turno.

Por qué existe esto (17 de septiembre de 2026): se confirmó con evidencia
real en chat_cli.py que el modelo, al recibir un historial de conversación
con una respuesta ya generada, la repite sin importar la pregunta nueva --
nunca vio, ni una sola vez en su entrenamiento, ese patrón de contexto
multi-turno, porque el dataset generalista era 100% de un solo turno.
Los 14 ejemplos escritos a mano (dataset_conversaciones_largas_lote1.jsonl)
confirmaron el formato; este generador produce volumen real.

FORMATO ESPERADO DE CADA CONVERSACIÓN GENERADA:
    P1: <primera pregunta del usuario>
    R1: <primera respuesta>
    P2: <pregunta de SEGUIMIENTO -- debe partir de forma natural de lo que
         se acaba de responder, no ser un tema nuevo sin relación>
    R2: <segunda respuesta, que SÍ debe usar el contexto de R1>
    P3: <opcional, tercer turno>
    R3: <opcional>
    ---

Reglas del parser:
 - Como mínimo P1/R1/P2/R2 (2 turnos); P3/R3 y más son opcionales.
 - Cada campo puede ocupar varias líneas, igual que el parser P:/R: del
   resto del proyecto.
 - "---" cierra una conversación y empieza la siguiente.
 - Las líneas que empiezan por "#" se ignoran.

La salida se guarda directamente en formato JSONL (messages), NO en el
formato P:/R:/--- de texto plano que usa el resto del proyecto -- porque
ese formato no puede expresar varios turnos por entrada. Se importa
después con incorporar_conversaciones_largas.py, no con
ampliar_dataset_txt_gui.py.

Uso:
    python3 generar_conversaciones_largas_ollama_gui.py
"""
import os
import json
import re
import random
import time
from datetime import datetime

import gradio as gr

# CORREGIDO (17 septiembre 2026), dos veces en el mismo día:
#   1ª corrección: se cambió la librería 'ollama' por llamar_ollama_streaming()
#      (el mecanismo real del proyecto, vía requests).
#   2ª corrección (esta): al revisar generar_dataset_ollama_gui.py de verdad,
#      se descubrió que los PERFILES y nombres de modelo de la primera
#      versión de este script eran INVENTADOS -- no coincidían con los
#      reales del proyecto (ej. "gemma4:12b" no "gemma4", "deepseek-r1:14b"
#      no "phi4-reasoning", que ni siquiera existe en el proyecto real).
#      En vez de mantener una segunda copia que puede desincronizarse,
#      este script ahora IMPORTA directamente PERFILES, CATEGORIAS y
#      cargar_temas_desde_fuentes desde generar_dataset_ollama_gui.py --
#      un cambio de modelos ahí se refleja aquí automáticamente, sin
#      mantenimiento duplicado.
from generar_corpus_ollama import llamar_ollama_streaming
from generar_dataset_ollama_gui import (
    PERFILES, CATEGORIAS, cargar_temas_desde_fuentes,
    CARPETA_BANCOS_TEMAS, opciones_bancos_de_temas, resolver_archivo_de_etiqueta,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_SALIDA = os.path.join(BASE_DIR, "datos", "carpetas_datos", "conversaciones_largas_generadas")
os.makedirs(CARPETA_SALIDA, exist_ok=True)

RUTA_LOG = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "dataset_logs")
os.makedirs(RUTA_LOG, exist_ok=True)

RUTA_REGISTRO_TEMAS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "registro_temas_conversaciones_largas.json")


# ==============================================================================
# PARSER de conversaciones multi-turno (P1/R1/P2/R2/...)
# ==============================================================================
def parsear_conversaciones(texto):
    """
    Devuelve una lista de listas de tuplas [(pregunta, respuesta), ...] --
    una lista interna por conversación, con 2 a 4 turnos cada una.
    """
    conversaciones = []
    turnos_actuales = {}  # {1: {"P": [...], "R": [...]}, 2: {...}, ...}
    campo_actual = None  # ("P", n) o ("R", n)

    def cerrar_conversacion():
        turnos = []
        for n in sorted(turnos_actuales.keys()):
            p = "\n".join(turnos_actuales[n].get("P", [])).strip()
            r = "\n".join(turnos_actuales[n].get("R", [])).strip()
            if p and r:
                turnos.append((p, r))
        if len(turnos) >= 2:  # al menos 2 turnos para que cuente como multi-turno real
            conversaciones.append(turnos)

    patron_campo = re.compile(r"^(P|R)(\d+):\s*(.*)$")

    for linea_raw in texto.splitlines():
        linea = linea_raw.strip()
        if not linea:
            continue
        if linea.startswith("#"):
            continue
        if linea == "---":
            cerrar_conversacion()
            turnos_actuales = {}
            campo_actual = None
            continue

        m = patron_campo.match(linea)
        if m:
            tipo, num, resto = m.group(1), int(m.group(2)), m.group(3)
            turnos_actuales.setdefault(num, {})
            turnos_actuales[num][tipo] = [resto] if resto else []
            campo_actual = (tipo, num)
            continue

        if campo_actual:
            tipo, num = campo_actual
            turnos_actuales[num][tipo].append(linea_raw)

    cerrar_conversacion()
    return conversaciones


# ==============================================================================
# VALIDACIÓN de contenido (misma filosofía que generar_dataset_ollama_gui.py)
# ==============================================================================
def validar_conversacion(turnos):
    """ Devuelve (es_valida, motivo_si_no). """
    texto_completo = " ".join(p + " " + r for p, r in turnos)

    if "THOUGHT" in texto_completo or "<thought>" in texto_completo.lower():
        return False, "contiene THOUGHT (formato ya no usado en el proyecto)"

    if re.search(r"\b(the|and|what|how|why)\b", texto_completo.lower()) and len(re.findall(r"\b[a-zA-Z]+\b", texto_completo)) > 15:
        # Heurística simple: si aparecen varias palabras inglesas comunes,
        # probablemente el modelo respondió en inglés por error.
        pass  # aviso suave, no descarta -- revisar a mano si se repite mucho

    for p, r in turnos:
        if len(r) < 15:
            return False, f"respuesta demasiado corta ('{r[:30]}...')"
        if "[TEMA]" in r or "[PREGUNTA]" in r or "<respuesta" in r.lower():
            return False, "contiene un marcador de plantilla sin rellenar"

    # Comprobación de continuidad básica: la segunda pregunta no debería
    # ser idéntica o casi idéntica a la primera (señal de que el modelo no
    # generó un seguimiento real, solo repitió el patrón).
    if len(turnos) >= 2:
        p1, p2 = turnos[0][0].lower(), turnos[1][0].lower()
        palabras_1, palabras_2 = set(p1.split()), set(p2.split())
        if palabras_1 and palabras_2:
            solapamiento = len(palabras_1 & palabras_2) / min(len(palabras_1), len(palabras_2))
            if solapamiento > 0.85:
                return False, "la pregunta de seguimiento es casi idéntica a la primera (no hay continuidad real)"

    return True, None


# ==============================================================================
# CONSTRUCCIÓN DEL PROMPT
# ==============================================================================
def construir_prompt(perfil_nombre, instruccion_estilo, tema, n_turnos, forzar_comparacion=False, primer_turno_informal=False, forzar_correccion=False):
    # NUEVO (18 de septiembre de 2026): tres instrucciones añadidas tras
    # comparar rondas reales de chat_cli.py. La comparación explícita
    # (Madrid/Lisboa -> "¿cuál tiene más habitantes?") seguía fallando
    # igual con 469 conversaciones que con 236 -- confirma que no aparece
    # solo con más volumen genérico, hay que pedirla a propósito. Una
    # conversación que empieza con una pregunta mal escrita (sin tildes,
    # sin "¿") se quedaba "atascada" repitiendo ese primer error en TODOS
    # los turnos siguientes. Corrección de turno (el usuario se corrige a
    # sí mismo a mitad de conversación) es un patrón de diálogo real que
    # el dataset nunca había mostrado ni una sola vez.
    instruccion_comparacion = ""
    if forzar_comparacion and n_turnos >= 3:
        instruccion_comparacion = (
            "\nMUY IMPORTANTE: el ÚLTIMO turno de la conversación debe ser una pregunta que "
            "compare o relacione DOS cosas ya mencionadas en turnos anteriores (por ejemplo: "
            "'¿cuál de las dos es más...?', '¿en qué se parecen X e Y?', '¿cuál llegó primero?'). "
            "La respuesta del asistente a esa pregunta final debe comparar de verdad ambas cosas "
            "usando lo dicho antes -- NUNCA repetir sin más la respuesta de un turno anterior como "
            "si fuera la respuesta a la comparación.\n"
        )

    instruccion_informal = ""
    if primer_turno_informal:
        instruccion_informal = (
            "\nLa PRIMERA pregunta del usuario (P1) debe escribirse de forma informal, como "
            "alguien tecleando rápido en el móvil: sin tildes, sin signos de apertura (¿), "
            "quizás con alguna falta suelta. El asistente, aun así, debe entender la pregunta y "
            "responder con total normalidad y corrección -- nunca debe quedarse repitiendo la "
            "pregunta ni bloquearse por la redacción informal. El resto de la conversación "
            "(P2, P3...) puede escribirse ya con redacción normal.\n"
        )

    instruccion_correccion = ""
    if forzar_correccion and n_turnos >= 3:
        instruccion_correccion = (
            "\nMUY IMPORTANTE: en algún turno intermedio (NO el primero ni el último), el "
            "usuario debe corregirse a sí mismo sobre algo que dijo antes -- por ejemplo: "
            "'perdón, quise decir X, no Y' o 'espera, me equivoqué, en realidad era Z'. El "
            "asistente debe adaptar su respuesta al dato YA CORREGIDO, sin seguir usando ni "
            "mencionar el dato original incorrecto como si aún fuera válido.\n"
        )

    return f"""Genera UNA conversación completa de {n_turnos} turnos entre un usuario y un asistente de IA, en español, sobre este tema: "{tema}".

{instruccion_estilo}

REGLA MÁS IMPORTANTE: cada pregunta de seguimiento (P2, P3...) debe surgir de forma NATURAL de la respuesta anterior -- como haría una persona real que sigue la conversación, no un tema nuevo sin relación. Por ejemplo, si R1 menciona un dato concreto, P2 puede pedir más detalle sobre ese dato concreto, no cambiar de tema.
{instruccion_comparacion}{instruccion_informal}{instruccion_correccion}
Usa EXACTAMENTE este formato, sin nada de markdown, sin THOUGHT ni razonamiento intermedio -- solo la pregunta y la respuesta directa:

P1: <primera pregunta>
R1: <primera respuesta>
P2: <pregunta de seguimiento real, conectada con R1>
R2: <segunda respuesta>
{"P3: <tercera pregunta, conectada con R2>" if n_turnos >= 3 else ""}
{"R3: <tercera respuesta>" if n_turnos >= 3 else ""}
{"P4: <cuarta pregunta, conectada con R3>" if n_turnos >= 4 else ""}
{"R4: <cuarta respuesta>" if n_turnos >= 4 else ""}
---

Genera SOLO esa conversación, nada de texto antes ni después."""


def resolver_perfil_efectivo(perfil_nombre):
    """
    "Generalista / Mixto" no es una entrada real de PERFILES -- en
    generar_dataset_ollama_gui.py rota entre los tres perfiles fijos
    originales (Programador, Escritor, Científico), pensado para modelos
    objetivo más grandes que se benefician de más diversidad. Se replica
    el mismo criterio aquí, en vez de rotar entre los 8 perfiles.
    """
    if perfil_nombre == "Generalista / Mixto":
        return random.choice(["Programador", "Escritor", "Científico"])
    return perfil_nombre


# ==============================================================================
# GENERACIÓN
# ==============================================================================
def generar_lote(
    perfil_nombre,
    usar_bancos, bancos_seleccionados,
    usar_temas_escritos, temas_texto,
    usar_archivo, archivos_temas,
    modelo_elegido, modelos_extra_texto,
    n_conversaciones,
    prob_comparacion, prob_informal, prob_correccion,
    progress=gr.Progress(),
):
    # Las tres fuentes de temas son EXCLUYENTES: la primera activa (en este
    # orden de prioridad: bancos -> escritos a mano -> archivo) es la única
    # que se usa -- las otras se ignoran aunque tengan contenido, tal como
    # se pidió, en vez de combinarlas todas como hacía la versión anterior.
    if usar_bancos:
        rutas_bancos_elegidos = []
        for etiqueta in (bancos_seleccionados or []):
            nombre_archivo = resolver_archivo_de_etiqueta(etiqueta)
            if nombre_archivo:
                rutas_bancos_elegidos.append(os.path.join(CARPETA_BANCOS_TEMAS, nombre_archivo))
        temas = cargar_temas_desde_fuentes(rutas_bancos_elegidos, None, "")
        fuente_usada = f"bancos de temas ({len(bancos_seleccionados or [])} elegidos)"
    elif usar_temas_escritos:
        temas = cargar_temas_desde_fuentes(None, None, temas_texto)
        fuente_usada = "temas escritos a mano"
    elif usar_archivo:
        temas = cargar_temas_desde_fuentes(archivos_temas, None, "")
        fuente_usada = "archivo(s) subido(s)"
    else:
        return "⚠️ Activa una de las tres casillas de fuente de temas (bancos, escritos a mano, o archivo).", None

    if not temas:
        return f"⚠️ La fuente elegida ({fuente_usada}) no tiene ningún tema válido.", None

    # Resolución del modelo: "Todos (rotativo)" (el valor por defecto) rota
    # entre los modelos de la categoría del perfil, igual que siempre;
    # elegir un modelo concreto de la lista lo fija para toda la tanda.
    modelos_extra = [m.strip() for m in (modelos_extra_texto or "").splitlines() if m.strip()]

    conversaciones_validas = []
    descartadas = 0
    log_lineas = [f"📌 Fuente de temas: {fuente_usada} ({len(temas)} temas disponibles)"]

    for i in range(n_conversaciones):
        tema = random.choice(temas)
        perfil_efectivo = resolver_perfil_efectivo(perfil_nombre)
        datos_perfil = PERFILES[perfil_efectivo]
        categoria = datos_perfil["categoria"]
        instruccion_estilo = datos_perfil["instruccion_persona"]

        if modelo_elegido and modelo_elegido != "Todos (rotativo)":
            modelo = modelo_elegido
        else:
            modelos_disponibles = list(CATEGORIAS[categoria]["modelos"])
            for m in modelos_extra:
                if m not in modelos_disponibles:
                    modelos_disponibles.append(m)
            modelo = random.choice(modelos_disponibles)

        n_turnos = random.choice([2, 2, 3, 3, 4])  # más peso a 2-3 turnos, algo de 4
        # Las tres probabilidades llegan de la interfaz (0-100), se usan
        # como fracción 0-1. Los tres patrones solo tienen efecto real con
        # 3+ turnos (necesitan al menos un turno intermedio de sobra).
        forzar_comparacion = n_turnos >= 3 and random.random() < (prob_comparacion / 100)
        primer_turno_informal = random.random() < (prob_informal / 100)
        forzar_correccion = n_turnos >= 3 and random.random() < (prob_correccion / 100)
        prompt = construir_prompt(perfil_efectivo, instruccion_estilo, tema, n_turnos, forzar_comparacion, primer_turno_informal, forzar_correccion)

        # Una conversación de varios turnos necesita más tokens que un solo
        # par P:/R: -- se escala aproximadamente 400 tokens por turno,
        # con un mínimo razonable de 900 para que no se corte con 2 turnos.
        num_tokens = max(900, n_turnos * 400)

        texto_generado = None
        try:
            for evento in llamar_ollama_streaming(modelo, prompt, num_tokens=num_tokens, temperatura=0.85, timeout_segundos=180):
                if evento["tipo"] == "completo":
                    texto_generado = evento["texto"]
        except Exception as e:
            log_lineas.append(f"❌ Tema '{tema}' con {modelo}: error de Ollama -- {e}. ¿Está instalado? (ollama list)")
            progress((i + 1) / n_conversaciones)
            continue

        if texto_generado is None:
            log_lineas.append(f"⚠️ Tema '{tema}' con {modelo}: no se recibió texto completo de Ollama.")
            progress((i + 1) / n_conversaciones)
            continue

        conversaciones = parsear_conversaciones(texto_generado)
        if not conversaciones:
            descartadas += 1
            log_lineas.append(f"⚠️ Tema '{tema}' con {modelo} (perfil {perfil_efectivo}): no se pudo parsear ninguna conversación válida.")
            progress((i + 1) / n_conversaciones)
            continue

        for turnos in conversaciones:
            es_valida, motivo = validar_conversacion(turnos)
            if not es_valida:
                descartadas += 1
                log_lineas.append(f"⚠️ Descartada (tema '{tema}', {modelo}, perfil {perfil_efectivo}): {motivo}")
                continue
            conversaciones_validas.append({
                "messages": [
                    msg
                    for p, r in turnos
                    for msg in ({"role": "user", "content": p}, {"role": "assistant", "content": r})
                ]
            })
            marcas = []
            if forzar_comparacion:
                marcas.append("comparación forzada")
            if primer_turno_informal:
                marcas.append("P1 informal")
            if forzar_correccion:
                marcas.append("corrección forzada")
            sufijo_marcas = f" [{', '.join(marcas)}]" if marcas else ""
            log_lineas.append(f"✅ Tema '{tema}' con {modelo} (perfil {perfil_efectivo}): {len(turnos)} turnos generados y válidos.{sufijo_marcas}")

        progress((i + 1) / n_conversaciones, desc=f"{i+1}/{n_conversaciones} tandas procesadas")

    if not conversaciones_validas:
        return "❌ No se generó ninguna conversación válida. Revisa el log:\n\n" + "\n".join(log_lineas), None

    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_salida = os.path.join(CARPETA_SALIDA, f"conversaciones_largas_{perfil_nombre.replace(' ', '_').replace('/', '')}_{marca}.jsonl")
    with open(ruta_salida, "w", encoding="utf-8") as f:
        for c in conversaciones_validas:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    n_turnos_totales = sum(len(c["messages"]) // 2 for c in conversaciones_validas)
    resumen = (
        f"✅ {len(conversaciones_validas)} conversaciones válidas generadas ({n_turnos_totales} turnos de usuario en total).\n"
        f"⚠️ {descartadas} descartadas por validación o error de parseo.\n"
        f"💾 Guardado en: {ruta_salida}\n\n"
        f"Para incorporarlas al dataset generalista:\n"
        f"   python3 incorporar_conversaciones_largas.py {os.path.relpath(ruta_salida, BASE_DIR)}\n\n"
        f"--- Log detallado ---\n" + "\n".join(log_lineas[-60:])
    )
    return resumen, ruta_salida


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
def construir_interface():
    with gr.Blocks(title="El Cid v3 - Generador de Conversaciones Largas", analytics_enabled=False) as demo:
        gr.Markdown("# 💬 Generador de Conversaciones Multi-turno (Ollama)")
        gr.Markdown(
            "Complementa a `generar_dataset_ollama_gui.py` -- en vez de pares sueltos P:/R:, "
            "genera conversaciones completas de 2 a 4 turnos, con preguntas de seguimiento que "
            "parten del contexto de la respuesta anterior. Pensado para corregir la limitación "
            "confirmada el 17 de septiembre de 2026: el dataset generalista era 100% de un solo "
            "turno, y el modelo nunca aprendió a usar el historial de conversación.\n\n"
            "La salida se guarda en `.jsonl` (no en `.txt`), porque el formato P:/R:/--- del resto "
            "del proyecto no puede expresar varios turnos por entrada. Se importa después con "
            "`incorporar_conversaciones_largas.py`, no con `ampliar_dataset_txt_gui.py`."
        )

        with gr.Row():
            with gr.Column(scale=1):
                # 1. PERFIL, primero de todo.
                dropdown_perfil = gr.Dropdown(
                    label="1. Perfil",
                    choices=list(PERFILES.keys()) + ["Generalista / Mixto"],
                    value="Cotidiano",
                )

                gr.Markdown(
                    "### 2. Fuente de temas\n"
                    "Activa **una sola** casilla -- si hay varias marcadas, se usa la de más arriba "
                    "en este orden de prioridad, y las demás se ignoran aunque tengan contenido."
                )

                check_usar_bancos = gr.Checkbox(label="📂 Usar bancos de temas", value=True)
                with gr.Row():
                    dropdown_bancos = gr.Dropdown(
                        label="Elige qué bancos usar (varios a la vez está bien -- sus temas se combinan)",
                        choices=opciones_bancos_de_temas(),
                        multiselect=True,
                    )
                    btn_actualizar_bancos = gr.Button("🔄", size="sm", scale=0)

                check_usar_temas_escritos = gr.Checkbox(label="✏️ Usar temas escritos a mano", value=False)
                txt_temas = gr.Textbox(
                    label="Temas (uno por línea)",
                    lines=6,
                    placeholder="mudarme de ciudad\naprender a cocinar\nelegir un seguro de coche\n...",
                )

                check_usar_archivo = gr.Checkbox(label="📄 Usar archivo(s) subido(s)", value=False)
                archivo_temas = gr.File(
                    label="Archivo(s) .txt de temas (uno por línea)",
                    file_types=[".txt"],
                    file_count="multiple",
                )

                # Las tres casillas se comportan como un grupo exclusivo: activar
                # una desactiva las otras dos automáticamente -- implementado a
                # mano con .change() porque se pidió específicamente que fueran
                # casillas (Checkbox), no un grupo de opción única (Radio), que
                # tendría esta exclusividad de serie sin necesitar este cableado.
                check_usar_bancos.change(
                    lambda v: (gr.Checkbox(value=False), gr.Checkbox(value=False)) if v else (gr.Checkbox(), gr.Checkbox()),
                    inputs=[check_usar_bancos],
                    outputs=[check_usar_temas_escritos, check_usar_archivo],
                )
                check_usar_temas_escritos.change(
                    lambda v: (gr.Checkbox(value=False), gr.Checkbox(value=False)) if v else (gr.Checkbox(), gr.Checkbox()),
                    inputs=[check_usar_temas_escritos],
                    outputs=[check_usar_bancos, check_usar_archivo],
                )
                check_usar_archivo.change(
                    lambda v: (gr.Checkbox(value=False), gr.Checkbox(value=False)) if v else (gr.Checkbox(), gr.Checkbox()),
                    inputs=[check_usar_archivo],
                    outputs=[check_usar_bancos, check_usar_temas_escritos],
                )
                btn_actualizar_bancos.click(
                    lambda: gr.Dropdown(choices=opciones_bancos_de_temas()),
                    outputs=[dropdown_bancos],
                )

                gr.Markdown("### 3. Modelo")
                dropdown_modelo = gr.Dropdown(
                    label="Modelo concreto (opcional)",
                    choices=["Todos (rotativo)"] + sorted({m for datos_cat in CATEGORIAS.values() for m in datos_cat["modelos"]}),
                    value="Todos (rotativo)",
                )
                txt_modelos_extra = gr.Textbox(
                    label="➕ Modelos extra instalados (uno por línea, se añaden al selector de arriba)",
                    placeholder="llama3.2:3b\nphi4:latest\n...",
                    lines=2,
                )

                def _actualizar_modelos(modelos_extra_texto):
                    base = ["Todos (rotativo)"] + sorted({m for datos_cat in CATEGORIAS.values() for m in datos_cat["modelos"]})
                    extras = [m.strip() for m in (modelos_extra_texto or "").splitlines() if m.strip()]
                    return gr.Dropdown(choices=base + [m for m in extras if m not in base])

                txt_modelos_extra.change(_actualizar_modelos, inputs=[txt_modelos_extra], outputs=[dropdown_modelo])

                num_conversaciones = gr.Slider(minimum=1, maximum=100, value=10, step=1, label="Número de conversaciones a generar")

                gr.Markdown(
                    "### 4. Patrones de diálogo a forzar (18 sept. 2026)\n"
                    "Encontrado el 18 de septiembre: doblar el volumen de conversaciones (236→469) "
                    "no mejoró nada la comparación entre turnos -- confirma que un patrón que nunca "
                    "aparece no se aprende solo con más cantidad de lo mismo. Ajusta qué porcentaje "
                    "de las conversaciones fuerza cada patrón explícitamente; 0% lo desactiva."
                )
                slider_prob_comparacion = gr.Slider(
                    minimum=0, maximum=100, value=35, step=5,
                    label="% que fuerza comparación explícita entre dos turnos anteriores (solo en conversaciones de 3+ turnos)",
                )
                slider_prob_informal = gr.Slider(
                    minimum=0, maximum=100, value=25, step=5,
                    label="% con primer turno escrito de forma informal (sin tildes, sin '¿') -- el asistente debe responder bien igual",
                )
                slider_prob_correccion = gr.Slider(
                    minimum=0, maximum=100, value=20, step=5,
                    label="% con corrección de turno (el usuario se corrige a mitad de conversación, solo en 3+ turnos)",
                )

                btn_generar = gr.Button("🚀 Generar conversaciones", variant="primary")

            with gr.Column(scale=2):
                out_resultado = gr.Textbox(label="Resultado", lines=24)
                out_archivo = gr.File(label="Archivo .jsonl generado", visible=True)

        btn_generar.click(
            generar_lote,
            inputs=[
                dropdown_perfil,
                check_usar_bancos, dropdown_bancos,
                check_usar_temas_escritos, txt_temas,
                check_usar_archivo, archivo_temas,
                dropdown_modelo, txt_modelos_extra,
                num_conversaciones,
                slider_prob_comparacion, slider_prob_informal, slider_prob_correccion,
            ],
            outputs=[out_resultado, out_archivo],
        )

    return demo


if __name__ == "__main__":
    app = construir_interface()
    app.queue().launch(share=False)
