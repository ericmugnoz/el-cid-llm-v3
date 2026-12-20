import os
import math
import torch
import numpy as np
import gradio as gr
import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, cargar_pesos_checkpoint

# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS Y DISPOSITIVOS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")

# CORREGIDO: antes solo comprobaba MPS/CPU, ignorando CUDA (mismo bug que
# ya se corrigió en el resto del proyecto).
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# CORREGIDO: antes -> tiktoken.get_encoding("gpt2") directo. Se usa el
# tokenizador centralizado de modelo.py para que sea el mismo en todo el
# proyecto (aunque aquí solo se use encode_ordinary sobre texto plano, sin
# tokens especiales, así que el resultado numérico no cambiaba con este bug
# en concreto — se corrige igualmente por consistencia).
enc = get_tokenizer()

# ==============================================================================
# 2. CARGA DEL MODELO — UNA SOLA VEZ AL ARRANCAR
# ==============================================================================
# CORREGIDO (bug de diseño, no un error que lance excepción): las dos
# funciones de diagnóstico (calcular_diagnostico_global y evaluar_texto_custom)
# volvían a crear el modelo Y a cargar los ~530M parámetros del checkpoint
# desde disco EN CADA CLIC del botón. Con un modelo de este tamaño eso es un
# desperdicio de tiempo notable si vas a lanzar varias evaluaciones seguidas
# (algo muy probable, ya que este panel está pensado para chequear progreso
# mientras entrenar_gui.py corre durante días). Ahora el modelo se carga UNA
# vez al arrancar el script, y se reutiliza. Hay un botón "🔄 Recargar
# Checkpoint" para releerlo del disco cuando quieras ver el progreso más
# reciente de un entrenamiento que sigue corriendo en otra terminal.
model = None
info_carga = "Sin cargar todavía."


def cargar_modelo():
    """
    Carga (o recarga) el modelo desde CHECKPOINT_PTH. Se usa tanto al
    arrancar el script como desde el botón de recarga manual.

    NOTA sobre uso concurrente con entrenar_gui.py: si lanzas este panel
    mientras un entrenamiento sigue guardando checkpoints al final de cada
    época (torch.save sobre el mismo archivo), existe una ventana de tiempo
    muy pequeña en la que este script podría intentar leer el .pth justo
    mientras se está escribiendo, y fallar con un error de carga. No es
    peligroso (no corrompe nada, solo falla esta lectura puntual) — si te
    pasa, simplemente espera unos segundos y pulsa "Recargar Checkpoint"
    de nuevo.
    """
    global model, info_carga

    if not os.path.exists(CHECKPOINT_PTH):
        model = None
        info_carga = "❌ No se encontró 'cerebro_el_cid_500M.pth' en la raíz del proyecto."
        return info_carga

    try:
        nuevo_modelo = ElCidV3(CONFIG_DEFAULT).to(device)
        # strict=False: permite leer checkpoints antiguos (pre-RoPE, con
        # `transformer.wpe.weight`) sin reventar — ver el aviso de migración
        # en modelo.py. Con un checkpoint ya entrenado desde cero con RoPE,
        # esto no debería reportar ninguna clave ignorada.
        faltantes, inesperadas = nuevo_modelo.load_state_dict(
            cargar_pesos_checkpoint(CHECKPOINT_PTH, device), strict=False
        )
        nuevo_modelo.eval()

        model = nuevo_modelo
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        avisos = []
        if inesperadas:
            avisos.append(f"claves ignoradas: {list(inesperadas)}")
        if faltantes:
            avisos.append(f"claves no encontradas en el checkpoint: {list(faltantes)}")
        sufijo = f" ⚠️ ({'; '.join(avisos)})" if avisos else ""
        info_carga = f"✅ Modelo cargado ({total_params:.1f}M params) en {device.upper()}{sufijo}"

    except Exception as e:
        # CORREGIDO (mismo patrón que chat_interface.py): si la carga falla,
        # se fuerza model = None explícitamente. Sin esto, `model` podría
        # quedar apuntando a una instancia con pesos ALEATORIOS (creada antes
        # de que fallara load_state_dict), y las funciones de diagnóstico
        # medirían la "calidad" de un modelo sin entrenar sin ningún aviso.
        model = None
        info_carga = f"❌ Error cargando el checkpoint: {e}"

    return info_carga


cargar_modelo()

# ==============================================================================
# 3. EVALUACIÓN GLOBAL EN EL DATASET BINARIO
# ==============================================================================
def calcular_diagnostico_global(num_muestras=10):
    """
    Toma N muestras aleatorias del dataset .bin para calcular la pérdida
    promedio (Loss) y la perplejidad real (PPL = e^Loss) del modelo.
    """
    if model is None:
        return f"❌ Modelo no disponible: {info_carga}", "N/A"

    total_params = sum(p.numel() for p in model.parameters()) / 1e6

    if not os.path.exists(DATOS_BIN):
        return f"✅ Modelo OK ({total_params:.1f}M params)", "Sin datos binarios (.bin) para evaluar."

    data = np.fromfile(DATOS_BIN, dtype=np.uint16)
    block_size = CONFIG_DEFAULT['block_size']

    if len(data) < block_size + 1:
        return f"✅ Modelo OK ({total_params:.1f}M params)", "Dataset demasiado corto para evaluar."

    losses = []
    with torch.no_grad():
        for _ in range(int(num_muestras)):
            max_idx = len(data) - block_size - 1
            ix = torch.randint(0, max_idx, (1,)).item()

            x = torch.from_numpy(data[ix:ix + block_size].astype(np.int64)).unsqueeze(0).to(device)
            y = torch.from_numpy(data[ix + 1:ix + 1 + block_size].astype(np.int64)).unsqueeze(0).to(device)

            _, loss = model(x, y)
            losses.append(loss.item())

    avg_loss = sum(losses) / len(losses)
    ppl = math.exp(avg_loss) if avg_loss < 20 else float('inf')

    res_info = (
        f"🧠 Parámetros Totales: {total_params:.2f}M\n"
        f"⚡ Dispositivo Activo: {device.upper()}\n"
        f"📚 Tokens en Cache: {len(data):,} tokens\n"
        f"🎯 Muestras Evaluadas: {num_muestras} bloques aleatorios"
    )

    res_ppl = (
        f"📉 Loss Promedio Real: {avg_loss:.4f}\n"
        f"📊 Perplejidad (PPL): {ppl:.2f}\n"
        f"🔍 Nivel de Incertidumbre: ~{int(ppl) if ppl != float('inf') else '∞'} opciones por token"
    )

    return res_info, res_ppl

# ==============================================================================
# 4. TEST DE COMPRENSIÓN EN FRASES PERSONALIZADAS
# ==============================================================================
def evaluar_texto_custom(texto_usuario):
    """
    Mide la pérdida y la perplejidad que le genera al modelo un texto arbitrario.
    """
    if not texto_usuario.strip():
        return "Escribe un texto para evaluar."

    if model is None:
        return f"❌ Modelo no disponible: {info_carga}"

    tokens = enc.encode_ordinary(texto_usuario)
    if len(tokens) < 2:
        return "El texto es demasiado corto (mínimo 2 tokens)."

    tokens = tokens[:CONFIG_DEFAULT['block_size']]
    x = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([tokens[1:]], dtype=torch.long, device=device)

    with torch.no_grad():
        _, loss = model(x, y)
        ppl = math.exp(loss.item()) if loss.item() < 20 else float('inf')

    return f"📝 Tokens analizados: {len(tokens)}\n📉 Loss del texto: {loss.item():.4f}\n📊 Perplejidad: {ppl:.2f}"

# ==============================================================================
# 5. INTERFAZ GRÁFICA (Gradio UI)
# ==============================================================================
with gr.Blocks(title="PANEL DE DIAGNÓSTICO DE EL CID V3", analytics_enabled=False) as demo:
    gr.Markdown("# 📊 PANEL DE DIAGNÓSTICO DE EL CID V3")
    gr.Markdown("Mide el rendimiento real del cerebro (`cerebro_el_cid_500M.pth`) sobre tus textos.")

    with gr.Row():
        lbl_estado_modelo = gr.Markdown(info_carga)
        btn_recargar = gr.Button("🔄 Recargar Checkpoint", variant="secondary")

    with gr.Tab("Diagnóstico Global"):
        muestras_slider = gr.Slider(1, 50, value=10, step=1, label="Número de Muestras Aleatorias")
        btn_diag = gr.Button("Ejecutar Diagnóstico Global", variant="primary")
        out_info = gr.Textbox(label="Información del Sistema", lines=4)
        out_ppl = gr.Textbox(label="Métricas de Pérdida (Loss)", lines=4)

        btn_diag.click(calcular_diagnostico_global, inputs=[muestras_slider], outputs=[out_info, out_ppl])

    with gr.Tab("Testear Frase"):
        txt_input = gr.Textbox(placeholder="Escribe un texto aquí...", label="Texto a evaluar")
        btn_test = gr.Button("Analizar Comprensión de Texto")
        txt_output = gr.Textbox(label="Resultado de Evaluación", lines=3)

        btn_test.click(evaluar_texto_custom, inputs=[txt_input], outputs=txt_output)

    btn_recargar.click(cargar_modelo, outputs=[lbl_estado_modelo])

if __name__ == "__main__":
    demo.launch(server_port=7888, inbrowser=True)
