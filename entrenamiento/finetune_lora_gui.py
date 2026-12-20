import os
import sys
import json
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import gradio as gr

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import modelo
from modelo import ElCidV3
from lora import aplicar_lora, congelar_todo_menos_lora, contar_parametros_entrenables, guardar_adaptador_lora, cargar_adaptador_lora

MODEL_PATH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")
DEFAULT_ADAPTER_PATH = os.path.join(BASE_DIR, "datos", "adaptadores", "adaptador_lora.pth")

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# NUEVO: igual que finetune_gui.py, permite forzar CPU con
# EL_CID_FORCE_DEVICE=cpu -- el mismo bug de MPS en el backward pass que
# afecta al ajuste fino completo también afecta a LoRA, ya que el
# mecanismo de retropropagación es el mismo, solo cambia qué parámetros
# reciben la actualización.
if os.environ.get("EL_CID_FORCE_DEVICE") == "cpu":
    DEVICE = "cpu"

# ==============================================================================
# DATASET SFT -- idéntico al de finetune_gui.py, sin cambios. El formato de
# los datos no depende de si el ajuste fino es completo o con LoRA.
# ==============================================================================
class ChatMLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples = []

        if not os.path.exists(jsonl_path):
            print(f"⚠️ Advertencia: No se encontró {jsonl_path}")
            return

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.samples.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        messages = item.get("messages", [])

        input_ids = []
        labels = []

        for msg in messages:
            role = str(msg.get("role", "")).lower().strip()
            content = str(msg.get("content", ""))

            header = f"<|im_start|>{role}\n"
            footer = "\n<|im_end|>\n"

            header_ids = self.tokenizer.encode(header, allowed_special="all")
            content_ids = self.tokenizer.encode(content, allowed_special="all")
            footer_ids = self.tokenizer.encode(footer, allowed_special="all")

            turn_ids = header_ids + content_ids + footer_ids

            if role == "assistant":
                turn_labels = ([-100] * len(header_ids)) + content_ids + footer_ids
            else:
                # Roles "user" y "system" enmascarados con -100 -- el modelo
                # aprende solo a generar las respuestas del asistente.
                turn_labels = [-100] * len(turn_ids)

            input_ids.extend(turn_ids)
            labels.extend(turn_labels)

        if len(input_ids) > self.max_len:
            input_ids = input_ids[:self.max_len]
            labels = labels[:self.max_len]

        if len(labels) == 0 or all(lbl == -100 for lbl in labels):
            labels = input_ids.copy()

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate_fn(batch):
    input_ids, labels = zip(*batch)
    pad_id = modelo.PAD_ID
    max_len = max(len(x) for x in input_ids)

    padded_inputs = torch.full((len(input_ids), max_len), pad_id, dtype=torch.long)
    padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)

    for i in range(len(input_ids)):
        padded_inputs[i, :len(input_ids[i])] = input_ids[i]
        padded_labels[i, :len(labels[i])] = labels[i]

    return padded_inputs, padded_labels


# ==============================================================================
# MOTOR DE AJUSTE FINO CON LoRA
# ==============================================================================
def ejecutar_finetuning_lora(jsonl_path, epochs, batch_size, grad_accum_steps, learning_rate, rango_lora, alpha_lora, ruta_adaptador_salida, progress=gr.Progress()):
    if not os.path.exists(MODEL_PATH):
        return f"❌ Error: No se encontró el checkpoint base '{MODEL_PATH}'."

    if not os.path.exists(jsonl_path):
        return f"❌ Error: No existe el dataset en '{jsonl_path}'."

    ruta_adaptador_salida = (ruta_adaptador_salida or "").strip() or DEFAULT_ADAPTER_PATH
    if not os.path.isabs(ruta_adaptador_salida):
        ruta_adaptador_salida = os.path.join(BASE_DIR, ruta_adaptador_salida)

    tokenizer = modelo.get_tokenizer()

    print(f"🧠 Cargando checkpoint base en {DEVICE}...")
    model = ElCidV3(modelo.CONFIG_DEFAULT)
    config = model.config
    block_size = config['block_size']
    vocab_size = config['vocab_size']

    # CRÍTICO: cargar los pesos base ANTES de aplicar LoRA. Si se aplicara
    # LoRA primero, los nombres de las capas envueltas (capa_original.weight
    # en vez de weight) no coincidirían con las claves del checkpoint,
    # rompiendo la carga.
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)

    print(f"🔧 Aplicando LoRA (r={rango_lora}, alpha={alpha_lora}) sobre todas las capas lineales...")
    # MEJORA (recomendación artículo técnico): antes solo se envolvían c_attn y c_proj
    # (proyecciones de atención). Ahora se incluyen también w1, w2 y w3 de SwiGLU (MLP),
    # cubriendo todas las capas lineales del modelo. Sube los parámetros entrenables de
    # ~1.7M (0.35%) a ~6.2M (~1.2%) -- todavía muy ligero, pero con más capacidad de
    # adaptación uniforme en todo el modelo, no solo en la atención.
    n_envueltas = aplicar_lora(model, r=int(rango_lora), alpha=int(alpha_lora),
                               nombres_capas=("c_attn", "c_proj", "w1", "w2", "w3"))
    congelar_todo_menos_lora(model)
    model.to(DEVICE)  # los nuevos parámetros LoRA se crean en CPU por defecto; moverlos también al dispositivo real
    model.train()

    entrenables, total = contar_parametros_entrenables(model)
    porcentaje = entrenables / total * 100

    dataset = ChatMLDataset(jsonl_path, tokenizer, max_len=block_size)
    if len(dataset) == 0:
        return "❌ Error: El dataset SFT está vacío o no es un JSONL válido."

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    # Solo se pasan al optimizador los parámetros con requires_grad=True --
    # es decir, únicamente lora_A y lora_B de cada capa envuelta. El resto
    # del modelo (530M de parámetros) permanece congelado y nunca recibe
    # una actualización de gradiente.
    parametros_entrenables = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parametros_entrenables, lr=learning_rate, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    total_steps = math.ceil(len(dataloader) / grad_accum_steps) * epochs
    current_step = 0
    log_history = []

    inicio_msg = [
        f"🚀 Iniciando ajuste fino con LoRA en dispositivo: {DEVICE}",
        f"🔧 LoRA: rango={rango_lora}, alpha={alpha_lora}, {n_envueltas} capas envueltas (atención + MLP completo)",
        f"📊 Parámetros entrenables: {entrenables:,} de {total:,} totales ({porcentaje:.3f}%) -- el resto permanece CONGELADO",
        f"📊 Muestras: {len(dataset)} | Épocas: {epochs} | LR: {learning_rate}",
        f"⚙️ Batch Size: {batch_size} | Gradient Accumulation Steps: {grad_accum_steps}",
        f"📦 Total de pasos a ejecutar: {total_steps}",
        f"💾 El adaptador se guardará en: {ruta_adaptador_salida}\n",
    ]
    for m in inicio_msg:
        print(m)
        log_history.append(m)

    optimizer.zero_grad()
    yield "\n".join(log_history)

    import time
    t_inicio = time.time()

    # NUEVO: contadores de diagnóstico, igual que en finetune_gui.py. Si el
    # bug de arriba (o cualquier otro parecido) volviera a hacer que TODOS
    # los ejemplos se salten, estos contadores lo delatan al final en vez de
    # dejar que se guarde un adaptador vacío en silencio.
    n_saltados_seq_corta = 0
    n_saltados_logits_corto = 0
    n_saltados_todo_enmascarado = 0
    n_ejemplos_con_backward = 0

    for epoch in range(epochs):
        accumulated_loss = 0.0

        for step, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

            if inputs.size(1) <= 1:
                n_saltados_seq_corta += 1
                continue

            # CORREGIDO (17 septiembre 2026) -- BUG CRÍTICO: antes se llamaba
            # `model(inputs)` SIN targets. En modelo.py, forward() sin targets
            # entra en modo inferencia y devuelve SOLO los logits de la última
            # posición, con forma (batch, 1, vocab). Eso hacía que la guarda
            # `if logits.size(1) <= 1: continue` de justo debajo fuera SIEMPRE
            # verdadera, y el bucle saltara TODOS los ejemplos, en todas las
            # épocas: ni optimizer.step(), ni progreso, ni yield se ejecutaban
            # jamás. El adaptador se guardaba con B=0 (tal cual se inicializa),
            # es decir, un adaptador que no cambia nada. Los dos adaptadores
            # "entrenados" antes de este arreglo (identidad y honestidad) daban
            # salidas byte a byte idénticas en probar_adaptador_lora.py -- la
            # prueba definitiva de que ninguno hacía nada.
            #
            # Se pasa targets=inputs igual que hace finetune_gui.py (que sí
            # funcionaba): así forward() devuelve logits de TODA la secuencia
            # (batch, T, vocab). La pérdida interna que calcula el modelo se
            # descarta (_) porque aquí se calcula abajo con la máscara -100
            # real de `targets`, que es distinta de `inputs`.
            outputs = model(inputs, targets=inputs)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs

            if logits.size(1) <= 1:
                n_saltados_logits_corto += 1
                continue

            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()

            flat_logits = shift_logits.view(-1, vocab_size)
            flat_targets = shift_targets.view(-1)

            if (flat_targets != -100).sum() == 0:
                n_saltados_todo_enmascarado += 1
                continue

            loss = criterion(flat_logits, flat_targets)
            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            accumulated_loss += loss.item()
            n_ejemplos_con_backward += 1

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
                torch.nn.utils.clip_grad_norm_(parametros_entrenables, 1.0)
                optimizer.step()
                optimizer.zero_grad()

                current_step += 1
                avg_accum_loss = accumulated_loss / grad_accum_steps
                ppl = math.exp(avg_accum_loss) if avg_accum_loss < 20 else float('inf')
                accumulated_loss = 0.0

                # Calcular tiempo transcurrido y estimación de tiempo restante
                t_ahora = time.time()
                seg_transcurridos = t_ahora - t_inicio
                seg_por_paso = seg_transcurridos / current_step
                pasos_restantes = total_steps - current_step
                seg_restantes = pasos_restantes * seg_por_paso
                min_restantes = int(seg_restantes // 60)
                seg_rest = int(seg_restantes % 60)

                # Barra de progreso en terminal (siempre visible aunque Gradio no actualice)
                pct = current_step / total_steps
                barra = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))
                linea_terminal = (
                    f"\r[{barra}] {pct*100:.1f}% "
                    f"Ep {epoch+1}/{epochs} Paso {current_step}/{total_steps} "
                    f"Loss:{avg_accum_loss:.4f} PPL:{ppl:.2f} "
                    f"~{min_restantes}m{seg_rest:02d}s restantes"
                )
                print(linea_terminal, end="", flush=True)

                prog_percent = min(1.0, pct)
                msg = (
                    f"Época {epoch+1}/{epochs} | Paso {current_step}/{total_steps} "
                    f"| {pct*100:.1f}% | Loss LoRA: {avg_accum_loss:.4f} | PPL: {ppl:.2f} "
                    f"| ~{min_restantes}m{seg_rest:02d}s restantes"
                )
                progress(prog_percent, desc=msg)
                log_history.append(msg)
                yield "\n".join(log_history[-40:])

    # NUEVO: diagnóstico final, igual que en finetune_gui.py. Un adaptador
    # "entrenado" con cero gradientes aplicados es indistinguible por fuera
    # de uno real (mismo tamaño en MB, mismo número de tensores, se guarda sin
    # error) -- la única forma de detectarlo es contar. Exactamente lo que
    # pasó con los dos primeros adaptadores del 17 de septiembre.
    diag_msg = (
        f"\n📋 Diagnóstico de los {n_ejemplos_con_backward + n_saltados_seq_corta + n_saltados_logits_corto + n_saltados_todo_enmascarado} ejemplos vistos "
        f"({len(dataset)} muestras x {epochs} épocas):"
        f"\n   - Con gradiente real (backward): {n_ejemplos_con_backward}"
        f"\n   - Pasos de optimizador aplicados: {current_step} de {total_steps}"
        f"\n   - Saltados por secuencia demasiado corta: {n_saltados_seq_corta}"
        f"\n   - Saltados por logits de una sola posición: {n_saltados_logits_corto}"
        f"\n   - Saltados por lote totalmente enmascarado: {n_saltados_todo_enmascarado}"
    )
    print(diag_msg)
    log_history.append(diag_msg)

    if current_step == 0 or n_ejemplos_con_backward == 0:
        error_msg = (
            f"\n❌ NO SE GUARDA EL ADAPTADOR: no se aplicó ni un solo paso de gradiente."
            f"\n   El adaptador resultante sería idéntico a su inicialización (B=0), es decir,"
            f"\n   NO cambiaría nada del modelo base -- guardarlo daría una falsa sensación de"
            f"\n   haber entrenado algo. Revisa el diagnóstico de arriba para ver por qué se"
            f"\n   saltaron todos los ejemplos."
        )
        print(error_msg)
        log_history.append(error_msg)
        yield "\n".join(log_history[-40:])
        return

    if n_saltados_logits_corto > 0:
        aviso = (
            f"\n⚠️  {n_saltados_logits_corto} ejemplos se saltaron por 'logits de una sola posición'."
            f"\n   Con el arreglo de targets=inputs esto debería ser 0. Si no lo es, revisa"
            f"\n   que modelo.forward() devuelva logits de toda la secuencia cuando recibe targets."
        )
        print(aviso)
        log_history.append(aviso)

    n_tensores = guardar_adaptador_lora(model, ruta_adaptador_salida)
    peso_mb = os.path.getsize(ruta_adaptador_salida) / (1024 * 1024)
    fin_msg = (
        f"\n✅ Ajuste fino con LoRA completado exitosamente."
        f"\n💾 Adaptador guardado ({n_tensores} tensores, {peso_mb:.2f} MB) en: {ruta_adaptador_salida}"
        f"\n   El checkpoint base ({os.path.basename(MODEL_PATH)}) NO se ha modificado -- este adaptador se carga por separado."
    )
    print(fin_msg)
    log_history.append(fin_msg)

    yield "\n".join(log_history[-40:])


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================
def construir_interface():
    with gr.Blocks(title="El Cid v3 - LoRA Fine-Tuning Studio") as demo:
        gr.Markdown("# 🧩 El Cid v3 - Ajuste Fino con LoRA")
        gr.Markdown(
            "A diferencia de `finetune_gui.py` (ajuste fino completo, modifica los 530M de "
            "parámetros), aquí el modelo base se **congela por completo** y solo se entrena "
            "un adaptador pequeño (~1,2% de los parámetros, cubriendo atención + MLP "
            "completo). El resultado es un archivo de adaptador de unos pocos MB, no un "
            "checkpoint completo de 5,7GB."
        )

        with gr.Row():
            with gr.Column(scale=1):
                txt_dataset = gr.Textbox(
                    label="Archivo de Dataset SFT (.jsonl)",
                    value=DEFAULT_DATASET_PATH
                )
                txt_adaptador = gr.Textbox(
                    label="Ruta de salida del adaptador (.pth)",
                    value=DEFAULT_ADAPTER_PATH
                )

                num_rango = gr.Slider(minimum=2, maximum=64, value=8, step=2, label="Rango LoRA (r)")
                num_alpha = gr.Slider(minimum=4, maximum=128, value=16, step=4, label="Alpha LoRA")

                num_epochs = gr.Slider(minimum=1, maximum=50, value=3, step=1, label="Épocas")
                num_batch_size = gr.Slider(minimum=1, maximum=16, value=1, step=1, label="Batch Size")
                num_grad_accum = gr.Slider(minimum=1, maximum=32, value=16, step=1, label="Gradient Accumulation Steps (batch virtual = batch_size × esto)")
                num_lr = gr.Number(label="Learning Rate", value=0.0002)

                gr.Markdown(
                    "*Nota: con LoRA se suele usar un learning rate más alto que en ajuste "
                    "fino completo (aquí 2e-4 en vez de 2e-5), ya que solo se está entrenando "
                    "un adaptador pequeño desde cero, no ajustando pesos ya entrenados.*"
                )

                btn_entrenar = gr.Button("🚀 Iniciar Ajuste Fino con LoRA", variant="primary")

            with gr.Column(scale=2):
                txt_console = gr.Textbox(label="Consola de Entrenamiento", lines=22, interactive=False)

        btn_entrenar.click(
            fn=ejecutar_finetuning_lora,
            inputs=[txt_dataset, num_epochs, num_batch_size, num_grad_accum, num_lr, num_rango, num_alpha, txt_adaptador],
            outputs=[txt_console]
        )

    return demo


if __name__ == "__main__":
    app = construir_interface()
    # CORREGIDO (17 septiembre 2026): faltaba .queue(). Sin esto, Gradio trata
    # una función generadora como una petición HTTP de pregunta-respuesta
    # normal -- espera a que termine POR COMPLETO antes de mandar nada al
    # navegador, descartando en silencio todos los "yield" intermedios. El
    # entrenamiento en sí funcionaba bien (por eso el resultado final siempre
    # salía correcto), pero la consola nunca mostraba progreso en directo.
    # Con .queue(), cada yield se envía al navegador en cuanto ocurre.
    app.queue().launch(share=False)
