import os
import sys
import json
import math
import random
import shutil
import time
import copy
from contextlib import nullcontext
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import gradio as gr

# ==============================================================================
# 1. ENTORNO E IMPORTACIÓN DE LA ARQUITECTURA (modelo.py)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

try:
    import modelo
    if hasattr(modelo, "ElCidV3"):
        ElCidLM = getattr(modelo, "ElCidV3")
    elif hasattr(modelo, "ElCidLM"):
        ElCidLM = getattr(modelo, "ElCidLM")
    else:
        raise AttributeError("No se encontró la clase 'ElCidV3' ni 'ElCidLM' en modelo.py")
    # CORREGIDO: se ha eliminado la búsqueda de `modelo.ElCidConfig`.
    # Esa clase nunca existió en modelo.py (era código muerto que siempre
    # devolvía None con getattr(..., None) y caía al `else`), así que la
    # quitamos para no sugerir una API que no existe. La configuración real
    # del modelo es el diccionario `modelo.CONFIG_DEFAULT`.
except Exception as e:
    raise ImportError(f"❌ Error al cargar 'modelo.py': {e}")

from preguntas_prueba_fijas import PREGUNTAS_PRUEBA

MODEL_PATH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")

# NUEVO: permite forzar CPU con una variable de entorno, ej.:
#   EL_CID_FORCE_DEVICE=cpu python3 finetune_gui.py
# Necesario tras encontrar un bug real y sin resolver de PyTorch en el
# backend MPS de Apple Silicon: scaled_dot_product_attention con este
# modelo a tamaño completo provoca un "bus error" a nivel de sistema
# operativo (no capturable desde Python) -- ver diagnostico_checkpoint.py
# para la investigación completa que lo confirmó. Con CPU forzado, todo
# funciona correctamente, solo que más despacio que con aceleración MPS.
_device_forzado = os.environ.get("EL_CID_FORCE_DEVICE", "").strip().lower()

if _device_forzado in ("cuda", "mps", "cpu"):
    DEVICE = _device_forzado
elif torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# ==============================================================================
# 2. DATASET SFT CON MÁSCARA DE PÉRDIDA ROBUSTA (-100) Y GARANTÍA ANTI-VACÍO
# ==============================================================================
class ChatMLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        # NUEVO: se guardan las muestras ya TOKENIZADAS (input_ids, labels),
        # no el JSON crudo -- dos beneficios:
        #   1. Se tokeniza una sola vez, no en cada acceso de __getitem__.
        #      Con shuffle=True, el DataLoader llama a __getitem__ en cada
        #      época -- antes, esto retokenizaba el mismo texto una y otra
        #      vez, trabajo repetido sin ninguna necesidad.
        #   2. Permite DESCARTAR aquí, de forma limpia, cualquier muestra
        #      que tras truncar por max_len se quede sin ninguna etiqueta
        #      entrenable -- ver la corrección más abajo.
        self.muestras_procesadas = []
        muestras_descartadas_sin_etiquetas = 0

        if not os.path.exists(jsonl_path):
            print(f"⚠️ Advertencia: No se encontró {jsonl_path}")
            return

        lineas_json_validas = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        lineas_json_validas.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        for item in lineas_json_validas:
            messages = item.get("messages", [])

            input_ids = []
            labels = []

            for msg in messages:
                role = str(msg.get("role", "")).lower().strip()
                content = str(msg.get("content", ""))

                header = f"<|im_start|>{role}\n"
                footer = "\n<|im_end|>\n"

                # CORREGIDO: self.tokenizer ahora es modelo.get_tokenizer(), que sí
                # reconoce "<|im_start|>" / "<|im_end|>" como tokens especiales
                # (ids 50257 / 50258) en vez de trocearlos como texto BPE normal.
                header_ids = self.tokenizer.encode(header, allowed_special="all")
                content_ids = self.tokenizer.encode(content, allowed_special="all")
                footer_ids = self.tokenizer.encode(footer, allowed_special="all")

                turn_ids = header_ids + content_ids + footer_ids

                if role == "assistant":
                    # Solo el contenido del asistente contribuye a la pérdida --
                    # el header (<|im_start|>assistant\n) se enmascara también.
                    turn_labels = ([-100] * len(header_ids)) + content_ids + footer_ids
                else:
                    # Roles "user" y "system" se enmascaran completamente con -100:
                    # el modelo aprende a GENERAR respuestas, no a predecir las
                    # preguntas ni el system prompt que las acompaña.
                    turn_labels = [-100] * len(turn_ids)

                input_ids.extend(turn_ids)
                labels.extend(turn_labels)

            if len(input_ids) > self.max_len:
                input_ids = input_ids[:self.max_len]
                labels = labels[:self.max_len]

            # CORREGIDO (prevención, no parche): antes, si la muestra se
            # quedaba sin ninguna etiqueta entrenable tras truncar (ej. una
            # conversación tan larga que el turno del asistente queda fuera
            # de max_len), se usaba `labels = input_ids.copy()` como
            # respaldo -- eso entrena al modelo a predecir también el texto
            # del USUARIO, no solo las respuestas del asistente, un
            # comportamiento espurio que nadie pidió enseñar. La prevención
            # correcta es DESCARTAR la muestra: mejor tener una muestra
            # menos que enseñar un hábito equivocado.
            if len(labels) == 0 or all(lbl == -100 for lbl in labels):
                muestras_descartadas_sin_etiquetas += 1
                continue

            self.muestras_procesadas.append((
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long),
            ))

        if muestras_descartadas_sin_etiquetas:
            print(
                f"⚠️  {muestras_descartadas_sin_etiquetas} muestra(s) descartadas: "
                f"tras truncar a {max_len} tokens, se quedaban sin ninguna respuesta "
                f"del asistente que entrenar. Considera acortar esas conversaciones "
                f"o revisar si max_len es demasiado pequeño para tu dataset."
            )

    def __len__(self):
        return len(self.muestras_procesadas)

    def __getitem__(self, idx):
        return self.muestras_procesadas[idx]

def collate_fn(batch):
    input_ids, labels = zip(*batch)
    # CORREGIDO: se usa modelo.PAD_ID en vez de un "50256" hardcodeado suelto,
    # para que el id de padding esté definido en un único sitio del proyecto.
    pad_id = modelo.PAD_ID

    max_len = max(len(x) for x in input_ids)

    padded_inputs = torch.full((len(input_ids), max_len), pad_id, dtype=torch.long)
    padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)

    for i in range(len(input_ids)):
        padded_inputs[i, :len(input_ids[i])] = input_ids[i]
        padded_labels[i, :len(labels[i])] = labels[i]

    return padded_inputs, padded_labels

# ==============================================================================
# PRECISIÓN MIXTA (bf16) -- decidida por MEDICIÓN real con lotes de este
# mismo dataset, no asumida por el tipo de dispositivo. Mismo principio que
# ya usa motor_entrenamiento.py, adaptado aquí a los lotes reales de
# ajuste fino (longitud variable, con padding), en vez de a las ventanas
# de tamaño fijo del preentrenamiento.
# ==============================================================================
AMP_DTYPE = torch.bfloat16
N_PASOS_PRUEBA_PRECISION = 3


def _elegir_precision(model, optimizer, dataloader, criterion, vocab_size, device):
    """
    Prueba unos pocos pasos reales CON y SIN precisión mixta bf16, y
    devuelve (usar_amp: bool, mensaje: str) según cuál resultó más rápida
    de verdad en este hardware -- nunca se asume que "CUDA implica bf16
    más rápido" o "MPS implica que no", se mide con el modelo y los datos
    reales de esta sesión de ajuste fino.

    Si el dataloader no tiene suficientes lotes para la prueba, o algo
    falla al medir, se cae de vuelta a NO usar precisión mixta -- opción
    más conservadora y segura por defecto.
    """
    if device not in ("cuda", "mps"):
        return False, "Precisión mixta: no aplica en CPU, se entrena en fp32."

    lotes_prueba = []
    it = iter(dataloader)
    try:
        for _ in range(N_PASOS_PRUEBA_PRECISION + 1):  # +1 de calentamiento
            lotes_prueba.append(next(it))
    except StopIteration:
        pass

    if len(lotes_prueba) < 2:
        return False, "Precisión mixta: dataset demasiado pequeño para medir con fiabilidad, se usa fp32."

    # CRÍTICO: la medición hace pasos de entrenamiento REALES (backward +
    # optimizer.step()) para que el tiempo medido sea representativo -- eso
    # significa que, sin esto, dejaría el modelo entrenado unos pasos con
    # datos de prueba antes de que el entrenamiento real ni siquiera
    # empezara. Se guarda el estado exacto de antes y se restaura después,
    # para que la medición no deje ningún rastro real -- mismo patrón que
    # ya usa motor_entrenamiento.py para esto mismo.
    estado_modelo_previo = copy.deepcopy(model.state_dict())
    estado_optimizer_previo = copy.deepcopy(optimizer.state_dict())

    def sincronizar():
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    def medir(usar_amp):
        ctx = torch.autocast(device_type=device, dtype=AMP_DTYPE) if usar_amp else nullcontext()
        # Primer lote como calentamiento (compilación de kernels), no se mide
        inputs, targets = lotes_prueba[0]
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        with ctx:
            # CORREGIDO (mismo bug de raíz que en el bucle real de
            # entrenamiento): pasar 'inputs' como 'targets' fuerza que
            # modelo.py devuelva logits de la secuencia COMPLETA, no solo
            # del último token -- sin esto, logits.size(1) siempre vale 1,
            # y el "targets[..., 1:]" de la siguiente línea produce el
            # desajuste real visto: "Expected input batch_size (0) to
            # match target batch_size (...)".
            logits, _ = model(inputs, targets=inputs)
            loss = criterion(logits[..., :-1, :].contiguous().view(-1, vocab_size), targets[..., 1:].contiguous().view(-1))
        loss.backward()
        optimizer.step()
        sincronizar()

        t0 = time.time()
        for inputs, targets in lotes_prueba[1:]:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            with ctx:
                logits, _ = model(inputs, targets=inputs)
                loss = criterion(logits[..., :-1, :].contiguous().view(-1, vocab_size), targets[..., 1:].contiguous().view(-1))
            loss.backward()
            optimizer.step()
        sincronizar()
        return time.time() - t0

    try:
        tiempo_sin_amp = medir(usar_amp=False)
        tiempo_con_amp = medir(usar_amp=True)
    except Exception as e:
        model.load_state_dict(estado_modelo_previo)
        optimizer.load_state_dict(estado_optimizer_previo)
        return False, f"Precisión mixta: no se pudo medir ({e}), se usa fp32 por seguridad."

    # Restaurar SIEMPRE, tanto si la medición tuvo éxito como si no -- los
    # pasos de prueba nunca deben dejar rastro en los pesos reales.
    model.load_state_dict(estado_modelo_previo)
    optimizer.load_state_dict(estado_optimizer_previo)

    if tiempo_con_amp < tiempo_sin_amp:
        mejora = (tiempo_sin_amp / tiempo_con_amp - 1) * 100
        return True, f"Precisión mixta (bf16): SÍ, medida ~{mejora:.0f}% más rápida en este hardware."
    else:
        return False, "Precisión mixta (bf16): medida más lenta o igual aquí, se usa fp32."


def _guardar_checkpoint_seguro(model, motivo):
    """
    Escritura atómica del checkpoint (temporal + os.replace()), reutilizada
    tanto para los guardados periódicos como para el guardado final -- un
    único sitio con la lógica de guardado seguro, en vez de duplicarla.
    Devuelve (exito: bool, mensaje: str).
    """
    ruta_temporal = f"{MODEL_PATH}.tmp_guardando"
    try:
        torch.save(model.state_dict(), ruta_temporal)
        os.replace(ruta_temporal, MODEL_PATH)
        return True, f"💾 Checkpoint guardado ({motivo})."
    except Exception as e:
        if os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)
        return False, f"❌ Error al guardar el checkpoint ({motivo}): {e}"


# ==============================================================================
# 3. MOTOR DE ENTRENAMIENTO CON REGISTRO EXPLÍCITO EN CONSOLA
# ==============================================================================
def ejecutar_finetuning(jsonl_path, epochs, batch_size, grad_accum_steps, learning_rate, progress=gr.Progress()):
    if not os.path.exists(MODEL_PATH):
        return f"❌ Error: No se encontró el checkpoint base '{MODEL_PATH}'."

    if not os.path.exists(jsonl_path):
        return f"❌ Error: No existe el dataset en '{jsonl_path}'."

    # NUEVO (petición explícita: "si no se pierde todo"): hasta ahora, todo
    # el progreso del ajuste fino solo vivía en la consola de Gradio, en
    # memoria -- si se cerraba la ventana, se cortaba el proceso, o
    # simplemente se perdía el scroll, no quedaba ningún rastro real que
    # estudiar después (ni para depurar un fallo, ni para los libros). Cada
    # ejecución escribe ahora su propio archivo de log desde el primer
    # mensaje (incluida la copia de seguridad, más abajo), con marca de
    # tiempo en el nombre para no pisar el de una ejecución anterior --
    # útil especialmente en días con varios intentos seguidos.
    log_history = []
    CARPETA_LOGS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "dataset_logs")
    os.makedirs(CARPETA_LOGS, exist_ok=True)
    ruta_log_archivo = os.path.join(
        CARPETA_LOGS, f"finetune_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    )

    def registrar(mensaje):
        """ Imprime, guarda en el historial de la interfaz, Y escribe a archivo de inmediato (flush) -- para no perder nada si el proceso se corta a mitad. """
        print(mensaje)
        log_history.append(mensaje)
        try:
            with open(ruta_log_archivo, "a", encoding="utf-8") as f:
                f.write(mensaje + "\n")
                f.flush()
        except OSError:
            pass  # el log a archivo es una comodidad extra, un fallo aquí no debe detener el entrenamiento

    registrar(f"📝 Log de esta ejecución: {ruta_log_archivo}")

    # NUEVO (seguridad): copia de seguridad del checkpoint ORIGINAL antes de
    # tocar nada. Sin esto, un ajuste fino que sale mal (perdida que se
    # dispara, dataset problematico, corte a mitad de guardar) sobrescribe
    # el checkpoint preentrenado sin ninguna forma de recuperarlo -- y ese
    # checkpoint representa dias de computo real, no algo trivial de repetir.
    timestamp_backup = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ruta_backup = f"{MODEL_PATH}.backup_antes_de_finetune_{timestamp_backup}"
    try:
        shutil.copy2(MODEL_PATH, ruta_backup)
        registrar(f"💾 Copia de seguridad del checkpoint original: {ruta_backup}")
    except Exception as e:
        return f"❌ No se pudo hacer la copia de seguridad antes de empezar: {e}. Cancelado por seguridad."

    # CORREGIDO (bug del tokenizador): antes -> tiktoken.get_encoding("gpt2") a pelo.
    tokenizer = modelo.get_tokenizer()

    # CORREGIDO (bug principal): antes -> model = ElCidLM(); config = getattr(model, "config", None)
    # y luego block_size/vocab_size se leían con getattr() sobre un DICCIONARIO,
    # lo cual nunca funciona (los dicts no exponen sus claves como atributos).
    # Eso hacía que SIEMPRE se usaran los valores por defecto equivocados
    # (block_size=512, vocab_size=50257) en vez de los reales (1024, 50259),
    # y provocaba un RuntimeError al hacer `.view(-1, vocab_size)` porque el
    # modelo realmente devuelve logits con 50259 columnas, no 50257.
    model = ElCidLM(modelo.CONFIG_DEFAULT)
    config = model.config  # dict: {'vocab_size':..., 'n_embd':..., 'block_size':..., ...}

    block_size = config['block_size']
    vocab_size = config['vocab_size']

    state_dict = modelo.cargar_pesos_checkpoint(MODEL_PATH, DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.train()

    dataset = ChatMLDataset(jsonl_path, tokenizer, max_len=block_size)
    if len(dataset) == 0:
        return "❌ Error: El dataset SFT está vacío o no es un JSONL válido."

    # NUEVO: división train/validación -- antes se entrenaba "a ciegas" sin
    # ninguna forma de detectar sobreajuste durante el propio entrenamiento.
    # Con datasets pequeños (habitual en ajuste fino), reservar demasiado
    # para validación deja muy poco para entrenar -- se usa el 10%, con un
    # mínimo de 2 muestras y un máximo razonable, y si el dataset es
    # DEMASIADO pequeño para que tenga sentido (menos de 10 muestras), se
    # entrena con todo y se avisa, en vez de forzar una validación inútil.
    indices = list(range(len(dataset)))
    random.Random(42).shuffle(indices)  # semilla fija: misma división si se repite el entrenamiento

    if len(dataset) < 10:
        indices_train, indices_val = indices, []
        aviso_validacion = f"ℹ️  Dataset pequeño ({len(dataset)} muestras) -- se entrena con todo, sin validación separada."
    else:
        n_val = max(2, min(len(dataset) // 10, 50))
        indices_val = indices[:n_val]
        indices_train = indices[n_val:]
        aviso_validacion = f"📊 División: {len(indices_train)} para entrenar, {len(indices_val)} para validación."

    dataset_train = torch.utils.data.Subset(dataset, indices_train)
    dataset_val = torch.utils.data.Subset(dataset, indices_val) if indices_val else None

    dataloader = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    dataloader_val = (
        DataLoader(dataset_val, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        if dataset_val is not None else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    total_steps = math.ceil(len(dataloader) / grad_accum_steps) * epochs
    current_step = 0

    # NUEVO: precisión mixta (bf16) decidida por medición real con lotes de
    # este mismo dataset -- ver _elegir_precision() para el porqué. La
    # función restaura el estado del modelo y del optimizador tras medir,
    # así que estos pasos de prueba no dejan ningún rastro real.
    usar_amp, mensaje_precision = _elegir_precision(model, optimizer, dataloader, criterion, vocab_size, DEVICE)
    ctx_entrenamiento = torch.autocast(device_type=DEVICE, dtype=AMP_DTYPE) if usar_amp else nullcontext()

    # NUEVO: warmup + decay coseno del learning rate, en vez de un valor fijo
    # durante todo el entrenamiento -- mismo principio que ya usa
    # motor_entrenamiento.py: los primeros pasos, con gradientes más
    # ruidosos, usan un LR bajo que sube gradualmente, y decae suavemente
    # hacia el final en vez de mantenerse al máximo hasta el último paso.
    warmup_steps = max(5, int(total_steps * 0.1))

    def calcular_lr(paso_actual):
        if paso_actual < warmup_steps:
            return learning_rate * (paso_actual + 1) / warmup_steps
        decay_ratio = (paso_actual - warmup_steps) / max(1, total_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(decay_ratio, 1.0)))
        return learning_rate * (0.1 + 0.9 * coeff)

    # NUEVO (seguridad): guardado periódico durante el entrenamiento, no solo
    # al final. Un ajuste fino sin esto pierde TODO el progreso si se corta a
    # mitad (fallo, Ctrl+C, desconexión) -- a diferencia del preentrenamiento,
    # que ya guarda cada 500 pasos. Aquí el intervalo se adapta a la duración
    # real (los ajustes finos suelen ser mucho más cortos): se guarda
    # aproximadamente 5 veces a lo largo de todo el entrenamiento, con un
    # mínimo de 10 pasos entre guardados para no gastar tiempo guardando en
    # entrenamientos muy breves.
    INTERVALO_GUARDADO = max(10, total_steps // 5)

    inicio_msg = [
        f"🚀 Iniciando Fine-Tuning SFT en dispositivo: {DEVICE}",
        f"📊 Muestras: {len(dataset)} | Épocas: {epochs} | LR máximo: {learning_rate} (warmup: {warmup_steps} pasos)",
        f"⚙️ Batch Size: {batch_size} | Gradient Accumulation Steps: {grad_accum_steps}",
        aviso_validacion,
        mensaje_precision,
        f"📦 Total de pasos a ejecutar: {total_steps}\n"
    ]
    for m in inicio_msg:
        registrar(m)



    optimizer.zero_grad()
    hubo_valores_no_finitos = False  # NUEVO: se activa si la pérdida se dispara (NaN/Inf)

    # NUEVO (diagnóstico): contadores de por qué se salta cada paso -- antes,
    # un entrenamiento donde TODOS los pasos se saltaban por el mismo motivo
    # terminaba con "completado exitosamente" sin ningún aviso ni rastro de
    # qué pasó realmente, dejando el checkpoint sin cambios de verdad. Con
    # esto, el resumen final siempre refleja qué ocurrió paso a paso, no
    # solo si el bucle llegó al final sin excepciones.
    contador_pasos_totales_vistos = 0
    contador_secuencia_corta = 0
    contador_lote_totalmente_enmascarado = 0
    contador_perdida_no_finita = 0
    contador_pasos_con_gradiente_real = 0

    # NUEVO (petición del 19 de septiembre de 2026): finetune_lora_gui.py ya
    # calculaba tiempo estimado restante; finetune_gui.py (el ajuste fino
    # completo) nunca lo tuvo, pese a ser normalmente el más largo de los
    # dos. Mismo cálculo simple: segundos por paso medidos en directo,
    # extrapolados a los pasos que faltan -- mucho más fiable que cualquier
    # estimación basada en una sesión anterior, porque usa el ritmo real de
    # esta máquina con este dataset concreto.
    t_inicio_entrenamiento = time.time()

    for epoch in range(epochs):
        accumulated_loss = 0.0

        for step, (inputs, targets) in enumerate(dataloader):
            contador_pasos_totales_vistos += 1
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

            if inputs.size(1) <= 1:
                contador_secuencia_corta += 1
                continue

            # CORREGIDO (bug real y raíz de todo lo demás): sin pasar 'targets'
            # a model(), modelo.py devuelve logits SOLO del último token
            # (diseñado así para generación/inferencia, donde no hace falta
            # más). Eso hacía que logits.size(1) fuera SIEMPRE 1, sin importar
            # la longitud real de entrada -- y la comprobación de "secuencia
            # demasiado corta" de la línea siguiente saltaba TODOS los pasos,
            # en silencio, en cada entrenamiento ejecutado hasta ahora. Se
            # pasa 'inputs' como 'targets' solo para forzar el camino de
            # logits de la secuencia COMPLETA dentro de modelo.py -- se
            # ignora a propósito la pérdida que el propio modelo calcularía
            # con ese targets de relleno, porque aquí se necesita la pérdida
            # calculada con las etiquetas REALES de ChatMLDataset (con el
            # texto del usuario enmascarado a -100), no con los propios
            # inputs sin enmascarar.
            with ctx_entrenamiento:
                outputs = model(inputs, targets=inputs)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs

            if logits.size(1) <= 1:
                contador_secuencia_corta += 1
                continue

            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()

            flat_logits = shift_logits.view(-1, vocab_size)
            flat_targets = shift_targets.view(-1)

            # Salvaguarda anti-lote-totalmente-enmascarado. Con el dataset actual
            # esto casi nunca debería dispararse (ChatMLDataset ya garantiza al
            # menos una etiqueta válida por muestra), pero si ocurriera por un
            # desplazamiento raro de padding, es mejor SALTAR el paso que
            # inyectar una etiqueta falsa (antes: `shift_targets[0] = 0`, que
            # entrenaba al modelo a predecir el token '!' sin ningún motivo).
            if (flat_targets != -100).sum() == 0:
                contador_lote_totalmente_enmascarado += 1
                continue

            loss = criterion(flat_logits, flat_targets)

            # NUEVO (seguridad): si la pérdida se vuelve NaN o Inf (entrenamiento
            # inestable, learning rate demasiado alto, dato corrupto en el batch),
            # los pesos que resultarían de seguir entrenando serían basura. En vez
            # de dejar que eso ocurra en silencio y acabe sobrescribiendo el
            # checkpoint bueno, se marca la bandera y se salta este paso -- el
            # guardado final se bloqueará por completo si esto llegó a pasar.
            if not torch.isfinite(loss):
                hubo_valores_no_finitos = True
                contador_perdida_no_finita += 1
                registrar(f"⚠️  Pérdida no finita (NaN/Inf) en época {epoch+1}, paso {step} -- paso omitido.")
                optimizer.zero_grad()
                continue

            contador_pasos_con_gradiente_real += 1
            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()

            accumulated_loss += loss.item()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
                # NUEVO: aplicar el LR con warmup+decay ANTES de este paso,
                # en vez de usar el mismo valor fijo durante todo el
                # entrenamiento.
                lr_actual = calcular_lr(current_step)
                for grupo_parametros in optimizer.param_groups:
                    grupo_parametros['lr'] = lr_actual

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

                current_step += 1

                avg_accum_loss = accumulated_loss / grad_accum_steps
                ppl = math.exp(avg_accum_loss) if avg_accum_loss < 20 else float('inf')
                accumulated_loss = 0.0

                prog_percent = min(1.0, current_step / max(1, total_steps))

                # Tiempo restante estimado a partir del ritmo real medido
                # desde que empezó este entrenamiento -- no una suposición.
                segundos_transcurridos = time.time() - t_inicio_entrenamiento
                segundos_por_paso = segundos_transcurridos / current_step
                pasos_restantes = total_steps - current_step
                segundos_restantes = pasos_restantes * segundos_por_paso
                minutos_restantes = int(segundos_restantes // 60)
                seg_restantes = int(segundos_restantes % 60)
                horas_restantes = minutos_restantes // 60
                minutos_restantes = minutos_restantes % 60
                if horas_restantes > 0:
                    texto_restante = f"~{horas_restantes}h{minutos_restantes:02d}m restantes"
                else:
                    texto_restante = f"~{minutos_restantes}m{seg_restantes:02d}s restantes"

                msg = f"Época {epoch+1}/{epochs} | Paso {current_step}/{total_steps} | LR: {lr_actual:.2e} | Loss SFT: {avg_accum_loss:.4f} | PPL: {ppl:.2f} | {texto_restante}"

                registrar(msg)
                sys.stdout.flush()
                progress(prog_percent, desc=msg)

                # NUEVO: guardado periódico -- misma protección que el
                # guardado final: si hubo NaN/Inf desde el último guardado
                # bueno, se OMITE este guardado en vez de arriesgarse a
                # sobrescribir un checkpoint válido con pesos dañados.
                if current_step % INTERVALO_GUARDADO == 0:
                    if hubo_valores_no_finitos:
                        aviso = (
                            f"⚠️  Se detectó inestabilidad (NaN/Inf) desde el último guardado -- "
                            f"se OMITE este guardado periódico para no arriesgar el checkpoint bueno."
                        )
                        registrar(aviso)
                        hubo_valores_no_finitos = False  # se vigila de nuevo desde aquí
                    else:
                        exito, mensaje_guardado = _guardar_checkpoint_seguro(
                            model, f"paso {current_step}/{total_steps}"
                        )
                        registrar(mensaje_guardado)
                        if not exito:
                            # Un fallo al guardar no es motivo para abortar el
                            # entrenamiento entero -- el checkpoint anterior
                            # (o el backup inicial) sigue intacto; se reintentará
                            # en el siguiente guardado periódico o al final.
                            pass

        # NUEVO: pérdida de validación al final de cada época, con el
        # conjunto reservado que el modelo NUNCA ve durante el entrenamiento
        # -- sin esto, no había ninguna forma de detectar sobreajuste hasta
        # probar el modelo a mano después. model.eval() desactiva dropout;
        # torch.no_grad() evita gastar memoria en gradientes que no se van a
        # usar, ya que aquí no se actualizan pesos.
        if dataloader_val is not None:
            model.eval()
            perdida_val_total = 0.0
            n_lotes_val = 0
            with torch.no_grad():
                for inputs_val, targets_val in dataloader_val:
                    inputs_val, targets_val = inputs_val.to(DEVICE), targets_val.to(DEVICE)
                    if inputs_val.size(1) <= 1:
                        continue
                    with ctx_entrenamiento:
                        outputs_val = model(inputs_val, targets=inputs_val)
                    logits_val = outputs_val[0] if isinstance(outputs_val, tuple) else outputs_val
                    if logits_val.size(1) <= 1:
                        continue
                    sl = logits_val[..., :-1, :].contiguous().view(-1, vocab_size)
                    st = targets_val[..., 1:].contiguous().view(-1)
                    if (st != -100).sum() == 0:
                        continue
                    perdida_val_total += criterion(sl, st).item()
                    n_lotes_val += 1
            model.train()

            if n_lotes_val > 0:
                perdida_val_media = perdida_val_total / n_lotes_val
                ppl_val = math.exp(perdida_val_media) if perdida_val_media < 20 else float('inf')
                msg_val = f"   📐 Validación (época {epoch+1}): Loss = {perdida_val_media:.4f} | PPL = {ppl_val:.2f}"
                registrar(msg_val)

            # NUEVO (petición explícita, tras el sobreajuste real del 15 de
            # septiembre que solo se detectó DESPUÉS de terminar el
            # entrenamiento): generar respuestas reales a un pequeño
            # subconjunto de preguntas fijas al final de CADA época, no solo
            # mirar el número de loss.
            #
            # ACTUALIZADO (17 de septiembre de 2026): antes se usaban
            # "identidad", "honestidad_1", "honestidad_2" -- pero desde hoy
            # el dataset SFT generalista (el que entrena finetune_gui.py) NO
            # contiene NINGÚN ejemplo de identidad ni de honestidad a
            # propósito -- esos comportamientos se movieron a sus propios
            # datasets de LoRA (ver finetune_lora_gui.py), entrenados por
            # separado. Probar identidad/honestidad aquí solo mostraría que
            # el modelo no sabe algo que este entrenamiento nunca pretendió
            # enseñarle -- una señal engañosa, no un problema real del
            # dataset generalista. Se usan en su lugar tres preguntas que sí
            # representan lo que este dataset enseña: dos de conocimiento
            # general con contenido distinto entre sí (mismo principio que
            # antes -- si el modelo empieza a responder de forma sospechosamente
            # parecida a ambas pese a ser temas distintos, sigue siendo la
            # señal de plantilla memorizada), y una de razonamiento simple.
            registrar(f"   🔎 Muestras de esta época:")
            ids_muestra = ("conocimiento_general_1", "conocimiento_general_2", "razonamiento_simple_simbolo")
            preguntas_muestra = [p for p in PREGUNTAS_PRUEBA if p["id"] in ids_muestra]
            respuestas_muestra = {}
            model.eval()
            for p in preguntas_muestra:
                prompt = modelo.formatear_chatml([{"role": "user", "content": p["pregunta"]}]) + "<|im_start|>assistant\n"
                input_ids = torch.tensor([tokenizer.encode(prompt, allowed_special="all")], dtype=torch.long, device=DEVICE)
                with torch.no_grad():
                    salida = model.generar(input_ids, max_new_tokens=80, temperature=0.0, eos_token_id=modelo.IM_END_ID)
                texto = tokenizer.decode(salida[0, input_ids.size(1):].tolist()).strip()
                respuestas_muestra[p["id"]] = texto
                registrar(f"      [{p['id']}] {p['pregunta']}")
                registrar(f"         → {texto[:200]}")
            model.train()

            # Comprobación automática: ¿las dos respuestas de conocimiento
            # general se parecen sospechosamente entre sí, pese a ser temas
            # distintos (capital de Francia vs fotosíntesis)? Mismo criterio
            # que antes con honestidad_1/honestidad_2, ahora reutilizado con
            # las preguntas que sí forman parte de lo que este dataset enseña.
            r1 = respuestas_muestra.get("conocimiento_general_1", "")
            r2 = respuestas_muestra.get("conocimiento_general_2", "")
            if r1 and r2:
                palabras_1, palabras_2 = set(r1.split()), set(r2.split())
                if palabras_1 and palabras_2:
                    solapamiento = len(palabras_1 & palabras_2) / min(len(palabras_1), len(palabras_2))
                    if solapamiento > 0.6:
                        registrar(
                            f"   ⚠️  Las respuestas de conocimiento_general_1 y conocimiento_general_2 se parecen un "
                            f"{solapamiento*100:.0f}% pese a ser preguntas distintas -- posible señal "
                            f"temprana de plantilla memorizada. Vigilar si empeora en la siguiente época."
                        )


    # NUEVO (diagnóstico): resumen de qué pasó realmente paso a paso, SIEMPRE
    # visible, sin importar si el entrenamiento terminó bien o mal -- antes,
    # un entrenamiento donde todos los pasos se saltaban en silencio (por
    # ejemplo, por lotes totalmente enmascarados) terminaba diciendo
    # "completado exitosamente" sin ninguna pista de que no se entrenó nada.
    resumen_diagnostico = (
        f"\n📋 Diagnóstico de los {contador_pasos_totales_vistos} pasos vistos:\n"
        f"   - Con gradiente real aplicado: {contador_pasos_con_gradiente_real}\n"
        f"   - Saltados por secuencia demasiado corta: {contador_secuencia_corta}\n"
        f"   - Saltados por lote totalmente enmascarado: {contador_lote_totalmente_enmascarado}\n"
        f"   - Saltados por pérdida no finita (NaN/Inf): {contador_perdida_no_finita}"
    )
    registrar(resumen_diagnostico)

    # NUEVO (seguridad, bug real encontrado): antes, si TODOS los pasos se
    # saltaban por el motivo "lote totalmente enmascarado" (que NO activaba
    # hubo_valores_no_finitos), el guardado final procedía igualmente,
    # guardando el modelo SIN NINGÚN CAMBIO REAL -- y el mensaje decía
    # "completado exitosamente", sin ningún aviso de que no se entrenó nada
    # en absoluto. Confirmado con comparar_checkpoints.py: los pesos
    # guardados eran bit a bit idénticos al checkpoint de entrada.
    if contador_pasos_con_gradiente_real == 0:
        fin_msg = (
            f"\n❌ Fine-Tuning CANCELADO: ningún paso llegó a aplicar un gradiente "
            f"real (revisa el diagnóstico de arriba para ver por qué se saltaron "
            f"todos). El checkpoint NO se ha modificado -- guardar ahora solo "
            f"duplicaría el archivo original sin ningún ajuste real aplicado."
        )
        registrar(fin_msg)
        return "\n".join(log_history)

    # NUEVO (seguridad): si en algún momento desde el último guardado la
    # pérdida se volvió NaN/Inf, los pesos actuales son sospechosos -- se
    # rechaza el guardado final. El último checkpoint periódico BUENO (o el
    # backup inicial, si nunca llegó a guardarse ninguno) queda intacto.
    if hubo_valores_no_finitos:
        fin_msg = (
            f"\n❌ Fine-Tuning CANCELADO: se detectaron valores no finitos "
            f"(NaN/Inf) en la pérdida desde el último guardado. El checkpoint "
            f"actual en '{MODEL_PATH}' es el último guardado periódico válido "
            f"(o el original, si no llegó a guardarse ninguno).\n"
            f"   Prueba con un learning_rate más bajo o revisa el dataset SFT "
            f"por si tiene contenido problemático."
        )
        registrar(fin_msg)
        return "\n".join(log_history)

    exito, mensaje_guardado = _guardar_checkpoint_seguro(model, "guardado final")
    if not exito:
        fin_msg = (
            f"\n{mensaje_guardado}\n"
            f"   El último checkpoint periódico válido (o el original) sigue "
            f"intacto en '{MODEL_PATH}'. La copia de seguridad también sigue disponible."
        )
        registrar(fin_msg)
        return "\n".join(log_history)

    fin_msg = f"\n✅ Fine-Tuning SFT completado exitosamente.\n💾 Cerebro actualizado guardado en: {MODEL_PATH}"
    registrar(fin_msg)

    return "\n".join(log_history)

# ==============================================================================
# 4. INTERFAZ GRÁFICA INTERACTIVA CON GRADIO
# ==============================================================================
def construir_interface():
    with gr.Blocks(title="El Cid v3 - Fine-Tuning SFT Studio", analytics_enabled=False) as demo:
        gr.Markdown("# ⚔️ Studio de Fine-Tuning SFT - El Cid v3")
        gr.Markdown("Ajuste fino de instrucciones con formato ChatML (system + user + assistant), respuesta directa sin razonamiento intermedio.")

        with gr.Row():
            with gr.Column(scale=1):
                txt_dataset = gr.Textbox(
                    label="Archivo de Dataset SFT (.jsonl)",
                    value=DEFAULT_DATASET_PATH
                )

                num_epochs = gr.Slider(minimum=1, maximum=20, value=3, step=1, label="Épocas")
                num_batch_size = gr.Slider(minimum=1, maximum=16, value=1, step=1, label="Batch Size")
                num_grad_accum = gr.Slider(minimum=1, maximum=32, value=16, step=1, label="Gradient Accumulation Steps (batch virtual = batch_size × esto)")
                num_lr = gr.Number(label="Learning Rate", value=0.00002)

                btn_entrenar = gr.Button("🚀 Iniciar Fine-Tuning SFT", variant="primary")

            with gr.Column(scale=2):
                txt_console = gr.Textbox(label="Consola de Entrenamiento", lines=18, interactive=False)

        btn_entrenar.click(
            fn=ejecutar_finetuning,
            inputs=[txt_dataset, num_epochs, num_batch_size, num_grad_accum, num_lr],
            outputs=[txt_console]
        )

    return demo

if __name__ == "__main__":
    app = construir_interface()
    app.launch(share=False)
