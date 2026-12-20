"""
motor_entrenamiento.py

Motor de pre-entrenamiento compartido, SIN dependencia de Gradio ni de
ninguna interfaz gráfica. Contiene toda la lógica real: reanudación desde
checkpoint, mixed precision decidida por medición, scheduler de
warmup+cosine decay, guardado periódico, y entrenamiento MULTI-GPU real
(DistributedDataParallel) para cuando alquiles varias GPUs o entrenes
modelos más grandes en el futuro.

Tanto entrenar_gui.py (para tu Mac, con interfaz gráfica) como
entrenar_nube.py (para GPUs alquiladas, sin interfaz) importan y reutilizan
EXACTAMENTE esta misma función.

CÓMO FUNCIONA EL SOPORTE MULTI-GPU (para que no sea una caja negra)
---------------------------------------------------------------------
Este archivo detecta automáticamente si se lanzó con `torchrun` (que define
las variables de entorno RANK/WORLD_SIZE/LOCAL_RANK) o con `python3` normal:

  - Lanzado con `python3 entrenar_nube.py ...` (o desde entrenar_gui.py):
    no hay esas variables de entorno -> se entrena en UN solo proceso/GPU,
    exactamente igual que hasta ahora. CERO cambios de comportamiento.

  - Lanzado con `torchrun --nproc_per_node=N entrenar_nube.py ...`:
    se arrancan N procesos, cada uno controlando una GPU. El modelo se
    envuelve en DistributedDataParallel (DDP): cada proceso calcula su
    propio forward/backward sobre su propio trozo de batch, y DDP promedia
    los gradientes de todos los procesos automáticamente antes de que cada
    uno haga optimizer.step() -- así los N modelos avanzan siempre
    sincronizados, como si fueran uno solo pero N veces más rápido.

  - `batch_size` se interpreta SIEMPRE como "por GPU", no total. Con 4 GPUs
    y batch_size=8, el batch efectivo real es 32 (8 por cada una de las 4).

  - Solo el proceso principal (rank 0) imprime mensajes de progreso y
    guarda checkpoints -- si dejáramos que los N procesos escribieran el
    mismo archivo a la vez, se corromperían entre sí.
"""
import os
import sys
import math
import time
import copy
import shutil
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np

# Este script vive en entrenamiento/; modelo.py está en la raíz del proyecto
# y vigilar_corpus.py en limpieza_y_mantenimiento/ -- se añaden ambas rutas
# para que los imports de abajo los encuentren sin tener que instalar nada.
_BASE_DIR_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASE_DIR_PROYECTO)
sys.path.insert(0, os.path.join(_BASE_DIR_PROYECTO, "limpieza_y_mantenimiento"))

from modelo import ElCidV3, CONFIG_DEFAULT

# Alias para evitar colisión de nombres con la función local guardar_estado()
# (que guarda el CHECKPOINT del modelo, algo completamente distinto).
try:
    from vigilar_corpus import guardar_estado as _marcar_corpus_entrenado
except ImportError:
    _marcar_corpus_entrenado = None

BASE_DIR = _BASE_DIR_PROYECTO
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")
os.makedirs(os.path.dirname(DATOS_BIN), exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# ==============================================================================
# ENTRENAMIENTO DISTRIBUIDO (multi-GPU)
# ==============================================================================
def inicializar_distribuido():
    """
    Detecta si se lanzó con torchrun y, si es así, inicializa el grupo de
    procesos distribuido. Devuelve (rank, world_size, local_rank, es_principal,
    device_str):

      - rank: identificador global de este proceso (0..world_size-1)
      - world_size: número total de procesos/GPUs
      - local_rank: qué GPU de ESTA máquina le toca a este proceso
      - es_principal: True solo para rank 0 -- úsalo para decidir qué
        proceso imprime logs, guarda checkpoints, etc.
      - device_str: "cuda:N" (multi-GPU), o el `device` global de siempre
        (un solo proceso: tu Mac, o una sola GPU alquilada)
    """
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        backend = "nccl" if device == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        if device == "cuda":
            torch.cuda.set_device(local_rank)
            device_str = f"cuda:{local_rank}"
        else:
            device_str = device
        return rank, world_size, local_rank, rank == 0, device_str

    return 0, 1, 0, True, device


def _distribuido_activo():
    return dist.is_available() and dist.is_initialized()


# ==============================================================================
# MIXED PRECISION (bf16) — decidido por MEDICIÓN, no por disponibilidad
# ==============================================================================
AMP_DTYPE = torch.bfloat16
N_PASOS_PRUEBA_PRECISION = 5


def _medir_precision(model, optimizer, data, block_size, batch_size, device_str, usar_amp):
    def sincronizar():
        if device_str.startswith("mps"):
            torch.mps.synchronize()
        elif device_str.startswith("cuda"):
            torch.cuda.synchronize()

    ctx = torch.autocast(device_type=device_str.split(":")[0], dtype=AMP_DTYPE) if usar_amp else nullcontext()

    for _ in range(N_PASOS_PRUEBA_PRECISION):
        ix = torch.randint(len(data) - block_size, (int(batch_size),))
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix]).to(device_str)
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix]).to(device_str)
        optimizer.zero_grad()
        with ctx:
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    sincronizar()

    t0 = time.time()
    for _ in range(N_PASOS_PRUEBA_PRECISION):
        ix = torch.randint(len(data) - block_size, (int(batch_size),))
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix]).to(device_str)
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix]).to(device_str)
        optimizer.zero_grad()
        with ctx:
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    sincronizar()
    return time.time() - t0


def elegir_precision(model, optimizer, data, block_size, batch_size, device_str, es_principal):
    """
    Mide fp32 vs bf16 con pasos reales y devuelve True solo si bf16 resultó
    genuinamente más rápido. Guarda y restaura el estado exacto de modelo y
    optimizador antes/después, así que los pasos de medición no dejan rastro.

    IMPORTANTE en modo distribuido: backward() es una operación COLECTIVA
    (todos los procesos tienen que llamarla a la vez, o el que la espera se
    queda colgado para siempre). Por eso TODOS los procesos ejecutan esta
    medición juntos, aunque solo rank 0 decida e imprima el resultado --
    después, la decisión de rank 0 se difunde (broadcast) a todos los demás,
    para garantizar que TODOS entrenen con la misma precisión.
    """
    if device_str.split(":")[0] not in ("cuda", "mps"):
        return False

    # CORREGIDO (OOM real encontrado al reanudar en una GPU distinta): antes,
    # esta copia de seguridad se guardaba con copy.deepcopy() directo sobre
    # el state_dict, que preserva el dispositivo original de cada tensor --
    # es decir, la copia entera se quedaba EN LA GPU, duplicando
    # temporalmente toda la memoria de pesos + optimizador durante la
    # medición. Con un optimizador recién creado (como en el benchmark) esto
    # apenas se nota; con el estado REAL de un optimizador ya entrenado
    # (al reanudar desde checkpoint), esa duplicación es justo lo que hace
    # que la GPU se quede sin memoria en el peor momento posible. Ahora la
    # copia se mueve explícitamente a RAM del sistema (CPU) -- sigue
    # protegiendo contra que la medición deje rastro real, pero sin ocupar
    # ni un byte de VRAM mientras dura.
    def _copiar_state_dict_a_cpu(state_dict):
        return {k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in state_dict.items()}

    estado_modelo_previo = _copiar_state_dict_a_cpu(model.state_dict())
    estado_optimizer_previo = copy.deepcopy(optimizer.state_dict())
    # El estado del optimizador tiene una estructura anidada (dict de dicts
    # con tensores dentro, bajo la clave "state") -- se mueven esos tensores
    # a CPU también, no solo los del modelo.
    for parametro_estado in estado_optimizer_previo.get("state", {}).values():
        for clave, valor in parametro_estado.items():
            if torch.is_tensor(valor):
                parametro_estado[clave] = valor.detach().cpu().clone()

    fallo = False
    try:
        t_bf16 = _medir_precision(model, optimizer, data, block_size, batch_size, device_str, usar_amp=True)
    except Exception as e:
        fallo = True
        if es_principal:
            print(f"⚠️ Mixed precision (bf16) no disponible en este dispositivo/versión de PyTorch: {e}")
            print("   Se entrenará en fp32 estándar.")

    if not fallo:
        t_fp32 = _medir_precision(model, optimizer, data, block_size, batch_size, device_str, usar_amp=False)

    model.load_state_dict(estado_modelo_previo)
    optimizer.load_state_dict(estado_optimizer_previo)

    if fallo:
        decision_local = False
    elif t_bf16 < t_fp32:
        decision_local = True
        if es_principal:
            mejora = (t_fp32 - t_bf16) / t_fp32 * 100
            print(f"⚡ bf16 midió más rápido aquí ({t_bf16:.2f}s vs {t_fp32:.2f}s en fp32, -{mejora:.0f}%) -> mixed precision ACTIVADO.")
    else:
        decision_local = False
        if es_principal:
            diferencia = (t_bf16 - t_fp32) / t_fp32 * 100
            print(f"🐢 fp32 midió igual o más rápido aquí ({t_fp32:.2f}s vs {t_bf16:.2f}s en bf16, bf16 es +{diferencia:.0f}% más lento) -> se mantiene fp32.")

    if _distribuido_activo():
        tensor_decision = torch.tensor([1 if decision_local else 0], device=device_str)
        dist.broadcast(tensor_decision, src=0)
        return bool(tensor_decision.item())

    return decision_local


def cargar_datos():
    if not os.path.exists(DATOS_BIN):
        return None
    return np.fromfile(DATOS_BIN, dtype=np.uint16)


# ==============================================================================
# BUCLE DE PRE-ENTRENAMIENTO — función compartida real
# ==============================================================================
def bucle_entrenamiento(epochs, batch_size, lr, progress_callback=None,
                         pausa_tras_checkpoint_segundos=5, debe_pausar_fn=None):
    """
    Generador que ejecuta el pre-entrenamiento y va produciendo (yield)
    strings de progreso. En modo multi-GPU, SOLO el proceso principal
    (rank 0) produce estos mensajes -- los demás procesos entrenan en
    silencio (siguen haciendo el trabajo real, solo no informan por
    duplicado).

    pausa_tras_checkpoint_segundos: tras cada checkpoint (cada 500 pasos),
    una pausa breve automática (5s por defecto) con aviso de que es un
    punto SEGURO para interrumpir con Ctrl+C. Pensada para entrenar_nube.py,
    que no tiene botones -- pon 0 para desactivarla en un entrenamiento
    largo desatendido donde nadie va a estar mirando esa ventana.

    debe_pausar_fn: función opcional, sin argumentos, que se comprueba
    justo después de cada checkpoint -- si devuelve True, el entrenamiento
    se detiene de forma LIMPIA y CONTROLADA en ese punto (no en mitad de
    un paso), con un mensaje explícito de que ya es seguro cerrar el
    proceso. Pensada para entrenar_gui.py: un botón de "Pausar" pone un
    indicador a True, y el propio bucle de entrenamiento lo detecta y para
    solo, sin necesitar matar el proceso desde fuera. Para reanudar, basta
    con volver a llamar a esta función -- el checkpoint ya guardado se
    carga automáticamente, igual que tras cualquier otra interrupción.
    """
    rank, world_size, local_rank, es_principal, device_str = inicializar_distribuido()

    data = cargar_datos()
    if data is None:
        if es_principal:
            yield "❌ Error: No existe el archivo de datos. Genera datos_entrenamiento.bin primero."
        return

    block_size = CONFIG_DEFAULT['block_size']

    if len(data) <= block_size:
        if es_principal:
            yield "❌ Insuficientes tokens para el entrenamiento."
        return

    # batch_size es POR GPU -- el batch efectivo real es batch_size * world_size.
    batch_efectivo = int(batch_size) * world_size
    pasos_por_epoca = len(data) // (batch_efectivo * block_size)
    if pasos_por_epoca == 0:
        if es_principal:
            yield (
                f"❌ Error: con batch_size={int(batch_size)} x {world_size} GPU(s) = batch efectivo "
                f"{batch_efectivo} y block_size={block_size}, se necesitan al menos "
                f"{batch_efectivo * block_size} tokens por paso, pero el dataset solo tiene {len(data)}."
            )
        return

    SAVE_CADA_N_PASOS = 500

    modelo_base = ElCidV3(CONFIG_DEFAULT).to(device_str)

    paso_inicial = 0
    total_steps = max(1, pasos_por_epoca * int(epochs))
    warmup_steps = max(10, int(total_steps * 0.05))
    lr_max = lr
    estado_optimizer_guardado = None

    if os.path.exists(CHECKPOINT_PTH):
        try:
            checkpoint = torch.load(CHECKPOINT_PTH, map_location=device_str)

            if isinstance(checkpoint, dict) and "optimizer" in checkpoint:
                modelo_base.load_state_dict(checkpoint["model"])

                # CORREGIDO (bug real encontrado): antes, total_steps y
                # warmup_steps se sobrescribían SIEMPRE con los valores
                # guardados en el checkpoint, sin importar el batch_size con
                # el que se reanuda esta vez. Si el batch_size cambia (por
                # ejemplo, de 2 a 4 al cambiar de GPU), cada paso pasa a
                # cubrir el DOBLE de tokens -- seguir hasta el MISMO
                # total_steps de antes significaría entrenar sobre el doble
                # de datos de los previstos (casi 2 épocas en vez de 1), justo
                # lo contrario de lo que se busca al aumentar el batch_size
                # para ir más rápido.
                #
                # La corrección: se calculan los tokens ya procesados con el
                # batch_size ANTERIOR (paso * batch_size_anterior * block_size,
                # deducido de total_steps_guardado y pasos_por_epoca_guardado),
                # y se traduce ese progreso a "pasos equivalentes" con el
                # batch_size ACTUAL -- así el punto de partida real (cuántos
                # tokens ya se han visto) se conserva exactamente, sin
                # importar que el batch_size haya cambiado.
                batch_size_guardado = checkpoint.get("batch_size_efectivo")
                if batch_size_guardado is not None and int(batch_size_guardado) != batch_efectivo:
                    tokens_ya_procesados = checkpoint["step"] * int(batch_size_guardado) * block_size
                    paso_inicial = round(tokens_ya_procesados / (batch_efectivo * block_size))
                    total_steps = max(1, pasos_por_epoca * int(epochs))
                    warmup_steps = max(10, int(total_steps * 0.05))
                    lr_max = lr
                    if es_principal:
                        yield (
                            f"🔄 Reanudando con un batch_size distinto al guardado "
                            f"({batch_size_guardado} -> {batch_efectivo}). Recalculado: "
                            f"paso equivalente {paso_inicial}/{total_steps} (mismos tokens "
                            f"ya vistos, sin duplicar ni recortar la cobertura real del corpus)."
                        )
                else:
                    paso_inicial = checkpoint["step"]
                    total_steps = checkpoint["total_steps"]
                    warmup_steps = checkpoint["warmup_steps"]
                    lr_max = checkpoint["lr_max"]
                    if es_principal:
                        yield (
                            f"🔄 Reanudando desde el paso {paso_inicial}/{total_steps} "
                            f"(se mantiene el scheduler original; los parámetros de "
                            f"Épocas/LR de esta sesión se ignoran)."
                        )
                estado_optimizer_guardado = checkpoint["optimizer"]
            else:
                modelo_base.load_state_dict(checkpoint, strict=False)
                if es_principal:
                    yield "🔄 Checkpoint antiguo (solo pesos) cargado. Empezando scheduler nuevo desde el paso 0."
        except Exception as e:
            if es_principal:
                yield f"⚠️ No se pudo cargar el checkpoint ({e}). Empezando con pesos nuevos."

    # Envolver en DDP DESPUÉS de cargar los pesos (así no hay que lidiar con
    # el prefijo "module." que DDP añade a las claves del state_dict).
    if world_size > 1:
        model = DDP(modelo_base, device_ids=[local_rank] if device_str.startswith("cuda") else None)
    else:
        model = modelo_base

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    if estado_optimizer_guardado is not None:
        optimizer.load_state_dict(estado_optimizer_guardado)

    def get_lr(current_step):
        if current_step < warmup_steps:
            return lr_max * (current_step + 1) / warmup_steps
        decay_ratio = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return lr_max * (0.1 + 0.9 * coeff)

    def guardar_estado(step_actual):
        if not es_principal:
            return
        pesos = model.module.state_dict() if world_size > 1 else model.state_dict()

        # NUEVO (seguridad): copia de seguridad ROTATIVA -- antes de
        # sobrescribir el checkpoint, se guarda el que había como
        # ".backup_anterior" (una sola copia, no se acumulan todas, para no
        # llenar el disco a lo largo de un entrenamiento de miles de pasos).
        # Suficiente para poder deshacer el último guardado si hiciera falta.
        if os.path.exists(CHECKPOINT_PTH):
            try:
                shutil.copy2(CHECKPOINT_PTH, CHECKPOINT_PTH + ".backup_anterior")
            except Exception as e:
                print(f"⚠️  No se pudo hacer la copia de seguridad rotativa: {e}")

        # NUEVO (seguridad): escritura ATÓMICA -- se guarda primero en un
        # archivo temporal, y solo se sustituye el checkpoint real si esa
        # escritura se completó con éxito. os.replace() es atómico en
        # sistemas POSIX: nunca queda el archivo final a medio escribir si
        # el proceso se corta justo en ese instante.
        ruta_temporal = CHECKPOINT_PTH + ".tmp_guardando"
        torch.save({
            "model": pesos,
            "optimizer": optimizer.state_dict(),
            "step": step_actual,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "lr_max": lr_max,
            # NUEVO: necesario para detectar, al reanudar, si el batch_size
            # cambió respecto al de esta sesión -- ver la lógica de
            # recalculo en la carga del checkpoint, más arriba.
            "batch_size_efectivo": batch_efectivo,
        }, ruta_temporal)
        os.replace(ruta_temporal, CHECKPOINT_PTH)

    model.train()
    step = paso_inicial
    # NUEVO (seguridad): se activa si la pérdida se vuelve NaN/Inf en algún
    # paso desde el último checkpoint guardado -- bloquea el SIGUIENTE
    # guardado para no sobrescribir el último checkpoint bueno con pesos
    # posiblemente dañados por el entrenamiento inestable.
    hubo_valores_no_finitos_desde_ultimo_guardado = False

    if es_principal:
        yield "🔬 Comparando fp32 vs bf16 en este hardware antes de empezar (unos segundos)..."
    USE_AMP = elegir_precision(model, optimizer, data, block_size, batch_size, device_str, es_principal)

    while step < total_steps:
        step += 1

        current_lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        # Cada proceso muestrea SU PROPIO trozo aleatorio del corpus -- al
        # ser procesos independientes (torchrun los lanza por separado),
        # cada uno tiene su propio estado aleatorio, así que de forma
        # natural ven ventanas distintas del .bin en cada paso.
        ix = torch.randint(len(data) - block_size, (int(batch_size),))
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix]).to(device_str)
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix]).to(device_str)

        optimizer.zero_grad()
        with torch.autocast(device_type=device_str.split(":")[0], dtype=AMP_DTYPE) if USE_AMP else nullcontext():
            logits, loss = model(x, y)

        # NUEVO (seguridad): si la pérdida se vuelve NaN o Inf (learning
        # rate demasiado alto, dato corrupto en el batch, divergencia),
        # retropropagar y actualizar los pesos con eso sería empeorar el
        # modelo con basura. Se omite este paso (sin backward ni
        # optimizer.step()) y se marca la bandera para bloquear el próximo
        # guardado si la inestabilidad persiste.
        if not torch.isfinite(loss):
            hubo_valores_no_finitos_desde_ultimo_guardado = True
            if es_principal:
                yield f"⚠️  Pérdida no finita (NaN/Inf) en el paso {step} -- paso omitido, pesos no actualizados."
        else:
            # loss.backward() es donde DDP promedia automáticamente los
            # gradientes de todos los procesos (AllReduce) antes de que cada
            # optimizer.step() actualice los pesos.
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoca_actual = (step - 1) // pasos_por_epoca + 1
            etiqueta_gpu = f" | {world_size} GPU(s)" if world_size > 1 else ""
            msg = f"Época [{epoca_actual}/{epochs}] | Paso [{step}/{total_steps}] | LR: {current_lr:.6f} | Loss: {loss.item():.4f}{etiqueta_gpu}"

            if progress_callback is not None and es_principal:
                progress_callback(step / total_steps, msg)

            if es_principal and (step % 10 == 0 or step == total_steps):
                yield msg

        if step % SAVE_CADA_N_PASOS == 0:
            if hubo_valores_no_finitos_desde_ultimo_guardado:
                if es_principal:
                    yield (
                        f"❌ Se detectó inestabilidad (NaN/Inf) desde el último checkpoint -- "
                        f"se OMITE este guardado para no sobrescribir el último checkpoint "
                        f"bueno con pesos posiblemente dañados. El entrenamiento continúa; "
                        f"considera bajar el learning rate si esto se repite."
                    )
                hubo_valores_no_finitos_desde_ultimo_guardado = False  # se vigila de nuevo desde aquí
            else:
                guardar_estado(step)
                if es_principal:
                    yield f"💾 Checkpoint guardado en el paso {step}/{total_steps}."

            if _distribuido_activo():
                dist.barrier()

            # Pausa real controlada por botón (entrenar_gui.py): si se
            # solicitó, se detiene el bucle de forma limpia AQUÍ MISMO,
            # tanto si el checkpoint de esta ronda se guardó como si se
            # omitió por inestabilidad -- nunca a mitad de un paso.
            if debe_pausar_fn is not None and debe_pausar_fn():
                if es_principal:
                    yield (
                        f"⏸️  Pausado de forma segura en el paso {step}/{total_steps}. "
                        f"Puedes cerrar este proceso con total tranquilidad, o pulsar "
                        f"'Iniciar/Reanudar' de nuevo para continuar desde el último "
                        f"checkpoint guardado."
                    )
                if _distribuido_activo():
                    dist.barrier()
                    dist.destroy_process_group()
                return

            if pausa_tras_checkpoint_segundos > 0:
                if es_principal:
                    yield (
                        f"⏸️  Punto seguro para detener (Ctrl+C durante los próximos "
                        f"{pausa_tras_checkpoint_segundos}s) -- el checkpoint ya está "
                        f"completo en disco, interrumpir ahora no pierde ni corrompe nada."
                    )
                # Todos los procesos pausan por igual (no solo rank 0), para
                # que ninguno se adelante antes de la siguiente operación
                # colectiva (backward()) en modo multi-GPU.
                time.sleep(pausa_tras_checkpoint_segundos)

    # NUEVO (seguridad): el guardado final también respeta la bandera de
    # inestabilidad -- si el entrenamiento terminó con NaN/Inf sin que se
    # haya guardado un checkpoint bueno después, no se sobrescribe el
    # último checkpoint válido con los pesos finales sospechosos.
    if hubo_valores_no_finitos_desde_ultimo_guardado:
        if es_principal:
            yield (
                f"❌ El entrenamiento terminó con inestabilidad (NaN/Inf) detectada "
                f"desde el último checkpoint guardado -- el guardado final se OMITE. "
                f"El último checkpoint bueno en disco sigue siendo el del paso "
                f"anterior al problema."
            )
    else:
        guardar_estado(step)

        # NUEVO: actualiza automáticamente el marcador de vigilar_corpus.py
        # (cuántos tokens tenía el corpus en este entrenamiento) -- así el
        # vigilante puede comparar crecimiento futuro sin que haya que
        # marcarlo a mano cada vez. Envuelto en try/except: si esto falla
        # por cualquier motivo, NO debe arriesgar la finalización real del
        # entrenamiento, que ya se completó correctamente.
        if es_principal and _marcar_corpus_entrenado is not None:
            try:
                _marcar_corpus_entrenado(len(data), nota=f"Entrenamiento automático, paso {step}")
            except Exception as e:
                print(f"⚠️  No se pudo actualizar el marcador de vigilar_corpus.py: {e}")

    if _distribuido_activo():
        dist.barrier()
        dist.destroy_process_group()

    if es_principal:
        yield f"✅ Pre-entrenamiento finalizado con éxito. Modelo guardado en: {CHECKPOINT_PTH}"
