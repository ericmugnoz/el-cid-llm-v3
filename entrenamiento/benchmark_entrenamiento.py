"""
benchmark_entrenamiento.py

Mide la velocidad REAL de entrenamiento (tokens/segundo) en tu máquina,
usando el modelo real (ElCidV3 con RoPE) y una muestra de tu propio
datos_entrenamiento.bin, con el mismo optimizador y gradient clipping que
usa el motor de entrenamiento real (motor_entrenamiento.py). No modifica ni
guarda nada — es solo para medir.

Funciona igual en tu Mac que en una GPU alquilada en la nube: reutiliza
motor_entrenamiento.py para la detección de dispositivo y la carga de
datos, así que no hay nada que adaptar según dónde lo ejecutes.

Prueba CADA combinación de batch_size × precisión (fp32 y bf16, si está
disponible) — no asume cuál conviene. Se comprobó en este mismo proyecto
que "disponible" no es lo mismo que "más rápido": en Apple Silicon bf16
resultó un 23% más lento que fp32, mientras que en una GPU NVIDIA con
Tensor Cores debería ser mucho más rápido. Este benchmark te dice la
verdad para TU hardware concreto, sea cual sea.

    python3 benchmark_entrenamiento.py

Al final imprime la tabla completa y una extrapolación de cuánto tardaría
un entrenamiento completo sobre distintos volúmenes de tokens, usando la
combinación (batch_size, precisión) que de verdad rindió mejor.
"""
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

# modelo.py está en la raíz del proyecto; este script vive en entrenamiento/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo import ElCidV3, CONFIG_DEFAULT
from motor_entrenamiento import device, DATOS_BIN, AMP_DTYPE, cargar_datos

N_PASOS_WARMUP = 5    # pasos sin medir, para que el backend "caliente" (compilación de kernels, cachés)
N_PASOS_MEDIDOS = 20  # pasos que sí se cronometran

# Rango amplio a propósito: cubre tanto tu Mac (donde batch_size alto puede
# no caber o no compensar) como una GPU de nube con mucha más VRAM (donde
# batch_size bajo desaprovecha el hardware). Los que no quepan en memoria
# simplemente se detectan y se omiten, sin interrumpir el resto de pruebas.
BATCH_SIZES_A_PROBAR = [1, 2, 4, 8, 16, 32]


def sincronizar():
    """
    CRÍTICO para medir bien en MPS/CUDA: las operaciones en estos backends
    son ASÍNCRONAS por defecto (la CPU sigue ejecutando código mientras la
    GPU aún está calculando). Si mides tiempo con time.time() sin
    sincronizar antes y después, el cronómetro puede parar mucho antes de
    que el trabajo real en la GPU haya terminado, dando tiempos falsamente
    bajos (velocidades infladas).
    """
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def bf16_disponible_tecnicamente():
    """
    Comprueba solo que autocast con bf16 no lance una excepción en este
    dispositivo -- NO dice nada sobre si es más rápido o más lento. Eso se
    mide de verdad, por separado, para cada batch_size en el bucle principal.
    """
    if device not in ("cuda", "mps"):
        return False
    try:
        with torch.autocast(device_type=device, dtype=AMP_DTYPE):
            a = torch.ones(2, 2, device=device)
            _ = a @ a
        return True
    except Exception as e:
        print(f"⚠️ Mixed precision (bf16) no está disponible en este dispositivo/versión de PyTorch: {e}")
        return False


def medir_batch_size(data, batch_size, block_size, usar_amp):
    """
    Crea un modelo NUEVO (pesos aleatorios, da igual para medir velocidad),
    hace unos pasos de calentamiento sin medir, y luego mide el tiempo real
    de N_PASOS_MEDIDOS pasos completos (forward + backward + clip + step),
    exactamente igual que el bucle real de motor_entrenamiento.py.
    """
    if len(data) - block_size <= 0:
        print(f"   ⚠️ No hay suficientes tokens para block_size={block_size}. Se omite.")
        return None

    try:
        model = ElCidV3(CONFIG_DEFAULT).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        model.train()

        ctx = torch.autocast(device_type=device, dtype=AMP_DTYPE) if usar_amp else nullcontext()

        def paso():
            ix = torch.randint(len(data) - block_size, (batch_size,))
            x = torch.stack([torch.from_numpy((data[i:i + block_size]).astype(np.int64)) for i in ix]).to(device)
            y = torch.stack([torch.from_numpy((data[i + 1:i + 1 + block_size]).astype(np.int64)) for i in ix]).to(device)

            optimizer.zero_grad()
            with ctx:
                logits, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return loss.item()

        for _ in range(N_PASOS_WARMUP):
            paso()
        sincronizar()

        t0 = time.time()
        for _ in range(N_PASOS_MEDIDOS):
            ultima_loss = paso()
        sincronizar()
        t1 = time.time()

        segundos = t1 - t0
        tokens_procesados = batch_size * block_size * N_PASOS_MEDIDOS
        tokens_por_seg = tokens_procesados / segundos

        memoria_mb = None
        if device == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            memoria_mb = torch.mps.current_allocated_memory() / (1024 ** 2)
        elif device == "cuda":
            memoria_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            torch.cuda.reset_peak_memory_stats()

        del model, optimizer
        return {
            "batch_size": batch_size,
            "precision": "bf16" if usar_amp else "fp32",
            "tokens_por_seg": tokens_por_seg,
            "segundos": segundos,
            "ultima_loss": ultima_loss,
            "memoria_mb": memoria_mb,
        }

    except RuntimeError as e:
        mensaje = str(e).lower()
        if "out of memory" in mensaje or ("alloc" in mensaje and device in mensaje):
            print(f"   ❌ batch_size={batch_size} ({'bf16' if usar_amp else 'fp32'}): memoria insuficiente. Se omite.")
            return None
        raise


def extrapolar(tokens_por_seg):
    print(f"\n📈 Extrapolación con la velocidad REAL medida (~{tokens_por_seg:,.1f} tokens/seg):")
    for corpus in [50_000_000, 100_000_000, 300_000_000, 1_000_000_000]:
        segundos = corpus / tokens_por_seg
        horas = segundos / 3600
        dias = horas / 24
        print(f"   1 época sobre {corpus/1e6:.0f}M tokens -> ~{horas:,.1f} horas (~{dias:.1f} días)")


def main():
    print(f"🖥️  Dispositivo: {device.upper()}")
    if device == "cpu":
        print("⚠️ No se detectó ni CUDA ni MPS: esto va a ir MUY lento. Verifica tu instalación de PyTorch.")

    bf16_ok = bf16_disponible_tecnicamente()
    precisiones_a_probar = [False, True] if bf16_ok else [False]
    if bf16_ok:
        print("⚡ bf16 disponible técnicamente aquí -- se medirá junto a fp32 para ver cuál rinde MÁS RÁPIDO de verdad (no se asume).")
    else:
        print("🐢 bf16 no disponible aquí -- se mide solo en fp32.")

    data = cargar_datos()
    if data is None:
        print(f"❌ No se encontró {DATOS_BIN}. Genera algo de corpus primero con preparar_corpus_bin.py o entrenar_gui.py.")
        return
    print(f"📊 Tokens disponibles en el .bin: {len(data):,}")

    block_size = CONFIG_DEFAULT['block_size']

    resultados = []
    for bs in BATCH_SIZES_A_PROBAR:
        for usar_amp in precisiones_a_probar:
            etiqueta = "bf16" if usar_amp else "fp32"
            print(f"\n🔬 Probando batch_size={bs}, precisión={etiqueta} (block_size={block_size}, {N_PASOS_WARMUP} calentamiento + {N_PASOS_MEDIDOS} medidos)...")
            r = medir_batch_size(data, bs, block_size, usar_amp)
            if r:
                linea_mem = f" | memoria: ~{r['memoria_mb']:.0f} MB" if r["memoria_mb"] else ""
                print(f"   ✅ {r['tokens_por_seg']:,.1f} tokens/seg  ({r['segundos']:.2f}s para {bs * block_size * N_PASOS_MEDIDOS:,} tokens){linea_mem}")
                resultados.append(r)

    if not resultados:
        print("\n❌ Ninguna combinación probada funcionó. Revisa los errores de memoria de arriba.")
        return

    print("\n" + "=" * 70)
    print("RESUMEN (todas las combinaciones probadas, ordenadas de más a menos rápida)")
    print("=" * 70)
    resultados_ordenados = sorted(resultados, key=lambda r: -r["tokens_por_seg"])
    mejor = resultados_ordenados[0]
    for r in resultados_ordenados:
        marca = " 👈 la mejor combinación" if r is mejor else ""
        print(f"  batch_size={r['batch_size']:>2}  precisión={r['precision']:>4}  ->  {r['tokens_por_seg']:>8,.1f} tokens/seg{marca}")

    print(
        f"\nRecomendación: usa batch_size={mejor['batch_size']} "
        f"({'con mixed precision (bf16) -- ya se activa solo, motor_entrenamiento.py lo detecta igual' if mejor['precision'] == 'bf16' else 'en fp32 estándar -- mixed precision no ayuda en este hardware'}) "
        f"para el mejor rendimiento medido en esta máquina."
    )
    extrapolar(mejor["tokens_por_seg"])


if __name__ == "__main__":
    main()
