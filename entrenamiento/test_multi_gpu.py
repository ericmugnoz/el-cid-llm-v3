"""
test_multi_gpu.py

Script de diagnóstico para verificar que el entrenamiento distribuido (DDP)
funciona correctamente ANTES de lanzar un entrenamiento real de días.
Comprueba, en este orden:

  1. Que cada proceso ve su propia GPU correctamente (nombre, dispositivo).
  2. Que la comunicación entre GPUs (NCCL) funciona DE VERDAD -- no solo que
     "no da error", se verifica el RESULTADO NUMÉRICO de una operación
     colectiva (all_reduce) contra el valor que matemáticamente debería dar.
  3. La prueba definitiva: entrena unos pocos pasos reales con el modelo
     real (ElCidV3, con una configuración diminuta para que sea rápido) en
     modo DDP, dando a CADA proceso datos DISTINTOS a propósito, y comprueba
     que los pesos del modelo quedan EXACTAMENTE IGUALES en todas las GPUs
     al final. Si los gradientes no se estuvieran sincronizando de verdad,
     cada GPU habría aprendido algo ligeramente distinto (vio datos
     distintos) y los pesos DIVERGERÍAN -- que eso no pase es la prueba de
     que la sincronización real está funcionando, no solo que "no hay
     ningún traceback".

LANZAMIENTO
------------
    torchrun --nproc_per_node=N test_multi_gpu.py

    (sustituye N por el número de GPUs que tenga la instancia alquilada)

Con una sola GPU también se puede lanzar (torchrun --nproc_per_node=1),
aunque ahí no hay nada que sincronizar entre procesos -- sirve sobre todo
para confirmar que torchrun/CUDA están bien instalados antes de meterte
con varias GPUs a la vez.

NOTA: no se pudo ejecutar este script contra hardware real (multi-GPU) al
escribirlo -- pruébalo tú en la instancia alquilada y pégame la salida si
algo falla. La lógica de cada paso está comentada para que sea fácil ver
en qué punto exacto se rompería si hay un problema real de configuración.
"""
import os
import sys
import hashlib

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# modelo.py está en la raíz del proyecto; este script vive en entrenamiento/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo import ElCidV3
from motor_entrenamiento import inicializar_distribuido

# Configuración DIMINUTA a propósito -- esto no valida la arquitectura en sí
# (eso ya lo hace test_rope_smoke.py), solo necesita ser rápida para probar
# la sincronización entre procesos sin esperar minutos.
CONFIG_PRUEBA = {
    'vocab_size': 259,
    'n_embd': 32,
    'n_head': 4,
    'n_layer': 2,
    'block_size': 16,
    'dropout': 0.0,
    'rope_theta': 10000.0,
}

N_PASOS_PRUEBA = 5


def log(rank, mensaje):
    print(f"[rank {rank}] {mensaje}", flush=True)


def main():
    rank, world_size, local_rank, es_principal, device_str = inicializar_distribuido()

    log(rank, f"Arrancado. world_size={world_size} | local_rank={local_rank} | device={device_str}")

    if device_str.startswith("cuda"):
        log(rank, f"GPU asignada: {torch.cuda.get_device_name(local_rank)}")

    if world_size == 1:
        log(rank, "Solo 1 proceso -- no hay nada que sincronizar entre GPUs todavía.")
        log(rank, "Esto confirma que torchrun/CUDA arrancan bien. Relanza con --nproc_per_node=N (N>1) para la prueba real de sincronización.")
        return

    # --------------------------------------------------------------------
    # PASO 1: comunicación cruda entre GPUs (all_reduce)
    # --------------------------------------------------------------------
    log(rank, "Paso 1/3: probando comunicación entre GPUs (all_reduce)...")
    tensor = torch.tensor([float(rank)], device=device_str)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    esperado = sum(range(world_size))  # 0+1+2+...+(world_size-1)
    if abs(tensor.item() - esperado) < 1e-6:
        log(rank, f"  OK: all_reduce dio {tensor.item()} (esperado {esperado})")
    else:
        log(rank, f"  FALLO: all_reduce dio {tensor.item()}, se esperaba {esperado}. Revisa la instalación de NCCL/red entre GPUs.")
        return

    # --------------------------------------------------------------------
    # PASO 2: entrenar unos pasos reales en DDP con datos DISTINTOS por rank
    # --------------------------------------------------------------------
    log(rank, "Paso 2/3: entrenando unos pasos con DDP (modelo diminuto de prueba)...")

    # DDP() sincroniza automáticamente los pesos iniciales de rank 0 hacia
    # todos los demás procesos en el momento de envolver el modelo -- no
    # hace falta hacer nada especial para que todos empiecen igual.
    modelo_base = ElCidV3(CONFIG_PRUEBA).to(device_str)
    model = DDP(modelo_base, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ultima_loss = None
    for paso in range(N_PASOS_PRUEBA):
        # A PROPÓSITO: cada rank usa una semilla distinta, así que cada GPU
        # ve datos DIFERENTES en cada paso -- exactamente como pasará en el
        # entrenamiento real (cada GPU procesa su propio trozo del corpus).
        # Si la sincronización de gradientes fallara, esto haría que cada
        # GPU aprendiera algo distinto y los pesos divergieran.
        torch.manual_seed(rank * 1000 + paso)
        x = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (2, 8), device=device_str)
        y = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (2, 8), device=device_str)

        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        ultima_loss = loss.item()

    log(rank, f"  {N_PASOS_PRUEBA} pasos completados. Loss final en este rank: {ultima_loss:.4f}")

    # --------------------------------------------------------------------
    # PASO 3: verificar que los pesos son IDÉNTICOS en todas las GPUs
    # --------------------------------------------------------------------
    log(rank, "Paso 3/3: verificando que los pesos son idénticos en todas las GPUs...")
    hasher = hashlib.sha256()
    for p in modelo_base.parameters():
        hasher.update(p.detach().cpu().numpy().tobytes())
    hash_local = hasher.hexdigest()

    hashes_todos = [None] * world_size
    dist.all_gather_object(hashes_todos, hash_local)

    if es_principal:
        todos_iguales = len(set(hashes_todos)) == 1
        print()
        if todos_iguales:
            print(f"✅ ÉXITO: los pesos son EXACTAMENTE iguales en las {world_size} GPUs.")
            print("   Cada GPU vio datos distintos, pero terminó con el mismo modelo --")
            print("   eso solo puede pasar si la sincronización de gradientes (DDP) funciona de verdad.")
            print("   Puedes lanzar el entrenamiento real con confianza.")
        else:
            print(f"❌ FALLO: los pesos DIVERGEN entre GPUs -- algo va mal con la sincronización.")
            print("   NO lances el entrenamiento real todavía. Hashes por rank:")
            for i, h in enumerate(hashes_todos):
                print(f"     rank {i}: {h}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
