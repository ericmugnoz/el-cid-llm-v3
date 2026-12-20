"""
entrenar_nube.py

Versión SIN interfaz gráfica de entrenar_gui.py, pensada para correr en una
GPU alquilada (RunPod, Vast.ai, Lambda...) por SSH, sin necesidad de exponer
ningún puerto ni mantener un navegador abierto. Reutiliza exactamente el
mismo motor de entrenamiento que la versión local (motor_entrenamiento.py):
misma reanudación desde checkpoint, mismo mixed precision decidido por
medición, mismos checkpoints periódicos -- y ahora también MULTI-GPU real.

REQUISITOS EN LA MÁQUINA DE LA NUBE
------------------------------------
    pip install torch numpy tiktoken --break-system-packages

NO hace falta gradio ni pypdf aquí.

ARCHIVOS QUE NECESITAS SUBIR A LA GPU ALQUILADA
-------------------------------------------------
    modelo.py
    motor_entrenamiento.py
    entrenar_nube.py                          (este archivo)
    cache_y_datasets/datos_entrenamiento.bin  (tu corpus ya preparado)

    rsync -avz --progress \\
        modelo.py motor_entrenamiento.py entrenar_nube.py \\
        cache_y_datasets/ \\
        usuario@IP_DE_LA_GPU:~/el_cid_v3/

CÓMO LANZARLO CON UNA SOLA GPU (para que sobreviva si se corta la conexión SSH)
-----------------------------------------------------------------------------------
Usa tmux o screen -- si el entrenamiento corre solo en la sesión SSH directa
y se corta la conexión, el proceso muere con ella:

    tmux new -s entrenamiento
    cd ~/el_cid_v3
    python3 entrenar_nube.py --epochs 1 --batch-size 8 --lr 3e-4

    # Para salir de tmux SIN matar el proceso: Ctrl+B, luego D
    # Para volver a entrar más tarde: tmux attach -t entrenamiento

CÓMO LANZARLO CON VARIAS GPUs (torchrun)
-------------------------------------------
Si alquilaste una máquina con varias GPUs (por ejemplo, 2x o 4x RTX 3090),
NO lances este script con `python3` directamente -- usa `torchrun`, que
arranca un proceso por cada GPU automáticamente:

    tmux new -s entrenamiento
    cd ~/el_cid_v3
    torchrun --nproc_per_node=4 entrenar_nube.py --epochs 1 --batch-size 8 --lr 3e-4

    # --nproc_per_node = número de GPUs de ESTA máquina (4 en el ejemplo).
    # --batch-size sigue siendo POR GPU, no el total -- con 4 GPUs y
    #   batch-size=8, el batch efectivo real es 32.

motor_entrenamiento.py detecta solo si se lanzó con torchrun (mirando las
variables de entorno que torchrun define) y activa DistributedDataParallel
automáticamente -- no hay que cambiar nada más en el comando salvo anteponer
`torchrun --nproc_per_node=N`. Con una sola GPU, `python3` normal sigue
funcionando exactamente igual que siempre.

CUANDO TERMINE
----------------
Descarga el checkpoint resultante de vuelta a tu Mac:

    rsync -avz --progress usuario@IP_DE_LA_GPU:~/el_cid_v3/cerebro_el_cid_500M.pth ./

Y no olvides APAGAR la instancia en el panel de tu proveedor de nube --
el cobro es por hora mientras esté encendida, siga entrenando o no.
"""
import argparse
import datetime
import os

from motor_entrenamiento import bucle_entrenamiento, inicializar_distribuido, device, CHECKPOINT_PTH, DATOS_BIN


def log(mensaje, es_principal=True):
    if not es_principal:
        return
    marca = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{marca}] {mensaje}", flush=True)


def _memoria_actual_gb():
    """
    NUEVO: lee el uso de memoria real del PROPIO proceso (RSS) directamente
    de /proc/self/status -- funciona incluso en contenedores restringidos
    donde herramientas como `free` o `dmesg` pueden estar bloqueadas. Se usa
    para dejar un rastro en el log del uso de memoria a lo largo del
    entrenamiento -- si el proceso muere sin ningún error (por ejemplo, por
    un SIGKILL de un OOM-killer, que no se puede capturar con try/except),
    al menos queda registrado cómo iba creciendo la memoria antes de morir.
    """
    try:
        with open("/proc/self/status") as f:
            for linea in f:
                if linea.startswith("VmRSS:"):
                    kb = int(linea.split()[1])
                    return kb / (1024 * 1024)
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Pre-entrenamiento de El Cid v3 sin interfaz gráfica, para correr en una o varias GPU alquiladas."
    )
    parser.add_argument("--epochs", type=int, default=1, help="Número de épocas (por defecto: 1)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size POR GPU (no el total). Por defecto: 8.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate máximo (por defecto: 3e-4)")
    args = parser.parse_args()

    rank, world_size, local_rank, es_principal, device_str = inicializar_distribuido()

    log(f"Dispositivo: {device.upper()} | GPUs en uso: {world_size}", es_principal)
    if device == "cpu":
        log("No se detectó GPU (ni CUDA ni MPS). Verifica que la instancia realmente tenga GPU asignada.", es_principal)

    log(f"Dataset: {DATOS_BIN}", es_principal)
    log(f"Checkpoint: {CHECKPOINT_PTH}", es_principal)
    log(f"Epocas={args.epochs} | Batch Size por GPU={args.batch_size} | Batch efectivo={args.batch_size * world_size} | LR={args.lr}", es_principal)
    mem_inicial = _memoria_actual_gb()
    if mem_inicial is not None:
        log(f"Memoria RSS al arrancar: {mem_inicial:.1f} GB", es_principal)
    log("Iniciando...\n", es_principal)

    try:
        # pausa_tras_checkpoint_segundos=0: en la nube (pagando por hora,
        # sin nadie mirando la consola en tiempo real la mayor parte del
        # entrenamiento) esa ventana no aporta nada -- Ctrl+C sigue siendo
        # seguro en cualquier momento gracias a los checkpoints periódicos,
        # solo que sin pagar el tiempo de espera de cientos de pausas.
        for mensaje in bucle_entrenamiento(args.epochs, args.batch_size, args.lr,
                                            pausa_tras_checkpoint_segundos=0):
            log(mensaje, es_principal)
            # NUEVO: registrar memoria cada vez que se guarda un checkpoint
            # (ya viene marcado en el propio mensaje) -- suficiente
            # resolución para ver una tendencia sin saturar el log con una
            # línea por cada paso.
            if "Checkpoint guardado" in mensaje:
                mem_actual = _memoria_actual_gb()
                if mem_actual is not None:
                    log(f"   (memoria RSS en este punto: {mem_actual:.1f} GB)", es_principal)
    except KeyboardInterrupt:
        log("\nInterrumpido manualmente (Ctrl+C). El ultimo checkpoint periodico guardado se conserva.", es_principal)
        log("Puedes relanzar este mismo comando para reanudar desde ahi.", es_principal)
    except Exception as e:
        # NUEVO: antes solo se capturaba KeyboardInterrupt -- cualquier otro
        # error (RuntimeError de CUDA, error de disco, etc.) se propagaba
        # sin dejar ningún mensaje explicativo en el log, más allá del
        # traceback estándar de Python (que SÍ debería verse, a diferencia
        # de un SIGKILL, que no se puede capturar de ninguna forma). Este
        # bloque no cambia ese comportamiento -- solo añade un mensaje claro
        # y con marca de tiempo antes de dejar que el error se propague.
        log(f"\n❌ Error no controlado: {type(e).__name__}: {e}", es_principal)
        log("El último checkpoint periódico guardado sigue intacto en disco.", es_principal)
        raise


if __name__ == "__main__":
    main()
