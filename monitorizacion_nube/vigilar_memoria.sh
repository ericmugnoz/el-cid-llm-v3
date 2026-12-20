#!/bin/bash
# ==============================================================================
# vigilar_memoria.sh
#
# Registra periódicamente el uso REAL de memoria del sistema (límite del
# propio contenedor, no el del host físico -- ver el aviso de free -h
# engañoso que ya tuvimos) y de la GPU, en un archivo de log independiente
# del entrenamiento. Pensado para correr en una ventana de tmux SEPARADA,
# en paralelo al entrenamiento -- así, si el proceso de entrenamiento muere
# sin dejar ningún rastro (como pasó antes), este log sigue corriendo por
# su cuenta y muestra la TENDENCIA de memoria en los minutos previos al
# fallo, en vez de quedarnos con un silencio total otra vez.
#
# Uso:
#   ./vigilar_memoria.sh [intervalo_segundos]
#
#   intervalo_segundos: cada cuánto registrar (por defecto: 60s)
#
# Se detiene con Ctrl+C en su propia ventana de tmux -- no afecta al
# entrenamiento, que corre en una ventana distinta.
# ==============================================================================

INTERVALO="${1:-60}"
LOG_MEMORIA="memoria_log.txt"

marca_tiempo() {
    date "+%H:%M:%S"
}

# Límite REAL de memoria del contenedor (no el total del host, que free -h
# muestra de forma engañosa -- ver la lección que ya tuvimos con esto).
limite_memoria_bytes() {
    cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null
}

uso_memoria_actual_bytes() {
    cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null
}

LIMITE_BYTES=$(limite_memoria_bytes)
# Algunos sistemas devuelven la palabra "max" cuando no hay límite; otros
# devuelven un número astronómico (el valor máximo de int64, usado como
# "sin límite" en cgroups) -- ambos casos significan lo mismo: no hay techo
# real que mostrar como porcentaje útil.
if [ -n "$LIMITE_BYTES" ] && [ "$LIMITE_BYTES" != "max" ] && [ "$LIMITE_BYTES" -lt 1000000000000000 ] 2>/dev/null; then
    LIMITE_GB=$(awk "BEGIN {printf \"%.1f\", $LIMITE_BYTES / 1000000000}")
    echo "[$(marca_tiempo)] 🛡️  Vigilancia de memoria activa. Límite real del contenedor: ${LIMITE_GB}GB. Intervalo: ${INTERVALO}s." | tee -a "$LOG_MEMORIA"
else
    LIMITE_GB="desconocido"
    echo "[$(marca_tiempo)] ⚠️  No se pudo leer un límite de memoria real (o el contenedor no tiene límite fijado) -- se registrará el uso igualmente, sin porcentaje sobre el límite." | tee -a "$LOG_MEMORIA"
fi

while true; do
    USO_BYTES=$(uso_memoria_actual_bytes)

    if [ -n "$USO_BYTES" ]; then
        USO_GB=$(awk "BEGIN {printf \"%.2f\", $USO_BYTES / 1000000000}")
        if [ "$LIMITE_GB" != "desconocido" ]; then
            PORCENTAJE=$(awk "BEGIN {printf \"%.1f\", ($USO_BYTES / $LIMITE_BYTES) * 100}")
            LINEA_MEM="Memoria del contenedor: ${USO_GB}GB / ${LIMITE_GB}GB (${PORCENTAJE}%)"
        else
            LINEA_MEM="Memoria del contenedor: ${USO_GB}GB (límite desconocido)"
        fi
    else
        LINEA_MEM="Memoria del contenedor: no se pudo leer"
    fi

    # GPU, si nvidia-smi está disponible -- memoria de VRAM usada, para
    # tener ambas cifras (sistema Y GPU) en el mismo sitio y momento exacto.
    if command -v nvidia-smi &> /dev/null; then
        GPU_MEM=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
        LINEA_GPU=" | GPU VRAM: ${GPU_MEM} MiB"
    else
        LINEA_GPU=""
    fi

    echo "[$(marca_tiempo)] ${LINEA_MEM}${LINEA_GPU}" | tee -a "$LOG_MEMORIA"

    sleep "$INTERVALO"
done
