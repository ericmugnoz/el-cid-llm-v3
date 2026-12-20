#!/bin/bash
# ==============================================================================
# vigilar_y_reiniciar.sh
#
# Envuelve entrenar_nube.py y lo relanza automáticamente si el proceso muere
# de forma inesperada -- un crash, un SIGKILL de un OOM-killer externo (que
# no se puede capturar con ningún try/except de Python), o cualquier otra
# caída que no sea una finalización limpia. Se apoya por completo en que
# motor_entrenamiento.py YA reanuda solo desde el último checkpoint guardado
# en cuanto encuentra el archivo -- este script no reinventa esa lógica,
# solo detecta la caída y vuelve a lanzar el mismo comando.
#
# Uso: exactamente los mismos argumentos que entrenar_nube.py:
#   ./vigilar_y_reiniciar.sh --epochs 1 --batch-size 2 --lr 3e-4
#
# Se detiene solo (sin reintentar) en dos casos:
#   1. El proceso termina con código de salida 0 -- esto cubre tanto un
#      entrenamiento COMPLETADO con éxito como una interrupción manual con
#      Ctrl+C (motor_entrenamiento.py maneja ambos casos limpiamente). En
#      cualquiera de los dos, reintentar solo sin que nadie lo pida no
#      tendría sentido.
#   2. Demasiados reinicios en poco tiempo (ver MAX_REINICIOS_EN_VENTANA) --
#      señal de un problema PERSISTENTE (checkpoint corrupto, datos
#      dañados, etc.) donde seguir reintentando solo gastaría cómputo de
#      pago sin ningún progreso real. Se detiene y avisa con claridad para
#      que alguien lo revise a mano, en vez de seguir intentándolo a ciegas.
# ==============================================================================

MAX_REINICIOS_EN_VENTANA=5
VENTANA_SEGUNDOS=3600      # 1 hora
ESPERA_ENTRE_REINICIOS=30  # segundos, para no encadenar reintentos pegados

LOG_SUPERVISOR="entrenamiento_log.txt"

marca_tiempo() {
    date "+%H:%M:%S"
}

registrar() {
    echo "[$(marca_tiempo)] $1" | tee -a "$LOG_SUPERVISOR"
}

reinicios_recientes=()

registrar "🛡️  Supervisor de auto-reinicio activo. Comando vigilado: entrenar_nube.py $*"

while true; do
    registrar "🚀 (Re)lanzando entrenar_nube.py..."

    python3 entrenar_nube.py "$@" 2>&1 | tee -a "$LOG_SUPERVISOR"
    # PIPESTATUS[0] es el código de salida REAL de python3, no el de `tee`
    # (que casi siempre es 0) -- sin esto, nunca detectaríamos un fallo.
    codigo_salida=${PIPESTATUS[0]}

    if [ "$codigo_salida" -eq 0 ]; then
        registrar "✅ El proceso terminó limpio (completado, o interrumpido a propósito con Ctrl+C). El supervisor se detiene -- no hay nada que reiniciar."
        exit 0
    fi

    ahora=$(date +%s)
    reinicios_recientes+=("$ahora")

    # Purga los reinicios que ya quedaron fuera de la ventana de 1 hora --
    # así "demasiados reinicios" se mide sobre una ventana móvil reciente,
    # no sobre el total acumulado de toda la vida del entrenamiento (que
    # podría durar semanas y acumular reinicios legítimos y espaciados).
    reinicios_en_ventana=()
    for t in "${reinicios_recientes[@]}"; do
        if (( ahora - t < VENTANA_SEGUNDOS )); then
            reinicios_en_ventana+=("$t")
        fi
    done
    reinicios_recientes=("${reinicios_en_ventana[@]}")

    registrar "⚠️  El proceso murió de forma inesperada (código de salida: $codigo_salida). Reinicios en la última hora: ${#reinicios_recientes[@]}/$MAX_REINICIOS_EN_VENTANA."

    if [ "${#reinicios_recientes[@]}" -ge "$MAX_REINICIOS_EN_VENTANA" ]; then
        registrar "❌ Demasiados reinicios en poco tiempo -- probablemente un problema persistente (no un fallo puntual). El supervisor se detiene para no seguir gastando cómputo de pago en un bucle de fallos. Revisa el log completo antes de relanzar a mano."
        exit 1
    fi

    registrar "⏳ Esperando ${ESPERA_ENTRE_REINICIOS}s antes de reintentar (reanudará solo desde el último checkpoint guardado)..."
    sleep "$ESPERA_ENTRE_REINICIOS"
done
