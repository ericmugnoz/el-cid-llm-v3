#!/bin/bash
# ==============================================================================
# vigilar_backup_drive.sh
#
# Sube el checkpoint actual a Google Drive cada cierto tiempo, vía rclone,
# corriendo en segundo plano en paralelo al entrenamiento -- sin necesidad
# de acordarse de hacerlo a mano. Pensado para complementar (no sustituir)
# el checkpoint local: si la instancia entera desapareciera por algún
# motivo, siempre queda una copia reciente fuera de ella.
#
# Requiere haber configurado `rclone config` una vez antes (ver guía).
#
# Uso:
#   ./vigilar_backup_drive.sh [remoto] [intervalo_segundos]
#
#   remoto: nombre del remoto de rclone configurado (por defecto: drive)
#   intervalo_segundos: cada cuánto hacer backup (por defecto: 14400 = 4h)
#
# No sube nada si el checkpoint no existe todavía, o si ya está siendo
# escrito en ese instante (ver la comprobación de .tmp_guardando) -- para
# no subir un archivo a medio guardar.
# ==============================================================================

REMOTO="${1:-drive}"
INTERVALO="${2:-14400}"

BASE_DIR="/workspace/el_cid"
CHECKPOINT="$BASE_DIR/cerebro_el_cid_500M.pth"
LOG_BACKUP="$BASE_DIR/backup_drive_log.txt"

marca_tiempo() {
    date "+%H:%M:%S"
}

registrar() {
    echo "[$(marca_tiempo)] $1" | tee -a "$LOG_BACKUP"
}

# Comprobación inicial: rclone instalado y el remoto configurado.
if ! command -v rclone &> /dev/null; then
    registrar "❌ rclone no está instalado. Instálalo con: curl https://rclone.org/install.sh | sudo bash"
    exit 1
fi

if ! rclone listremotes | grep -q "^${REMOTO}:$"; then
    registrar "❌ El remoto '${REMOTO}' no está configurado. Ejecuta 'rclone config' primero."
    exit 1
fi

registrar "🛡️  Backup automático a Drive activo. Remoto: ${REMOTO}: | Intervalo: ${INTERVALO}s (~$(awk "BEGIN {printf \"%.1f\", $INTERVALO/3600}")h)"

while true; do
    if [ ! -f "$CHECKPOINT" ]; then
        registrar "⚠️  Todavía no existe ningún checkpoint -- se omite este ciclo."
    elif [ -f "${CHECKPOINT}.tmp_guardando" ]; then
        # El entrenamiento está guardando un checkpoint nuevo justo ahora --
        # se espera al siguiente ciclo para no subir un archivo a medias
        # (el checkpoint real, CHECKPOINT_PTH, en sí nunca está a medias
        # gracias a la escritura atómica, pero por prudencia se evita
        # coincidir justo con el instante del guardado).
        registrar "⏳ Guardado de checkpoint en curso ahora mismo -- se omite este ciclo, se reintenta en el siguiente."
    else
        # CORREGIDO (riesgo real detectado antes de que llegara a pasar):
        # borrar la versión vieja ANTES de subir la nueva dejaría una
        # ventana peligrosa -- si la subida se corta a mitad (red, lo que
        # sea), te quedarías sin NINGÚN backup válido, peor que no tener
        # este script en absoluto. El orden seguro es: subir primero a un
        # nombre temporal, confirmar que llegó completo, y SOLO ENTONCES
        # borrar la versión vieja y renombrar la nueva a su nombre final --
        # así siempre hay al menos una versión válida en Drive en todo
        # momento, incluso si algo falla a mitad de camino.
        registrar "☁️  Subiendo checkpoint a ${REMOTO}: (nombre temporal, hasta confirmar que llega completo)..."
        rclone copyto "$CHECKPOINT" "${REMOTO}:cerebro_el_cid_500M.pth.nuevo" --progress 2>&1 | tee -a "$LOG_BACKUP"
        # CORREGIDO (bug real encontrado en las pruebas): al canalizar a
        # `tee`, `if rclone ... | tee ...` comprueba el código de salida de
        # `tee` (casi siempre 0), NO el de `rclone` -- así que un fallo real
        # de la subida pasaba desapercibido como si hubiera sido un éxito,
        # y el script habría seguido adelante borrando la versión buena
        # antigua sin tener ninguna nueva completa que ponerle detrás.
        # PIPESTATUS[0] da el código de salida real del primer comando de
        # la tubería (rclone), no el de tee -- mismo patrón ya usado
        # correctamente en vigilar_y_reiniciar.sh.
        codigo_subida=${PIPESTATUS[0]}
        if [ "$codigo_subida" -eq 0 ]; then
            registrar "✅ Subida completa. Sustituyendo la versión anterior..."
            rclone delete "${REMOTO}:cerebro_el_cid_500M.pth" --ignore-errors 2>&1 | tee -a "$LOG_BACKUP"
            rclone moveto "${REMOTO}:cerebro_el_cid_500M.pth.nuevo" "${REMOTO}:cerebro_el_cid_500M.pth" 2>&1 | tee -a "$LOG_BACKUP"
            registrar "✅ Backup completado. Solo queda esta versión en Drive."
        else
            registrar "❌ La subida falló o se cortó a mitad (código: $codigo_subida) -- la versión anterior en Drive sigue intacta, sin tocar. Se reintentará en el siguiente ciclo."
            rclone delete "${REMOTO}:cerebro_el_cid_500M.pth.nuevo" --ignore-errors 2>&1 | tee -a "$LOG_BACKUP"
        fi
    fi

    sleep "$INTERVALO"
done
