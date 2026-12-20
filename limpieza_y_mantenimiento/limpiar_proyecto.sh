#!/bin/bash
# limpiar_proyecto.sh
#
# Limpia el proyecto El Cid v3 antes de empezar de cero con el preentrenado.
# Elimina checkpoints de ajuste fino defectuosos, adaptadores mezclados,
# backups acumulados y archivos temporales.
#
# NUNCA borra:
#   - cerebro_el_cid_500M_preentrenado_v1.pth  (el preentrenado original, sagrado)
#   - datos/cache_y_datasets/datos_entrenamiento.bin  (el corpus tokenizado, costó semanas)
#   - Todos los scripts .py y .sh
#   - La carpeta datos/datasets/ y su contenido
#   - Los bancos de temas .txt
#
# Uso:
#   ./limpiar_proyecto.sh          <- dry-run (solo muestra, no borra nada)
#   ./limpiar_proyecto.sh --borrar <- borra de verdad tras confirmación

set -e
BASE="$(cd "$(dirname "$0")/.." && pwd)"
DRY_RUN=true

if [[ "$1" == "--borrar" ]]; then
    DRY_RUN=false
fi

if $DRY_RUN; then
    echo "🔍 MODO DRY-RUN — solo muestra qué se borraría, SIN borrar nada."
    echo "   Ejecuta con --borrar para borrar de verdad."
else
    echo "⚠️  MODO BORRADO REAL"
    read -p "¿Seguro que quieres borrar? Escribe 'si' para confirmar: " CONFIRM
    if [[ "$CONFIRM" != "si" ]]; then
        echo "Cancelado."
        exit 0
    fi
fi

echo ""
TOTAL_BYTES=0

borrar() {
    local ruta="$1"
    local motivo="$2"
    if [ -e "$ruta" ]; then
        local tam=$(du -sh "$ruta" 2>/dev/null | cut -f1)
        echo "   🗑️  $tam  ${ruta#$BASE/}  ($motivo)"
        if ! $DRY_RUN; then
            rm -rf "$ruta"
        fi
    fi
}

# ==============================================================================
# 1. CHECKPOINTS DE AJUSTE FINO DEFECTUOSOS
#    El preentrenado (preentrenado_v1) NUNCA se toca.
#    El checkpoint actual (sin sufijo) era el quinto intento fallido — se borra
#    porque vamos a reemplazarlo con una copia del preentrenado.
# ==============================================================================
echo "📦 Checkpoints de ajuste fino (se reemplazarán con el preentrenado)..."
borrar "$BASE/cerebro_el_cid_500M.pth" \
    "quinto intento SFT — comportamiento colapsado, se reemplaza con preentrenado"
borrar "$BASE/cerebro_el_cid_500M_ajustefino_v2.pth" \
    "segundo intento antiguo — superado"
borrar "$BASE/cerebro_el_cid_500M_intento4_referencia.pth" \
    "referencia del cuarto intento — ya no necesaria"

# Cualquier otro .pth que no sea el preentrenado ni adaptadores
for f in "$BASE"/cerebro_el_cid_500M_*.pth; do
    if [ -f "$f" ] && [[ "$f" != *"preentrenado_v1"* ]]; then
        borrar "$f" "checkpoint antiguo de ajuste fino"
    fi
done

# ==============================================================================
# 2. ADAPTADORES LORA MEZCLADOS
#    El primer adaptador que entrenamos hoy mezcla identidad y honestidad
#    en un solo archivo — ya no encaja con la arquitectura nueva (un LoRA
#    por comportamiento). Se borra para empezar con los nuevos separados.
# ==============================================================================
echo ""
echo "🔌 Adaptadores LoRA mezclados (arquitectura antigua)..."
borrar "$BASE/adaptador_lora.pth" \
    "adaptador mezclado identidad+honestidad — reemplazado por arquitectura de LoRAs separados"
borrar "$BASE/datos/adaptadores/adaptador_lora.pth" \
    "mismo adaptador mezclado en carpeta nueva"

# ==============================================================================
# 3. DATASET DE HUGGING FACE DESCARTADO
# ==============================================================================
echo ""
echo "📊 Datasets descartados..."
borrar "$BASE/hf_spanish_5k.jsonl" \
    "muestra de OysterCoreAI/SFT-General-Spanish-50K — descartada por redundancia de plantilla y estilo markdown"

# ==============================================================================
# 4. BACKUPS ACUMULADOS
#    Los scripts de ajuste fino generan backups automáticos antes de guardar
#    un checkpoint nuevo. Con 5 intentos y varios ciclos de guardado, pueden
#    acumularse varios GB de backups que ya no aportan nada.
# ==============================================================================
echo ""
echo "💾 Backups de checkpoints acumulados..."
for f in "$BASE"/*.backup_* "$BASE"/*.tmp "$BASE"/*.tmp_guardando; do
    [ -e "$f" ] && borrar "$f" "backup automático de ajuste fino"
done

# ==============================================================================
# 5. LOGS DE GENERACIÓN (opcionales, pesan poco pero ensucian)
# ==============================================================================
echo ""
echo "📋 Logs de generación Ollama (opcionales)..."
LOG_DIR="$BASE/datos/cache_y_datasets/dataset_logs"
if [ -d "$LOG_DIR" ]; then
    N_LOGS=$(ls "$LOG_DIR"/*.txt 2>/dev/null | wc -l)
    TAM_LOGS=$(du -sh "$LOG_DIR" 2>/dev/null | cut -f1)
    if [ "$N_LOGS" -gt 0 ]; then
        echo "   📋 $TAM_LOGS  cache_y_datasets/dataset_logs/  ($N_LOGS archivos de log)"
        if ! $DRY_RUN; then
            rm -f "$LOG_DIR"/*.txt
        fi
    fi
fi

# ==============================================================================
# RESULTADO Y SIGUIENTE PASO
# ==============================================================================
echo ""
echo "======================================================"
if $DRY_RUN; then
    echo "✅ DRY-RUN completado — nada fue borrado."
    echo ""
    echo "Si todo se ve correcto, ejecuta:"
    echo "   ./limpiar_proyecto.sh --borrar"
    echo ""
    echo "Después, restaura el preentrenado como base de trabajo:"
    echo "   cp cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth"
else
    echo "✅ Limpieza completada."
    echo ""
    echo "Siguiente paso — restaurar el preentrenado como base de trabajo:"
    echo "   cp cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth"
    echo ""
    echo "Y verificar que el preentrenado sigue intacto:"
    echo "   ls -lh cerebro_el_cid_500M_preentrenado_v1.pth"
fi

echo ""
echo "Lo que NUNCA se tocó:"
echo "   ✅ cerebro_el_cid_500M_preentrenado_v1.pth"
echo "   ✅ datos/cache_y_datasets/datos_entrenamiento.bin"
echo "   ✅ datos/datasets/ (todos los jsonl separados)"
echo "   ✅ Todos los scripts .py y .sh"
echo "   ✅ Bancos de temas .txt"
