#!/bin/bash
# organizar_datasets.sh
#
# Organiza todos los archivos de dataset del proyecto El Cid v3
# en una estructura de carpetas limpia dentro de "datasets/".
#
# Uso:
#   chmod +x organizar_datasets.sh
#   ./organizar_datasets.sh
#
# Ejecutar desde la carpeta raíz del proyecto:
#   /Users/ericmunoz/Desktop/LLM El Cid v3/

set -e
BASE="$(cd "$(dirname "$0")/.." && pwd)"
DATASETS="$BASE/datos/datasets"

echo "📁 Organizando datasets en: $DATASETS"
echo ""

# ==============================================================================
# ESTRUCTURA DE CARPETAS
# ==============================================================================
mkdir -p "$DATASETS/sft"                 # Datasets para ajuste fino completo (.jsonl)
mkdir -p "$DATASETS/lora/identidad"      # Adaptador LoRA — identidad del modelo
mkdir -p "$DATASETS/lora/honestidad"     # Adaptador LoRA — honestidad epistémica
mkdir -p "$DATASETS/lora/experto_llms"  # Adaptador LoRA — conocimiento técnico LLMs
mkdir -p "$DATASETS/raw_txt"       # Lotes en formato .txt (para importar con ampliar_dataset_txt_gui.py)
mkdir -p "$DATASETS/originales"    # Copias de seguridad de los archivos originales sin separar
mkdir -p "$BASE/datos/adaptadores"            # Archivos .pth de adaptadores LoRA entrenados

# ==============================================================================
# SFT — AJUSTE FINO COMPLETO
# ==============================================================================
echo "📦 SFT (ajuste fino completo)..."
for f in \
    "profesor_dataset_sft_generalista.jsonl" \
    "profesor_dataset_500M.jsonl"; do
    if [ -f "$BASE/$f" ]; then
        mv "$BASE/$f" "$DATASETS/sft/$f"
        echo "   ✅ $f"
    fi
done

# ==============================================================================
# LoRA — ADAPTADORES ESPECÍFICOS
# ==============================================================================
echo ""
echo "🔧 LoRA — adaptadores específicos..."

for f in "dataset_lora_identidad.jsonl"; do
    if [ -f "$BASE/$f" ]; then
        mv "$BASE/$f" "$DATASETS/lora/identidad/$f"
        echo "   ✅ identidad/$f"
    fi
done

for f in "dataset_lora_honestidad.jsonl"; do
    if [ -f "$BASE/$f" ]; then
        mv "$BASE/$f" "$DATASETS/lora/honestidad/$f"
        echo "   ✅ honestidad/$f"
    fi
done

for f in "dataset_lora_experto_llms.jsonl"; do
    if [ -f "$BASE/$f" ]; then
        mv "$BASE/$f" "$DATASETS/lora/experto_llms/$f"
        echo "   ✅ experto_llms/$f"
    fi
done

# ==============================================================================
# RAW TXT — LOTES SIN IMPORTAR (para ampliar_dataset_txt_gui.py)
# ==============================================================================
echo ""
echo "📄 Lotes .txt sin importar..."
for f in "$BASE"/dataset_generalista_cotidiano_lote*.txt \
         "$BASE"/dataset_mixto_lote*.txt \
         "$BASE"/dataset_identidad_agresivo_lote*.txt; do
    if [ -f "$f" ]; then
        nombre=$(basename "$f")
        mv "$f" "$DATASETS/raw_txt/$nombre"
        echo "   ✅ $nombre"
    fi
done

# ==============================================================================
# ORIGINALES — COPIAS SIN SEPARAR (referencia)
# ==============================================================================
echo ""
echo "🗄️  Archivos originales (referencia)..."
for f in \
    "dataset_segunda_pasada_identidad_honestidad.jsonl" \
    "hf_spanish_5k.jsonl"; do
    if [ -f "$BASE/$f" ]; then
        mv "$BASE/$f" "$DATASETS/originales/$f"
        echo "   ✅ $f"
    fi
done

# ==============================================================================
# BANCOS DE TEMAS (se quedan donde están, los usa Ollama directamente)
# ==============================================================================
echo ""
echo "📂 Bancos de temas (.txt) — se quedan en raíz para Ollama:"
for f in "$BASE"/bancos_temas_*.txt; do
    if [ -f "$f" ]; then
        echo "   📌 $(basename $f) (no se mueve)"
    fi
done

# ==============================================================================
# RESULTADO FINAL
# ==============================================================================
echo ""
echo "======================================================"
echo "✅ Estructura final:"
find "$DATASETS" -type f | sort | while read ruta; do
    echo "   ${ruta#$BASE/}"
done
echo ""
# Mover adaptadores .pth si existen en raíz
echo ""
echo "🔌 Adaptadores LoRA..."
for f in "$BASE"/adaptador_lora*.pth; do
    if [ -f "$f" ]; then
        nombre=$(basename "$f")
        mv "$f" "$BASE/datos/adaptadores/$nombre"
        echo "   ✅ datos/adaptadores/$nombre"
    fi
done

echo "Recuerda actualizar las rutas en la interfaz de ajuste fino"
echo "si antes apuntaban directamente a la raíz del proyecto."
