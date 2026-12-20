"""
limpiar_dataset_sft.py

Elimina automáticamente del dataset SFT consolidado (profesor_dataset_500M.jsonl)
cualquier entrada marcada por las comprobaciones de verificar_dataset_sft.py
(duplicados, código roto, demasiado largas, <thought> desbalanceado,
metacomentario de formato) -- reutiliza exactamente las mismas funciones de
detección, así que lo que aquí se borra es EXACTAMENTE lo que el propio
verificar_dataset_sft.py habría marcado como problema.

Hace una copia de seguridad con marca de tiempo antes de tocar nada.

Uso:
    python3 limpiar_dataset_sft.py
    python3 limpiar_dataset_sft.py --dry-run   # solo muestra qué borraría, no toca nada
"""
import argparse
import os
import shutil
from datetime import datetime

from verificar_dataset_sft import (
    DATASET_PATH,
    cargar_lineas_crudas,
    validar_json_y_estructura,
    verificar_codigo,
    verificar_duplicados,
    verificar_longitud,
    verificar_thought_balanceado,
    verificar_metacomentario_formato,
)


def main():
    parser = argparse.ArgumentParser(description="Elimina del dataset SFT cualquier entrada marcada como problemática.")
    parser.add_argument("--dry-run", action="store_true", help="Solo muestra qué se borraría, sin tocar el archivo")
    args = parser.parse_args()

    lineas = cargar_lineas_crudas()
    print(f"📄 Archivo: {DATASET_PATH}")
    print(f"📊 Líneas totales: {len(lineas):,}\n")

    entradas_validas, problemas_estructura = validar_json_y_estructura(lineas)

    numeros_a_borrar = set()
    motivos_por_linea = {}

    def _registrar(num, motivo):
        numeros_a_borrar.add(num)
        motivos_por_linea.setdefault(num, []).append(motivo)

    for num, motivo in verificar_codigo(entradas_validas):
        _registrar(num, f"código roto ({motivo})")

    duplicados_exactos, duplicados_difusos = verificar_duplicados(entradas_validas)
    for num, num_original in duplicados_exactos:
        _registrar(num, f"duplicado exacto de la línea {num_original}")
    for num, motivo in duplicados_difusos:
        _registrar(num, f"duplicado difuso ({motivo})")

    demasiado_largas, block_size = verificar_longitud(entradas_validas)
    for num, n_tokens in demasiado_largas:
        _registrar(num, f"supera la ventana de contexto ({n_tokens} > {block_size} tokens)")

    for num, n_abre, n_cierre in verificar_thought_balanceado(entradas_validas):
        _registrar(num, f"<thought> desbalanceado ({n_abre} aperturas, {n_cierre} cierres)")

    for num in verificar_metacomentario_formato(entradas_validas):
        _registrar(num, "metacomentario de formato")

    if not numeros_a_borrar:
        print("✅ Ninguna entrada marcada como problemática -- el dataset ya está limpio, nada que hacer.")
        return

    print(f"⚠️  {len(numeros_a_borrar)} entradas marcadas para eliminar:\n")
    for num in sorted(numeros_a_borrar):
        print(f"   Línea {num}: {', '.join(motivos_por_linea[num])}")

    if args.dry_run:
        print(f"\n(--dry-run: no se ha tocado el archivo. {len(lineas) - len(numeros_a_borrar)} líneas quedarían tras limpiar.)")
        return

    ruta_backup = f"{DATASET_PATH}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(DATASET_PATH, ruta_backup)
    print(f"\n✅ Copia de seguridad creada: {os.path.basename(ruta_backup)}")

    lineas_finales = [linea for i, linea in enumerate(lineas, start=1) if i not in numeros_a_borrar]
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        f.writelines(lineas_finales)

    print(f"✅ Eliminadas {len(numeros_a_borrar)} entradas. {len(lineas_finales):,} líneas restantes.")
    print(f"\nVuelve a ejecutar verificar_dataset_sft.py para confirmar que queda todo limpio.")


if __name__ == "__main__":
    main()
