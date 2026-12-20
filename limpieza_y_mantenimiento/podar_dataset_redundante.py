"""
podar_dataset_redundante.py

Usa la MISMA detección de verificar_diversidad_redaccion.py (mismos
umbrales, mismo criterio) para encontrar grupos de respuestas con
apertura de redacción parecida, y poda cada grupo grande hasta dejar
como máximo --max-por-grupo entradas -- conservando siempre las
primeras que aparecen en el archivo (orden estable y predecible, no
una selección "inteligente" que sería difícil de auditar a mano).

Las entradas que NO caen en ningún grupo de 3+ nunca se tocan, solo se
poda dentro de los grupos ya detectados.

Uso:
    python3 podar_dataset_redundante.py --dry-run
    python3 podar_dataset_redundante.py --max-por-grupo 3
    python3 podar_dataset_redundante.py --max-por-grupo 2 --umbral 0.25
"""
import argparse
import json
import os
import shutil
from datetime import datetime

from verificar_diversidad_redaccion import cargar_aperturas, agrupar_aperturas_similares

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")


def main():
    parser = argparse.ArgumentParser(description="Poda grupos de respuestas con redacción de apertura repetida, dejando como máximo N por grupo.")
    parser.add_argument("--dataset", type=str, default=DATASET_PATH, help="Ruta al dataset .jsonl")
    parser.add_argument("--max-por-grupo", type=int, default=3, help="Cuántas entradas conservar como máximo de cada grupo detectado (por defecto: 3)")
    parser.add_argument("--palabras-apertura", type=int, default=12, help="Igual que en verificar_diversidad_redaccion.py (por defecto: 12)")
    parser.add_argument("--umbral", type=float, default=0.2, help="Igual que en verificar_diversidad_redaccion.py (por defecto: 0.2)")
    parser.add_argument("--dry-run", action="store_true", help="Solo muestra qué se podaría, sin tocar el archivo")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"❌ No se encontró el dataset en {args.dataset}")
        return

    with open(args.dataset, encoding="utf-8") as f:
        lineas_crudas = f.readlines()
    print(f"📄 Archivo: {args.dataset}")
    print(f"📊 Líneas totales: {len(lineas_crudas):,}\n")

    entradas = cargar_aperturas(args.dataset, args.palabras_apertura)
    grupos = agrupar_aperturas_similares(entradas, args.umbral)

    if not grupos:
        print("✅ No hay grupos de 3+ que podar -- el dataset ya está limpio según este criterio. Nada que hacer.")
        return

    numeros_a_eliminar = set()
    resumen_grupos = []
    for grupo in grupos:
        # grupo es una lista de (num, pregunta, apertura), en el mismo orden
        # en que aparecen en el archivo -- se conservan las primeras
        # --max-por-grupo, se poda el resto.
        a_conservar = grupo[:args.max_por_grupo]
        a_podar = grupo[args.max_por_grupo:]
        for num, pregunta, apertura in a_podar:
            numeros_a_eliminar.add(num)
        resumen_grupos.append((len(grupo), len(a_conservar), len(a_podar), grupo[0][2]))

    total_podado = len(numeros_a_eliminar)
    print(f"📋 {len(grupos)} grupos detectados, se podarían {total_podado} entradas en total:\n")
    for tamano_grupo, n_conservar, n_podar, apertura_ejemplo in sorted(resumen_grupos, key=lambda x: -x[2]):
        if n_podar > 0:
            print(f"   Grupo de {tamano_grupo} → conserva {n_conservar}, poda {n_podar}  (\"{apertura_ejemplo[:60]}...\")")

    print(f"\n📊 Resultado: {len(lineas_crudas)} líneas actuales → {len(lineas_crudas) - total_podado} tras podar")

    if args.dry_run:
        print("\n(--dry-run: no se ha tocado el archivo.)")
        return

    ruta_backup = f"{args.dataset}.backup_antes_de_podar_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(args.dataset, ruta_backup)
    print(f"\n✅ Copia de seguridad creada: {os.path.basename(ruta_backup)}")

    lineas_finales = [linea for i, linea in enumerate(lineas_crudas, start=1) if i not in numeros_a_eliminar]
    with open(args.dataset, "w", encoding="utf-8") as f:
        f.writelines(lineas_finales)

    print(f"✅ Podadas {total_podado} entradas redundantes. {len(lineas_finales):,} líneas restantes.")
    print("\nVuelve a ejecutar verificar_diversidad_redaccion.py para confirmar que la redundancia bajó,")
    print("y verificar_dataset_sft.py para confirmar que el dataset sigue siendo válido.")


if __name__ == "__main__":
    main()
