"""
resumen_calidad_modelos.py

Lee log_calidad_modelos.csv (generado automáticamente por
generar_dataset_ollama_gui.py, una fila por cada tanda) y muestra un
resumen agregado por modelo, ordenado de mejor a peor tasa de éxito --
para decidir de un vistazo qué modelos conviene seguir usando y cuáles
descartar, sin tener que abrir el CSV a mano.

Uso:
    python3 resumen_calidad_modelos.py
"""
import csv
import os
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_CALIDAD_MODELOS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "log_calidad_modelos.csv")


def main():
    if not os.path.exists(LOG_CALIDAD_MODELOS):
        print(f"❌ No se encontró {LOG_CALIDAD_MODELOS}. Genera algo primero con generar_dataset_ollama_gui.py.")
        return

    stats = defaultdict(lambda: {
        "tandas": 0, "validos": 0, "plantilla": 0, "ingles": 0, "formato_roto": 0,
    })

    with open(LOG_CALIDAD_MODELOS, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            m = stats[fila["modelo"]]
            m["tandas"] += 1
            m["validos"] += int(fila["ejemplos_validos"])
            m["plantilla"] += int(fila["descartados_plantilla"])
            m["ingles"] += int(fila["descartados_ingles"])
            m["formato_roto"] += int(fila["descartados_formato_roto"])

    if not stats:
        print("⚠️  El log existe pero no tiene ninguna fila todavía.")
        return

    filas_resumen = []
    for modelo, m in stats.items():
        total_intentado = m["validos"] + m["plantilla"] + m["ingles"] + m["formato_roto"]
        tasa_exito = round(100 * m["validos"] / total_intentado, 1) if total_intentado else 0.0
        filas_resumen.append((modelo, m["tandas"], m["validos"], m["plantilla"], m["ingles"], m["formato_roto"], tasa_exito))

    # De mejor a peor tasa de éxito, para ver de un vistazo qué descartar
    filas_resumen.sort(key=lambda f: f[-1], reverse=True)

    print(f"{'Modelo':<22}{'Tandas':>8}{'Válidos':>9}{'Plantilla':>11}{'Inglés':>8}{'Fmt.roto':>10}{'Éxito':>9}")
    print("-" * 80)
    for modelo, tandas, validos, plantilla, ingles, formato_roto, tasa in filas_resumen:
        print(f"{modelo:<22}{tandas:>8}{validos:>9}{plantilla:>11}{ingles:>8}{formato_roto:>10}{tasa:>8.1f}%")

    print()
    peor = filas_resumen[-1]
    mejor = filas_resumen[0]
    if len(filas_resumen) > 1:
        print(f"👍 Mejor tasa de éxito: {mejor[0]} ({mejor[-1]:.1f}%)")
        print(f"👎 Peor tasa de éxito:  {peor[0]} ({peor[-1]:.1f}%)")
        if peor[-1] < 50:
            print(f"\n💡 '{peor[0]}' falla más de la mitad de las veces -- candidato claro a descartar.")


if __name__ == "__main__":
    main()
