"""
resumen_calidad_modelos_gui.py

Versión visual de resumen_calidad_modelos.py: misma lectura de
log_calidad_modelos.csv y el mismo cálculo de tasa de éxito por modelo,
pero mostrado como una gráfica de barras simple en vez de una tabla de
texto en la consola -- pensada para un vistazo rápido, sin tener que leer
columnas de números.

Uso:
    python3 resumen_calidad_modelos_gui.py
"""
import csv
import os
from collections import defaultdict

import gradio as gr
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_CALIDAD_MODELOS = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "log_calidad_modelos.csv")


def analizar_calidad_modelos():
    if not os.path.exists(LOG_CALIDAD_MODELOS):
        aviso = "❌ Todavía no hay datos -- genera algo primero con **Generar dataset de ajuste fino**."
        return aviso, pd.DataFrame(), pd.DataFrame(columns=["Modelo", "Tasa de éxito"])

    stats = defaultdict(lambda: {"tandas": 0, "validos": 0, "plantilla": 0, "ingles": 0, "formato_roto": 0})

    with open(LOG_CALIDAD_MODELOS, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            m = stats[fila["modelo"]]
            m["tandas"] += 1
            m["validos"] += int(fila["ejemplos_validos"])
            m["plantilla"] += int(fila["descartados_plantilla"])
            m["ingles"] += int(fila["descartados_ingles"])
            m["formato_roto"] += int(fila["descartados_formato_roto"])

    if not stats:
        aviso = "⚠️ El archivo de calidad existe pero todavía no tiene ninguna tanda registrada."
        return aviso, pd.DataFrame(), pd.DataFrame(columns=["Modelo", "Tasa de éxito"])

    filas = []
    for modelo, m in stats.items():
        total_intentado = m["validos"] + m["plantilla"] + m["ingles"] + m["formato_roto"]
        tasa_exito = round(100 * m["validos"] / total_intentado, 1) if total_intentado else 0.0
        filas.append({
            "Modelo": modelo,
            "Tandas generadas": m["tandas"],
            "Ejemplos válidos": m["validos"],
            "Descartados (plantilla)": m["plantilla"],
            "Descartados (inglés)": m["ingles"],
            "Descartados (formato roto)": m["formato_roto"],
            "Tasa de éxito": tasa_exito,
        })

    filas.sort(key=lambda f: f["Tasa de éxito"], reverse=True)
    tabla = pd.DataFrame(filas)
    grafico = tabla[["Modelo", "Tasa de éxito"]].copy()

    mejor = filas[0]
    peor = filas[-1]
    resumen = f"## Resumen\n\n- **Modelos comparados**: {len(filas)}\n"
    if len(filas) > 1:
        resumen += (
            f"- 👍 **Mejor tasa de éxito**: {mejor['Modelo']} ({mejor['Tasa de éxito']}%)\n"
            f"- 👎 **Peor tasa de éxito**: {peor['Modelo']} ({peor['Tasa de éxito']}%)\n"
        )
        if peor["Tasa de éxito"] < 50:
            resumen += f"\n💡 **'{peor['Modelo']}' falla más de la mitad de las veces** -- candidato claro a descartar de la rotación."
    else:
        resumen += f"- Tasa de éxito: {mejor['Tasa de éxito']}%\n\n*Genera con más modelos distintos para poder comparar.*"

    return resumen, tabla, grafico


with gr.Blocks(title="El Cid v3 - Calidad de modelos", analytics_enabled=False) as demo:
    gr.Markdown("# 📊 Calidad de los modelos locales de Ollama")
    gr.Markdown(
        "Compara, de un vistazo, qué modelos locales dan mejores resultados generando el dataset "
        "de ajuste fino -- para saber cuáles conviene seguir usando y cuáles descartar de la "
        "rotación. Se basa en el registro automático que guarda `generar_dataset_ollama_gui.py` "
        "de cada tanda generada."
    )

    btn_analizar = gr.Button("🔍 Analizar calidad de los modelos", variant="primary")
    out_resumen = gr.Markdown()

    gr.Markdown("### Tasa de éxito por modelo")
    out_grafico = gr.BarPlot(x="Modelo", y="Tasa de éxito", title="% de ejemplos válidos sobre el total generado", height=400)
    out_tabla = gr.Dataframe(label="Detalle por modelo")

    btn_analizar.click(analizar_calidad_modelos, outputs=[out_resumen, out_tabla, out_grafico])
    demo.load(analizar_calidad_modelos, outputs=[out_resumen, out_tabla, out_grafico])

if __name__ == "__main__":
    demo.queue().launch()
