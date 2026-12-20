"""
verificar_diversidad_redaccion_gui.py

Versión visual de verificar_diversidad_redaccion.py: misma lógica de
detección exacta (se reutiliza directamente, no se reimplementa), pero
en vez de un listado largo de texto, muestra:

  - Un resumen de un vistazo (cuántas entradas, cuántas en grupos, %)
  - Una gráfica de barras con los grupos más grandes (verde = sano,
    rojo = por encima del límite recomendado)
  - Una gráfica de tarta con la proporción sana vs redundante
  - Una tabla con el detalle de cada grupo, para quien quiera revisar

Uso:
    python3 verificar_diversidad_redaccion_gui.py
"""
import os

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from verificar_diversidad_redaccion import cargar_aperturas, agrupar_aperturas_similares

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH_DEFECTO = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_500M.jsonl")

LIMITE_SANO = 3  # mismo techo que usa podar_dataset_redundante.py por defecto


def _grafica_barras_grupos(grupos, limite_sano, top_n=20):
    """ Barras horizontales con los N grupos más grandes, coloreadas según si superan el límite sano. """
    grupos_ordenados = sorted(grupos, key=lambda g: -len(g))[:top_n]
    if not grupos_ordenados:
        fig, ax = plt.subplots(figsize=(9, 2))
        ax.text(0.5, 0.5, "Sin grupos de 3+ que mostrar", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig

    etiquetas = [g[0][2][:45] + "..." if len(g[0][2]) > 45 else g[0][2] for g in grupos_ordenados]
    tamanos = [len(g) for g in grupos_ordenados]
    colores = ["#dc2626" if t > limite_sano else "#16a34a" for t in tamanos]

    altura = max(3, 0.35 * len(grupos_ordenados))
    fig, ax = plt.subplots(figsize=(10, altura))
    y_pos = range(len(grupos_ordenados))
    ax.barh(y_pos, tamanos, color=colores)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(etiquetas, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(x=limite_sano, color="#6b7280", linestyle="--", linewidth=1, label=f"Límite sano ({limite_sano})")
    ax.set_xlabel("Entradas en el grupo")
    ax.set_title(f"Los {len(grupos_ordenados)} grupos más grandes de redacción parecida")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def _grafica_tarta_proporcion(total_entradas, total_en_grupos):
    sanas = total_entradas - total_en_grupos
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    valores = [sanas, total_en_grupos]
    etiquetas = [f"Sin redundancia\n({sanas})", f"En algún grupo\n({total_en_grupos})"]
    colores = ["#16a34a", "#f59e0b"]
    if total_en_grupos == 0:
        valores, etiquetas, colores = [1], ["Sin ningún grupo detectado"], ["#16a34a"]
    ax.pie(valores, labels=etiquetas, colors=colores, autopct=lambda p: f"{p:.0f}%" if p > 0 else "",
           startangle=90, textprops={"fontsize": 9})
    ax.set_title("Proporción del dataset")
    fig.tight_layout()
    return fig


def analizar(ruta_dataset, n_palabras_apertura, umbral, limite_sano):
    ruta_dataset = ruta_dataset.strip() or DATASET_PATH_DEFECTO
    limite_sano = int(limite_sano)

    if not os.path.exists(ruta_dataset):
        vacio = plt.figure(figsize=(6, 2))
        return (f"❌ No se encontró el dataset en: {ruta_dataset}", vacio, vacio,
                pd.DataFrame(columns=["Grupo", "Tamaño", "Estado", "Apertura representativa"]))

    entradas = cargar_aperturas(ruta_dataset, int(n_palabras_apertura))
    grupos = agrupar_aperturas_similares(entradas, float(umbral))

    total_entradas = len(entradas)
    total_en_grupos = sum(len(g) for g in grupos)
    grupos_por_encima = [g for g in grupos if len(g) > limite_sano]
    entradas_a_podar = sum(len(g) - limite_sano for g in grupos_por_encima)

    resumen = (
        f"## Resumen\n\n"
        f"- **Entradas analizadas**: {total_entradas:,}\n"
        f"- **Grupos de redacción parecida detectados (3+)**: {len(grupos)}\n"
        f"- **Entradas dentro de algún grupo**: {total_en_grupos:,} ({total_en_grupos/total_entradas*100:.1f}% del dataset)" if total_entradas else "0"
    )
    if grupos_por_encima:
        resumen += (
            f"\n- ⚠️ **Grupos por encima del límite sano ({limite_sano})**: {len(grupos_por_encima)}\n"
            f"- **Entradas que se podarían** con `podar_dataset_redundante.py --max-por-grupo {limite_sano}`: {entradas_a_podar}"
        )
    else:
        resumen += f"\n- ✅ **Ningún grupo supera el límite sano ({limite_sano})** -- nada que podar."

    grafica_barras = _grafica_barras_grupos(grupos, limite_sano)
    grafica_tarta = _grafica_tarta_proporcion(total_entradas, total_en_grupos)

    filas = []
    for i, g in enumerate(sorted(grupos, key=lambda g: -len(g)), start=1):
        estado = "⚠️ Por encima del límite" if len(g) > limite_sano else "✅ Sano"
        apertura = g[0][2][:70] + ("..." if len(g[0][2]) > 70 else "")
        filas.append([i, len(g), estado, apertura])
    tabla = pd.DataFrame(filas, columns=["Grupo", "Tamaño", "Estado", "Apertura representativa"])

    return resumen, grafica_barras, grafica_tarta, tabla


with gr.Blocks(title="El Cid v3 - Diversidad de Redacción", analytics_enabled=False) as demo:
    gr.Markdown("# 📊 Diversidad de Redacción del Dataset SFT")
    gr.Markdown(
        "Versión visual de `verificar_diversidad_redaccion.py` -- misma detección exacta, "
        "pero de un vistazo en vez de una lista larga de texto. Detecta grupos de respuestas "
        "con **contenido distinto pero redacción de apertura muy parecida** (la causa real del "
        "sobreajuste del 15 de septiembre de 2026, que la deduplicación normal no detectaba)."
    )

    with gr.Row():
        txt_dataset = gr.Textbox(label="Ruta al dataset (.jsonl)", value=DATASET_PATH_DEFECTO, scale=3)
        num_limite_sano = gr.Number(label="Límite sano por grupo", value=LIMITE_SANO, precision=0, scale=1)

    with gr.Accordion("Parámetros avanzados (igual que la versión de consola)", open=False):
        with gr.Row():
            num_palabras = gr.Slider(minimum=5, maximum=20, value=12, step=1, label="Palabras de apertura a comparar")
            num_umbral = gr.Slider(minimum=0.1, maximum=0.5, value=0.2, step=0.05, label="Umbral de similitud (Jaccard)")

    btn_analizar = gr.Button("🔍 Analizar dataset", variant="primary")

    md_resumen = gr.Markdown()

    with gr.Row():
        plot_barras = gr.Plot(label="Grupos más grandes")
        plot_tarta = gr.Plot(label="Proporción del dataset")

    gr.Markdown("### Detalle de todos los grupos")
    df_grupos = gr.Dataframe(headers=["Grupo", "Tamaño", "Estado", "Apertura representativa"], wrap=True)

    btn_analizar.click(
        analizar,
        inputs=[txt_dataset, num_palabras, num_umbral, num_limite_sano],
        outputs=[md_resumen, plot_barras, plot_tarta, df_grupos],
    )

    demo.load(
        analizar,
        inputs=[txt_dataset, num_palabras, num_umbral, num_limite_sano],
        outputs=[md_resumen, plot_barras, plot_tarta, df_grupos],
    )

if __name__ == "__main__":
    demo.launch()
