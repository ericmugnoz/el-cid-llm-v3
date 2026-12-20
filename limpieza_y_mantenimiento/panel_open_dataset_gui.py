"""
panel_open_dataset_gui.py

Panel INDEPENDIENTE (no el panel de control completo del proyecto)
centrado únicamente en GENERAR y LIMPIAR ejemplos de ajuste fino (formato
P:/THOUGHT:/R:/---) con Ollama -- la puerta de entrada para que cualquiera
pueda contribuir material al "dataset abierto" de ejemplos de
entrenamiento, sin necesitar acceso al resto del proyecto ni tocar el
dataset consolidado ya en uso.

DELIBERADAMENTE NO incluye nada de importar ese material al dataset
principal (`ampliar_dataset_txt_gui.py`, `podar_dataset_redundante.py`,
etc.) -- esa decisión y ese paso quedan aparte, a cargo de quien mantiene
el proyecto. Aquí solo se genera y se limpia.

Misma arquitectura de lanzamiento que panel_control_gui.py: cada
herramienta corre en su propio proceso independiente, en un puerto fijo,
incrustado en una pestaña nueva -- ver ese archivo para el porqué del
diseño si hace falta más contexto.

Requiere: pip install gradio --break-system-packages

Uso:
    python3 panel_open_dataset_gui.py
"""
import os
import socket
import subprocess
import sys
import time

import gradio as gr

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HERRAMIENTAS = [
    {"id": "generar_dataset", "icono": "🎓", "nombre": "Generar ejemplos de ajuste fino (interfaz)",
     "descripcion": "Genera ejemplos P:/R:/--- (respuesta directa, sin razonamiento intermedio) con un perfil elegido (Programador, Científico, Escritor, Experto en LLMs, Cotidiano, Historia y Cultura, Ciencia Aplicada, Psicología y Comportamiento, Generalista/Mixto...). Los temas se pueden escribir a mano, subir como archivos .txt, o cargar desde una carpeta entera -- con rotación automática para evitar repetir demasiado un mismo tema.",
     "tipo": "gui", "script": "../generacion_datos/generar_dataset_ollama_gui.py", "puerto": 7866},
    {"id": "verificar_carpeta_generada", "icono": "🧹", "nombre": "Limpiar y verificar lo generado",
     "descripcion": "Revisa TODOS los .txt de una tanda de una vez (duplicados, plantillas sin rellenar, inglés, metacomentario de formato, código roto, diversidad de redacción) y genera `dataset_carpeta_verificada_limpio.txt` en la raíz del proyecto, ya limpio -- no importa nada, solo prepara el material.",
     "tipo": "cli", "comando": "python3 verificar_carpeta_generada.py"},
    {"id": "resumen_calidad_modelos", "icono": "📊", "nombre": "Comparar calidad entre modelos locales",
     "descripcion": "Gráfica con la tasa de éxito de cada modelo local de Ollama, para decidir de un vistazo cuáles conviene seguir usando y cuáles descartar de la rotación.",
     "tipo": "gui", "script": "../chat_y_pruebas/resumen_calidad_modelos_gui.py", "puerto": 7873},
]

_procesos = {}


def _esta_corriendo(id_herramienta):
    p = _procesos.get(id_herramienta)
    return p is not None and p.poll() is None


def _puerto_respondiendo(puerto, timeout=0.5):
    try:
        with socket.create_connection(("127.0.0.1", puerto), timeout=timeout):
            return True
    except OSError:
        return False


def _esperar_puerto_listo(puerto, timeout_maximo=45, intervalo=0.5):
    tiempo_transcurrido = 0.0
    while tiempo_transcurrido < timeout_maximo:
        try:
            with socket.create_connection(("127.0.0.1", puerto), timeout=1):
                return True
        except OSError:
            time.sleep(intervalo)
            tiempo_transcurrido += intervalo
    return False


def lanzar_herramienta(id_herramienta):
    herramienta = next((h for h in HERRAMIENTAS if h["id"] == id_herramienta), None)
    if herramienta is None or herramienta["tipo"] != "gui":
        return "❌ Herramienta no encontrada o no tiene interfaz web."

    puerto = herramienta["puerto"]

    if _esta_corriendo(id_herramienta):
        return f"ℹ️ '{herramienta['nombre']}' ya estaba abierta (puerto {puerto}) -- usa el enlace de abajo."

    if _puerto_respondiendo(puerto):
        return (
            f"⚠️ El puerto {puerto} ya tiene algo respondiendo, pero no lo lanzó esta sesión del "
            f"panel -- probablemente un proceso huérfano de una prueba anterior (o el panel de "
            f"control completo, si lo tienes abierto a la vez). En una terminal: "
            f"`lsof -ti:{puerto} | xargs kill -9`, y vuelve a pulsar 'Preparar'."
        )

    script_path = os.path.join(BASE_DIR, herramienta["script"])
    env = {**os.environ, "GRADIO_SERVER_PORT": str(puerto), "GRADIO_SERVER_NAME": "127.0.0.1"}
    proceso = subprocess.Popen(
        [sys.executable, script_path], cwd=BASE_DIR, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _procesos[id_herramienta] = proceso

    listo = _esperar_puerto_listo(puerto)
    if listo:
        return f"✅ '{herramienta['nombre']}' lista en el puerto {puerto} -- abriendo pestaña nueva..."
    return (f"⚠️ '{herramienta['nombre']}' está tardando más de lo normal en arrancar "
            f"(puerto {puerto}). Se abre igualmente la pestaña -- si sale en blanco, recárgala en unos segundos.")


def detener_herramienta(id_herramienta):
    herramienta = next((h for h in HERRAMIENTAS if h["id"] == id_herramienta), None)
    nombre = herramienta["nombre"] if herramienta else id_herramienta
    if not _esta_corriendo(id_herramienta):
        return f"ℹ️ '{nombre}' no estaba corriendo.", ""
    _procesos[id_herramienta].terminate()
    return f"⏹️ '{nombre}' detenida.", ""


def detener_todas(n_componentes_a_limpiar):
    detenidas = []
    for id_herramienta, proceso in list(_procesos.items()):
        if proceso.poll() is None:
            proceso.terminate()
            detenidas.append(id_herramienta)
    mensaje = f"⏹️ Detenidas: {', '.join(detenidas) if detenidas else '(ninguna estaba corriendo)'}"
    return (mensaje, *([""] * n_componentes_a_limpiar))


CSS_PANEL = """
.tarjeta-herramienta {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
    background: var(--background-fill-secondary);
}
.tarjeta-herramienta:hover { border-color: var(--color-accent); }
"""

with gr.Blocks(title="El Cid v3 - Open Dataset", analytics_enabled=False) as demo:
    gr.Markdown("# 🌍 Open Dataset — genera material, sin crear el JSON final")
    gr.Markdown(
        "Panel independiente para **generar y limpiar** ejemplos de ajuste fino con IA local "
        "(Ollama) -- la idea de un dataset abierto al que cualquiera puede contribuir material, "
        "sin necesitar acceso al proyecto completo ni tocar el dataset consolidado ya en uso.\n\n"
        "**Este panel deliberadamente NO crea ni toca ningún `.jsonl` final** -- solo genera y "
        "limpia. Al terminar, tendrás un archivo `.txt` ya verificado en formato "
        "`P:/R:/---` (respuesta directa, sin razonamiento intermedio), listo para compartir o "
        "para que quien mantenga el proyecto lo importe por su cuenta.\n\n"
        "🖥️ = interfaz web (se abre en pestaña nueva) · ⌨️ = solo consola (te muestra el comando exacto)."
    )

    componentes_a_limpiar = []

    def _renderizar_herramienta(h):
        icono_tipo = "🖥️" if h["tipo"] == "gui" else "⌨️"
        with gr.Group(elem_classes="tarjeta-herramienta"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.Markdown(f"### {h['icono']} {h['nombre']} <sub>{icono_tipo}</sub>")
                    gr.Markdown(h["descripcion"])
                    if h["tipo"] == "cli":
                        gr.Code(h["comando"], language="shell")
                with gr.Column(scale=2):
                    if h["tipo"] == "gui":
                        url = f"http://127.0.0.1:{h['puerto']}"
                        with gr.Row():
                            btn_preparar = gr.Button(f"▶️ Preparar (puerto {h['puerto']})")
                            btn_detener = gr.Button("⏹️ Terminar", size="sm")
                        estado = gr.Textbox(label=None, show_label=False, container=False)
                        enlace = gr.HTML(value="")
                        componentes_a_limpiar.extend([estado, enlace])

                        def _preparar_y_enlazar(id_h=h["id"], url=url, nombre=h["nombre"]):
                            mensaje = lanzar_herramienta(id_h)
                            if mensaje.startswith("⚠️"):
                                return mensaje, ""
                            html_enlace = (
                                f'<a href="{url}" target="_blank" '
                                f'style="display:inline-block; padding:8px 16px; '
                                f'background:#2563eb; color:white; border-radius:6px; '
                                f'text-decoration:none; font-weight:600;">'
                                f'🔗 Abrir {nombre} en pestaña nueva</a>'
                            )
                            return mensaje, html_enlace

                        btn_preparar.click(_preparar_y_enlazar, outputs=[estado, enlace])
                        btn_detener.click(
                            lambda id_h=h["id"]: detener_herramienta(id_h),
                            outputs=[estado, enlace],
                        )

    gr.Markdown("### El flujo: generar → limpiar → (opcional) comparar modelos")
    for h in HERRAMIENTAS:
        _renderizar_herramienta(h)

    gr.Markdown("---")
    with gr.Row():
        btn_detener_todas = gr.Button("⏹️ Detener TODAS las herramientas abiertas", variant="stop")
        out_detener_todas = gr.Textbox(label="Estado general")
    btn_detener_todas.click(
        lambda: detener_todas(len(componentes_a_limpiar)),
        outputs=[out_detener_todas, *componentes_a_limpiar],
    )

if __name__ == "__main__":
    demo.queue().launch(css=CSS_PANEL)
