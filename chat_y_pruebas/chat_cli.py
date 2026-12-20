"""
chat_cli.py

Chat interactivo con El Cid v3, por línea de comandos -- para quien prefiere
terminal a interfaz gráfica. Reutiliza exactamente la misma lógica de
generación que chat_interface.py (mismo formato ChatML, mismo manejo de
IM_END_ID, mismo cargar_pesos_checkpoint() para checkpoints antiguos o
nuevos), sin ninguna dependencia de Gradio.

Uso:
    python3 chat_cli.py
    python3 chat_cli.py --temperatura 0.9 --top-k 60 --max-tokens 400

Comandos dentro del chat:
    /salir    -- termina la conversación
    /nuevo    -- reinicia la conversación (borra el historial en memoria)
    /ayuda    -- muestra estos comandos
"""
import argparse
import os
import sys

try:
    import readline  # noqa: F401 -- su sola importación activa flechas/historial en input()
except ImportError:
    pass  # no disponible en algunos sistemas (ej. Windows sin pyreadline); no es crítico

import torch

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, IM_END_ID, cargar_pesos_checkpoint, SYSTEM_PROMPT

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")

# NUEVO: permite forzar el dispositivo por línea de comandos. Necesario tras
# encontrar un bug real y sin resolver de PyTorch en el backend MPS de
# Apple Silicon (scaled_dot_product_attention con este modelo a tamaño
# completo provoca un "bus error" a nivel de sistema operativo, no
# capturable desde Python -- ver diagnostico_checkpoint.py para la
# investigación completa). Con --device cpu, todo funciona correctamente,
# solo que más despacio que con aceleración por hardware.
def _detectar_device_por_defecto():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cargar_modelo(device):
    if not os.path.exists(CHECKPOINT_PTH):
        print(f"❌ No se encontró el checkpoint en {CHECKPOINT_PTH}")
        sys.exit(1)

    model = ElCidV3(CONFIG_DEFAULT).to(device)
    try:
        # cargar_pesos_checkpoint() maneja tanto el formato antiguo (solo
        # pesos) como el nuevo (envuelto en {"model":..., "optimizer":...}
        # que guarda motor_entrenamiento.py) -- sin esto, cargar un
        # checkpoint reciente fallaría con un error de claves inesperadas.
        state_dict = cargar_pesos_checkpoint(CHECKPOINT_PTH, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"❌ Error cargando el checkpoint: {e}")
        sys.exit(1)

    model.eval()
    return model


def generar_respuesta_streaming(model, tokenizer, historial, prompt_usuario, temperatura, top_k, max_tokens, device):
    """
    Generador que va produciendo el texto de la respuesta incrementalmente
    (para poder imprimirlo token a token, como en chat_interface.py) --
    misma lógica de muestreo (top-k + temperatura), mismo criterio de
    parada (IM_END_ID), mismo recorte de contexto al block_size.
    """
    prompt_completo = ""
    for turno in historial:
        role = turno["role"]
        content = turno["content"]
        prompt_completo += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    prompt_completo += f"<|im_start|>user\n{prompt_usuario}<|im_end|>\n<|im_start|>assistant\n"

    input_ids = torch.tensor(
        [tokenizer.encode(prompt_completo, allowed_special="all")],
        dtype=torch.long,
        device=device,
    )

    block_size = CONFIG_DEFAULT["block_size"]
    tokens_generados = []

    with torch.no_grad():
        for _ in range(max_tokens):
            idx_cond = input_ids if input_ids.size(1) <= block_size else input_ids[:, -block_size:]

            logits, _ = model(idx_cond)
            logits = logits[0, -1, :]

            if temperatura <= 1e-3:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits_escalados = logits / temperatura
                if top_k > 0:
                    v, _ = torch.topk(logits_escalados, min(top_k, logits_escalados.size(-1)))
                    logits_escalados[logits_escalados < v[[-1]]] = -float("Inf")
                probs = torch.softmax(logits_escalados, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            token_id = next_token.item()
            if token_id == IM_END_ID:
                break

            tokens_generados.append(token_id)
            input_ids = torch.cat((input_ids, next_token.view(1, 1)), dim=1)

            yield tokenizer.decode(tokens_generados)


def imprimir_ayuda():
    print(
        "\nComandos disponibles:\n"
        "  /salir   -- termina la conversación\n"
        "  /nuevo   -- reinicia la conversación (borra el historial en memoria)\n"
        "  /ayuda   -- muestra este mensaje\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Chat interactivo con El Cid v3, por línea de comandos.")
    parser.add_argument("--temperatura", type=float, default=0.2, help="Temperatura de muestreo (por defecto: 0.2, recomendado para modelos pequeños)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K de muestreo (por defecto: 40)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Máximo de tokens por respuesta (por defecto: 256)")
    parser.add_argument(
        "--device", type=str, default=None, choices=["cuda", "mps", "cpu"],
        help="Fuerza un dispositivo concreto (cuda/mps/cpu). Por defecto, se detecta automáticamente. "
             "Usa --device cpu si tu Mac sufre el 'bus error' conocido de MPS con este modelo a tamaño completo."
    )
    args = parser.parse_args()

    device = args.device or _detectar_device_por_defecto()

    print(f"📡 Cargando El Cid v3 en {device.upper()}...")
    tokenizer = get_tokenizer()
    model = cargar_modelo(device)
    print(f"✅ Modelo cargado. (temperatura={args.temperatura}, top_k={args.top_k}, max_tokens={args.max_tokens})")
    imprimir_ayuda()

    historial = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            entrada = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Hasta luego.")
            break

        if not entrada:
            continue

        comando = entrada.lower()
        if comando in ("/salir", "/exit", "/quit"):
            print("👋 Hasta luego.")
            break
        if comando in ("/nuevo", "/clear", "/reset"):
            historial = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("🔄 Conversación reiniciada.\n")
            continue
        if comando == "/ayuda":
            imprimir_ayuda()
            continue

        print("El Cid: ", end="", flush=True)
        texto_previo = ""
        respuesta_final = ""
        try:
            for texto_actual in generar_respuesta_streaming(
                model, tokenizer, historial, entrada, args.temperatura, args.top_k, args.max_tokens, device
            ):
                nuevo_fragmento = texto_actual[len(texto_previo):]
                print(nuevo_fragmento, end="", flush=True)
                texto_previo = texto_actual
                respuesta_final = texto_actual
        except KeyboardInterrupt:
            print("\n⏹️  Generación interrumpida.")

        print("\n")

        if respuesta_final:
            historial.append({"role": "user", "content": entrada})
            historial.append({"role": "assistant", "content": respuesta_final})


if __name__ == "__main__":
    main()
