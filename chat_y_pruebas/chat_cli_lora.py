"""
chat_cli_lora.py

Igual que chat_cli.py (chat interactivo por línea de comandos), pero con
soporte para cargar un adaptador LoRA sobre el checkpoint base -- hueco real
del proyecto detectado el 17 de septiembre de 2026: chat_cli.py nunca tuvo
forma de probar un adaptador en conversación libre, solo con las preguntas
fijas de probar_adaptador_lora.py. Esta es la herramienta que faltaba para
completar la lección de esa misma sesión: "las preguntas fijas no bastan,
el chat libre es obligatorio" -- ahora también aplica a los adaptadores.

Reutiliza exactamente la misma lógica de generación que chat_cli.py (mismo
formato ChatML, mismo manejo de IM_END_ID, mismo cargar_pesos_checkpoint()),
añadiendo solo la carga condicional de LoRA con aplicar_lora() y
cargar_adaptador_lora() de lora.py -- el mismo patrón que ya usa
probar_adaptador_lora.py, aplicado aquí a una sesión interactiva en vez de
a un conjunto de preguntas fijas.

Uso:
    python3 chat_cli_lora.py --adaptador datos/adaptadores/adaptador_identidad.pth
    python3 chat_cli_lora.py --adaptador datos/adaptadores/adaptador_identidad.pth --temperatura 0.2

    # Sin --adaptador, se comporta exactamente igual que chat_cli.py
    # (checkpoint base sin ningún LoRA aplicado) -- útil para comparar
    # el mismo checkpoint con y sin adaptador en la misma sesión de terminal.
    python3 chat_cli_lora.py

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
from lora import aplicar_lora, cargar_adaptador_lora

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")

# Mismo bug conocido de MPS que afecta a chat_cli.py y a todo el proyecto --
# ver el comentario original en chat_cli.py para la investigación completa.
def _detectar_device_por_defecto():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cargar_modelo(device, ruta_adaptador=None, rango_lora=8, alpha_lora=16):
    if not os.path.exists(CHECKPOINT_PTH):
        print(f"❌ No se encontró el checkpoint en {CHECKPOINT_PTH}")
        sys.exit(1)

    model = ElCidV3(CONFIG_DEFAULT).to(device)
    try:
        # Cargar los pesos BASE primero, antes de aplicar LoRA -- igual que
        # en finetune_lora_gui.py: si LoRA se aplicara antes, los nombres de
        # las capas envueltas no coincidirían con las claves del checkpoint.
        state_dict = cargar_pesos_checkpoint(CHECKPOINT_PTH, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"❌ Error cargando el checkpoint: {e}")
        sys.exit(1)

    if ruta_adaptador:
        if not os.path.exists(ruta_adaptador):
            print(f"❌ No se encontró el adaptador en {ruta_adaptador}")
            sys.exit(1)
        print(f"🔧 Aplicando LoRA (r={rango_lora}, alpha={alpha_lora}) y cargando el adaptador: {ruta_adaptador}")
        aplicar_lora(model, r=rango_lora, alpha=alpha_lora,
                     nombres_capas=("c_attn", "c_proj", "w1", "w2", "w3"))
        model.to(device)
        cargar_adaptador_lora(model, ruta_adaptador, device=device)

    model.eval()
    return model


def generar_respuesta_streaming(model, tokenizer, historial, prompt_usuario, temperatura, top_k, max_tokens, device):
    """ Idéntico a chat_cli.py -- misma lógica de muestreo, mismo criterio de parada. """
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
    parser = argparse.ArgumentParser(description="Chat interactivo con El Cid v3, con soporte opcional de adaptador LoRA.")
    parser.add_argument("--adaptador", type=str, default=None,
                        help="Ruta al adaptador LoRA a cargar (.pth). Sin este argumento, se comporta como chat_cli.py normal (checkpoint base sin LoRA).")
    parser.add_argument("--rango-lora", type=int, default=8, help="Rango (r) usado al entrenar el adaptador (por defecto: 8, el estándar del proyecto)")
    parser.add_argument("--alpha-lora", type=int, default=16, help="Alpha usado al entrenar el adaptador (por defecto: 16, el estándar del proyecto)")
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
    model = cargar_modelo(device, ruta_adaptador=args.adaptador, rango_lora=args.rango_lora, alpha_lora=args.alpha_lora)

    if args.adaptador:
        print(f"✅ Modelo cargado CON adaptador ({os.path.basename(args.adaptador)}). (temperatura={args.temperatura}, top_k={args.top_k}, max_tokens={args.max_tokens})")
    else:
        print(f"✅ Modelo cargado SIN adaptador (checkpoint base). (temperatura={args.temperatura}, top_k={args.top_k}, max_tokens={args.max_tokens})")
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
