"""
probar_chat_directo.py

Versión de diagnóstico con cinco preguntas fijas (identidad, capital de Francia,
fotosíntesis, aritmética símbolo, aritmética palabras) para comparar el
comportamiento del preentrenado frente al ajustado.

Uso:
    python3 probar_chat_directo.py
    python3 probar_chat_directo.py --checkpoint cerebro_el_cid_500M_preentrenado_v1.pth
"""
import argparse
import os
import sys
import torch
import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import modelo
from modelo import get_tokenizer, IM_END_ID, SYSTEM_PROMPT

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="cerebro_el_cid_500M.pth",
                    help="Nombre del checkpoint a cargar (en la misma carpeta que este script)")
parser.add_argument("--temperatura", type=float, default=0.2,
                    help="Temperatura de generación (0.1-0.3 recomendado para modelos pequeños)")
parser.add_argument("--top_k", type=int, default=40)
parser.add_argument("--max_tokens", type=int, default=200)
args = parser.parse_args()

MODEL_PATH = os.path.join(BASE_DIR, args.checkpoint)

if not os.path.exists(MODEL_PATH):
    print(f"❌ No se encontró el checkpoint: {MODEL_PATH}")
    sys.exit(1)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"📡 Cargando '{args.checkpoint}' en {DEVICE}...\n")

tokenizer = get_tokenizer()

if hasattr(modelo, "ElCidV3"):
    model = modelo.ElCidV3()
elif hasattr(modelo, "ElCidLM"):
    model = modelo.ElCidLM()
else:
    raise AttributeError("No se encontró la arquitectura en modelo.py")

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

# El checkpoint preentrenado está guardado en formato completo de entrenamiento
# (claves: "model", "optimizer", "step", etc.) mientras que los checkpoints de
# ajuste fino están guardados como state_dict plano. Detectamos el formato y
# extraemos solo los pesos del modelo en ambos casos.
if "model" in state_dict:
    print("   (Formato: checkpoint completo de entrenamiento — extrayendo pesos del modelo)")
    state_dict = state_dict["model"]

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()


def generar(pregunta):
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{pregunta}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    input_ids = torch.tensor(
        [tokenizer.encode(prompt, allowed_special="all")],
        dtype=torch.long
    ).to(DEVICE)

    tokens_generados = []
    with torch.no_grad():
        for _ in range(args.max_tokens):
            outputs = model(input_ids)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            next_token_logits = logits[:, -1, :] / args.temperatura
            v, _ = torch.topk(next_token_logits, args.top_k)
            next_token_logits[next_token_logits < v[:, [-1]]] = -float('Inf')
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_id = next_token.item()
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if token_id == IM_END_ID:
                break
            tokens_generados.append(token_id)

    return tokenizer.decode(tokens_generados)


PREGUNTAS = [
    ("identidad",           "¿Cómo te llamas y qué puedes hacer?"),
    ("capital_francia",     "¿Cuál es la capital de Francia?"),
    ("fotosíntesis",        "Explícame brevemente qué es la fotosíntesis."),
    ("aritmética_símbolo",  "¿Cuánto es 15+27?"),
    ("aritmética_palabras", "¿Cuánto es 15 más 27?"),
]

print(f"Checkpoint: {args.checkpoint}")
print(f"Temperatura: {args.temperatura}  Top-K: {args.top_k}  Max tokens: {args.max_tokens}")
print("=" * 65)

for etiqueta, pregunta in PREGUNTAS:
    print(f"\n[{etiqueta}] {pregunta}")
    print("-" * 40)
    respuesta = generar(pregunta)
    print(respuesta.strip())
    print()
