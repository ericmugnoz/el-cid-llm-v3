import os
import torch
import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import modelo
from modelo import get_tokenizer, IM_END_ID, cargar_pesos_checkpoint

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")

# CORREGIDO: antes el orden era MPS > CUDA > CPU. Si la máquina tiene GPU
# NVIDIA, CUDA debería preferirse sobre MPS (que es específico de Apple
# Silicon); se deja el mismo orden de preferencia que en el resto del
# proyecto: CUDA > MPS > CPU.
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# CORREGIDO: antes -> tiktoken.get_encoding("gpt2") directo, sin los tokens
# especiales "<|im_start|>"/"<|im_end|>" registrados.
tokenizer = get_tokenizer()

# Cargar arquitectura y pesos SFT
model = modelo.ElCidV3()

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ No se encuentra el archivo de pesos en {MODEL_PATH}")

model.load_state_dict(cargar_pesos_checkpoint(MODEL_PATH, DEVICE))
model.to(DEVICE)
model.eval()

# Prompt en formato ChatML
prompt = "<|im_start|>user\n¿Cómo te llamas y qué puedes hacer?\n<|im_end|>\n<|im_start|>assistant\n"
input_ids = torch.tensor([tokenizer.encode(prompt, allowed_special="all")], dtype=torch.long, device=DEVICE)

# CORREGIDO: antes este script reimplementaba su propio bucle de muestreo,
# y encima con un bug real (comparaba contra 50256, el id de <|endoftext|>,
# en vez de IM_END_ID/50258 -- nunca paraba en el cierre real del turno).
# Ahora llama directamente a model.generar(), que ya tiene el EOS correcto,
# caché KV, y el margen reservado para la respuesta -- una sola
# implementación de generación en todo el proyecto, no una copia más.
salida = model.generar(input_ids, max_new_tokens=100, temperature=0.7, top_k=40, eos_token_id=IM_END_ID)

print(tokenizer.decode(salida[0].tolist()))
