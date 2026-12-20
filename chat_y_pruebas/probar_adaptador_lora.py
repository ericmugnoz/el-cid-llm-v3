"""
probar_adaptador_lora.py

Equivalente a probar_checkpoint_preguntas.py, pero para un modelo base +
adaptador LoRA en vez de un checkpoint de ajuste fino completo. Usa las
mismas 8 preguntas fijas de preguntas_prueba_fijas.py, para poder comparar
los resultados de LoRA contra los de ajuste fino completo en igualdad de
condiciones.

Uso:
    python3 probar_adaptador_lora.py --adaptador adaptador_lora.pth
    python3 probar_adaptador_lora.py --adaptador adaptador_lora.pth --tambien-con-muestreo
"""
import argparse
import os

import torch

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
_sys_bootstrap.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))), "entrenamiento"))
import modelo
from modelo import ElCidV3, get_tokenizer, IM_END_ID, SYSTEM_PROMPT
from lora import aplicar_lora, cargar_adaptador_lora
from preguntas_prueba_fijas import PREGUNTAS_PRUEBA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH_DEFECTO = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


def generar(model, tokenizer, pregunta, temperature, max_tokens):
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{pregunta}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    input_ids = torch.tensor([tokenizer.encode(prompt, allowed_special="all")], dtype=torch.long).to(device)

    with torch.no_grad():
        for _ in range(max_tokens):
            idx_cond = input_ids if input_ids.size(1) <= model.config['block_size'] else input_ids[:, -model.config['block_size']:]
            logits, _ = model(idx_cond)
            logits = logits[0, -1, :]

            if temperature <= 1e-3:
                next_token = torch.argmax(logits, dim=-1, keepdim=True).unsqueeze(0)
            else:
                logits = logits / temperature
                v, _ = torch.topk(logits, min(40, logits.size(-1)))
                logits[logits < v[[-1]]] = -float('Inf')
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)

            input_ids = torch.cat((input_ids, next_token), dim=1)
            if next_token.item() == IM_END_ID:
                break

    return tokenizer.decode(input_ids[0].tolist()[len(tokenizer.encode(prompt, allowed_special='all')):])


def main():
    parser = argparse.ArgumentParser(description="Prueba un checkpoint base + adaptador LoRA con las preguntas fijas del proyecto.")
    parser.add_argument("--checkpoint-base", default=MODEL_PATH_DEFECTO, help="Ruta del checkpoint base (sin LoRA).")
    parser.add_argument("--adaptador", required=True, help="Ruta del adaptador LoRA guardado con finetune_lora_gui.py.")
    parser.add_argument("--rango", type=int, default=8, help="Rango (r) usado al entrenar el adaptador -- debe coincidir con el usado en finetune_lora_gui.py.")
    parser.add_argument("--alpha", type=int, default=16, help="Alpha usado al entrenar el adaptador -- debe coincidir con el usado en finetune_lora_gui.py.")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--tambien-con-muestreo", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint_base):
        print(f"❌ No se encontró el checkpoint base: {args.checkpoint_base}")
        return
    if not os.path.exists(args.adaptador):
        print(f"❌ No se encontró el adaptador: {args.adaptador}")
        return

    print(f"📡 Cargando checkpoint base: {args.checkpoint_base}")
    tokenizer = get_tokenizer()
    model = ElCidV3(modelo.CONFIG_DEFAULT)
    _ckpt = torch.load(args.checkpoint_base, map_location=device)
    if "model" in _ckpt:
        _ckpt = _ckpt["model"]
    model.load_state_dict(_ckpt)

    print(f"🔧 Aplicando LoRA (r={args.rango}, alpha={args.alpha}) y cargando el adaptador: {args.adaptador}")
    aplicar_lora(model, r=args.rango, alpha=args.alpha,
                 nombres_capas=("c_attn", "c_proj", "w1", "w2", "w3"))
    cargar_adaptador_lora(model, args.adaptador, device=device)

    model.to(device)
    model.eval()
    print(f"   Dispositivo: {device}\n")

    for pregunta_info in PREGUNTAS_PRUEBA:
        print(f"[{pregunta_info['id']}] {pregunta_info['pregunta']}")
        respuesta_0 = generar(model, tokenizer, pregunta_info['pregunta'], temperature=0.0, max_tokens=args.max_tokens)
        print(f"   (temp=0): {respuesta_0}")

        if args.tambien_con_muestreo:
            respuesta_07 = generar(model, tokenizer, pregunta_info['pregunta'], temperature=0.2, max_tokens=args.max_tokens)
            print(f"\n   (temp=0.2): {respuesta_07}")
        print()


if __name__ == "__main__":
    main()
