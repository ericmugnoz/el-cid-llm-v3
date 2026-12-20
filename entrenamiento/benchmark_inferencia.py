"""
benchmark_inferencia.py

Mide la velocidad REAL de inferencia (generación de texto) de tu modelo --
el equivalente de benchmark_entrenamiento.py pero para generación en vez de
entrenamiento. No modifica ni guarda nada, solo mide.

Mide DOS métricas distintas, porque no es lo mismo:
  - TTFT (Time To First Token): cuánto tarda en procesar el prompt inicial
    y producir el PRIMER token. Es la "latencia de arranque" que notas
    antes de que el modelo empiece a responder.
  - Tokens/seg de generación: la velocidad a la que salen los tokens
    DESPUÉS de ese primer token -- lo que notas mientras el texto va
    apareciendo en pantalla, palabra a palabra.

Se mide con un prompt CORTO y uno LARGO a propósito. El generar() actual
de modelo.py NO usa caché KV (recalcula el forward pass completo sobre
toda la secuencia en cada token nuevo, en vez de reutilizar los cálculos
de atención de los tokens ya procesados) -- así que la velocidad de
generación debería notarse más lenta cuando el contexto de partida ya es
largo. Este benchmark lo hace visible con números reales, no solo en teoría.

Si todavía no tienes un checkpoint entrenado (cerebro_el_cid_500M.pth), se
usan pesos aleatorios -- sirve igual para medir VELOCIDAD (no depende de
que el modelo genere texto con sentido, solo de cuánto tarda cada paso).

    python3 benchmark_inferencia.py
"""
import os
import sys
import time

import torch

# modelo.py está en la raíz del proyecto; este script vive en entrenamiento/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, cargar_pesos_checkpoint, IM_END_ID

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def sincronizar():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def cargar_modelo():
    model = ElCidV3(CONFIG_DEFAULT).to(device)
    if os.path.exists(CHECKPOINT_PTH):
        try:
            model.load_state_dict(cargar_pesos_checkpoint(CHECKPOINT_PTH, device))
            print(f"✅ Checkpoint real cargado desde {CHECKPOINT_PTH}")
        except Exception as e:
            print(f"⚠️ No se pudo cargar el checkpoint ({e}). Usando pesos aleatorios (válido solo para medir VELOCIDAD, no calidad).")
    else:
        print("⚠️ No hay checkpoint todavía -- usando pesos aleatorios. Sirve para medir velocidad, no calidad de las respuestas.")
    model.eval()
    return model


def _siguiente_token(logits, temperature=0.7, top_k=40):
    next_token_logits = logits[0, -1, :] / temperature
    v, _ = torch.topk(next_token_logits, top_k)
    next_token_logits[next_token_logits < v[[-1]]] = -float('Inf')
    probs = torch.softmax(next_token_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def medir_generacion(model, enc, texto_prompt, max_new_tokens, usar_cache):
    """
    Genera max_new_tokens tokens a partir de texto_prompt, cronometrando por
    separado el primer token (TTFT) del resto de la generación (tok/s en
    régimen estable). Puede medir CON o SIN caché KV (parámetro usar_cache),
    para comparar directamente ambos caminos con los mismos prompts.
    """
    block_size = CONFIG_DEFAULT['block_size']
    input_ids = torch.tensor([enc.encode(texto_prompt, allowed_special="all")], dtype=torch.long, device=device)
    # Mismo arreglo que modelo.py/chat_interface.py: reservar margen para la
    # generación, no dejar que el prompt consuma el 100% de block_size (si
    # no, con un prompt ya al límite, la comparación con caché degenera a
    # 0 tokens generados -- encontrado probando esto mismo en hardware real).
    margen_generacion = min(max_new_tokens, block_size - 1)
    max_prompt_len = max(1, block_size - margen_generacion)
    if input_ids.size(1) > max_prompt_len:
        input_ids = input_ids[:, -max_prompt_len:]
    prompt_len = input_ids.size(1)

    with torch.no_grad():
        if usar_cache:
            # --- TTFT: procesa el prompt completo UNA vez, inicializa caché ---
            sincronizar()
            t0 = time.time()
            logits, _, past_key_values = model(input_ids, use_cache=True)
            next_token = _siguiente_token(logits).unsqueeze(0)
            sincronizar()
            ttft = time.time() - t0

            # --- Resto: SOLO se reprocesa el último token en cada paso ---
            tokens_generados = 1
            sincronizar()
            t0 = time.time()
            for _ in range(max_new_tokens - 1):
                cached_len = past_key_values[0][0].size(2)
                if cached_len >= block_size or next_token.item() == IM_END_ID:
                    break
                logits, _, past_key_values = model(next_token, past_key_values=past_key_values, use_cache=True)
                next_token = _siguiente_token(logits).unsqueeze(0)
                tokens_generados += 1
            sincronizar()
            t_generacion = time.time() - t0

        else:
            # --- Camino ANTIGUO (sin caché): recalcula todo el contexto cada vez ---
            sincronizar()
            t0 = time.time()
            logits, _ = model(input_ids)
            next_token = _siguiente_token(logits)
            sincronizar()
            ttft = time.time() - t0

            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

            tokens_generados = 1
            sincronizar()
            t0 = time.time()
            for _ in range(max_new_tokens - 1):
                idx_cond = input_ids if input_ids.size(1) <= block_size else input_ids[:, -block_size:]
                logits, _ = model(idx_cond)
                next_token = _siguiente_token(logits)
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
                tokens_generados += 1
                if next_token.item() == IM_END_ID:
                    break
            sincronizar()
            t_generacion = time.time() - t0

    tok_s = (tokens_generados - 1) / t_generacion if t_generacion > 0 and tokens_generados > 1 else 0.0
    return {
        "prompt_tokens": prompt_len,
        "ttft_ms": ttft * 1000,
        "tokens_generados": tokens_generados,
        "tiempo_generacion_seg": t_generacion,
        "tokens_por_seg": tok_s,
    }


def main():
    print(f"Dispositivo: {device.upper()}")
    model = cargar_modelo()
    enc = get_tokenizer()

    prompt_corto = "<|im_start|>user\n¿Cómo estás?<|im_end|>\n<|im_start|>assistant\n"
    relleno = "Cuéntame algo interesante sobre náutica y navegación tradicional. " * 40
    prompt_largo = f"<|im_start|>user\n{relleno}<|im_end|>\n<|im_start|>assistant\n"

    resultados = {}
    for etiqueta, prompt in [("corto", prompt_corto), ("largo", prompt_largo)]:
        for usar_cache in [False, True]:
            nombre_cache = "CON caché KV" if usar_cache else "SIN caché KV (antiguo)"
            print(f"\n=== Prompt {etiqueta} -- {nombre_cache} ===")
            r = medir_generacion(model, enc, prompt, max_new_tokens=100, usar_cache=usar_cache)
            print(f"  Prompt: {r['prompt_tokens']} tokens")
            print(f"  TTFT: {r['ttft_ms']:.0f} ms")
            print(f"  Generacion: {r['tokens_por_seg']:.1f} tok/s ({r['tokens_generados']} tokens en {r['tiempo_generacion_seg']:.2f}s)")
            resultados[(etiqueta, usar_cache)] = r

    print("\n" + "=" * 70)
    print("RESUMEN: mejora real de la caché KV")
    print("=" * 70)
    for etiqueta in ["corto", "largo"]:
        sin = resultados[(etiqueta, False)]["tokens_por_seg"]
        con = resultados[(etiqueta, True)]["tokens_por_seg"]
        if sin > 0:
            mejora = (con / sin - 1) * 100
            print(f"  Prompt {etiqueta}: {sin:.1f} tok/s -> {con:.1f} tok/s  ({mejora:+.0f}%)")

    sin_largo = resultados[("largo", False)]["tokens_por_seg"]
    con_largo = resultados[("largo", True)]["tokens_por_seg"]
    if sin_largo > 0 and con_largo > 0:
        print(f"\nCon prompt largo, la caché KV es ~{con_largo/sin_largo:.1f}x más rápida.")
        print("(cuanto más larga la conversación, mayor debería ser esta diferencia)")


if __name__ == "__main__":
    main()
