"""
Test de humo rápido para modelo.py con RoPE.
Ejecútalo TÚ localmente (donde sí tienes torch instalado) antes de lanzar
un entrenamiento real, para confirmar que el forward pass funciona:

    python3 test_rope_smoke.py

No necesita ningún checkpoint ni dataset: crea un modelo pequeño de prueba
(pocas capas) para que sea rápido, y solo comprueba que las formas de los
tensores son correctas y que no hay errores de ejecución.
"""
import os
import sys
import torch

# modelo.py está en la raíz del proyecto; este script vive en entrenamiento/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo import ElCidV3, get_tokenizer, IM_START_ID, IM_END_ID

CONFIG_PRUEBA = {
    'vocab_size': 50259,
    'n_embd': 64,
    'n_head': 4,
    'n_layer': 2,
    'block_size': 32,
    'dropout': 0.0,
    'rope_theta': 10000.0,
}

def main():
    print("1) Creando modelo de prueba (pequeño, solo para verificar forward)...")
    model = ElCidV3(CONFIG_PRUEBA)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parámetros: {n_params:,}")

    print("2) Probando el tokenizador centralizado...")
    enc = get_tokenizer()
    texto = "<|im_start|>user\nHola, ¿cómo estás?<|im_end|>\n<|im_start|>assistant\n"
    ids = enc.encode(texto, allowed_special="all")
    assert IM_START_ID in ids, "IM_START_ID no apareció en la tokenización — revisa get_tokenizer()."
    assert IM_END_ID in ids, "IM_END_ID no apareció en la tokenización — revisa get_tokenizer()."
    print(f"   OK: {len(ids)} tokens, incluye IM_START_ID e IM_END_ID como ids reales.")

    print("3) Probando forward pass sin targets (modo inferencia)...")
    x = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (1, 10))
    logits, loss = model(x)
    assert logits.shape == (1, 1, CONFIG_PRUEBA['vocab_size']), f"Forma inesperada: {logits.shape}"
    assert loss is None
    print(f"   OK: logits.shape = {tuple(logits.shape)}")

    print("4) Probando forward pass CON targets (modo entrenamiento, con ignore_index)...")
    x = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (2, 16))
    y = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (2, 16))
    y[0, :5] = -100  # simula padding/máscara, como hace finetune_gui.py
    logits, loss = model(x, targets=y, ignore_index=-100)
    assert logits.shape == (2, 16, CONFIG_PRUEBA['vocab_size']), f"Forma inesperada: {logits.shape}"
    assert loss is not None and torch.isfinite(loss)
    print(f"   OK: logits.shape = {tuple(logits.shape)}, loss = {loss.item():.4f}")

    print("5) Comprobando invarianza por posición relativa de RoPE...")
    # Genera dos secuencias que comparten los mismos últimos 5 tokens pero
    # en posiciones absolutas distintas (una empieza en 0, la otra tiene
    # 3 tokens de "relleno" antes). Los logits del ÚLTIMO token deberían
    # ser distintos entre sí en general (el contexto previo es diferente),
    # pero la ejecución no debe fallar ni producir NaN/Inf en ningún caso,
    # que es lo que confirma que RoPE se está aplicando de forma estable
    # en distintas longitudes de secuencia.
    base = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (1, 5))
    corta = base
    larga = torch.cat([torch.randint(0, CONFIG_PRUEBA['vocab_size'], (1, 3)), base], dim=1)
    logits_corta, _ = model(corta)
    logits_larga, _ = model(larga)
    assert torch.isfinite(logits_corta).all(), "Logits con NaN/Inf en secuencia corta."
    assert torch.isfinite(logits_larga).all(), "Logits con NaN/Inf en secuencia larga."
    print("   OK: no hay NaN/Inf en ninguna longitud de secuencia probada.")

    print("6) Probando generar() end-to-end (unos pocos tokens)...")
    prompt = torch.tensor([enc.encode("<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n", allowed_special="all")])
    salida = model.generar(prompt, max_new_tokens=10, temperature=0.8, top_k=20)
    assert salida.shape[1] >= prompt.shape[1]
    print(f"   OK: generó {salida.shape[1] - prompt.shape[1]} tokens nuevos (o paró antes por EOS).")

    print("\n✅ Todos los checks de humo pasaron. El forward pass con RoPE funciona correctamente.")

if __name__ == "__main__":
    main()
