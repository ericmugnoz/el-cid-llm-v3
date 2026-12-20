"""
test_lora_smoke.py

Test de humo para lora.py -- ejecútalo TÚ localmente (donde tienes torch)
antes de lanzar un ajuste fino LoRA real, igual que ya haces con
test_rope_smoke.py para la arquitectura base.

Comprueba, con un modelo pequeño de prueba:
  1. Que aplicar_lora() con la inicialización estándar (B a cero) NO cambia
     la salida del modelo ni un solo número -- si esto fallara, algo estaría
     mal inicializado y el ajuste fino LoRA no partiría del mismo punto que
     el checkpoint preentrenado, rompiendo la comparabilidad con los
     intentos de ajuste fino completo ya hechos.
  2. Que congelar_todo_menos_lora() de verdad reduce los parámetros
     entrenables a una fracción pequeña del total.
  3. Que guardar y cargar el adaptador (sin el modelo completo) reproduce
     exactamente los mismos pesos LoRA.

    python3 test_lora_smoke.py
"""
import os
import sys
import torch

# modelo.py y lora.py están en la raíz del proyecto; este script vive en entrenamiento/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo import ElCidV3
from lora import aplicar_lora, congelar_todo_menos_lora, contar_parametros_entrenables, guardar_adaptador_lora, cargar_adaptador_lora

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
    torch.manual_seed(42)

    print("1) Creando modelo de prueba y capturando su salida ANTES de aplicar LoRA...")
    modelo = ElCidV3(CONFIG_PRUEBA)
    modelo.eval()
    x = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (2, 16))
    with torch.no_grad():
        logits_antes, _ = modelo(x)
    print(f"   OK: logits.shape = {tuple(logits_antes.shape)}")

    print("\n2) Aplicando LoRA (r=4, alpha=8) sobre todas las capas lineales (atención + MLP)...")
    n_envueltas = aplicar_lora(modelo, r=4, alpha=8, nombres_capas=("c_attn", "c_proj", "w1", "w2", "w3"))
    n_capas_esperadas = CONFIG_PRUEBA['n_layer'] * 5  # c_attn + c_proj + w1 + w2 + w3 por cada bloque
    assert n_envueltas == n_capas_esperadas, f"Se esperaban {n_capas_esperadas} capas envueltas, se envolvieron {n_envueltas}"
    print(f"   OK: {n_envueltas} capas envueltas con LoRA (esperado: {n_capas_esperadas})")

    print("\n3) Comprobando que la salida NO cambió tras aplicar LoRA (B inicializado a cero)...")
    modelo.eval()
    with torch.no_grad():
        logits_despues, _ = modelo(x)
    diferencia_maxima = (logits_antes - logits_despues).abs().max().item()
    assert diferencia_maxima == 0.0, f"La salida cambió tras aplicar LoRA -- diferencia máxima: {diferencia_maxima} (debería ser exactamente 0)"
    print(f"   OK: diferencia máxima = {diferencia_maxima} -- la salida es IDÉNTICA, como se esperaba")

    print("\n4) Congelando todo menos los adaptadores LoRA...")
    n_entrenables_params, n_congelados_params = congelar_todo_menos_lora(modelo)
    entrenables, total = contar_parametros_entrenables(modelo)
    porcentaje = entrenables / total * 100
    print(f"   Parámetros (grupos) entrenables: {n_entrenables_params} | congelados: {n_congelados_params}")
    print(f"   Parámetros entrenables: {entrenables:,} de {total:,} totales ({porcentaje:.3f}%)")
    assert porcentaje < 5.0, f"El porcentaje entrenable ({porcentaje:.1f}%) es sospechosamente alto para LoRA -- revisar aplicar_lora()"
    print(f"   OK: por debajo del 5%, como se espera de LoRA")

    print("\n5) Simulando un paso de entrenamiento para que lora_A y lora_B dejen de ser triviales...")
    y = torch.randint(0, CONFIG_PRUEBA['vocab_size'], (2, 16))
    modelo.train()
    optimizer = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=1e-3)
    _, loss = modelo(x, targets=y)
    loss.backward()
    optimizer.step()
    print(f"   OK: un paso de entrenamiento completado, loss = {loss.item():.4f}")

    print("\n6) Guardando el adaptador y comprobando su tamaño...")
    ruta_prueba = "/tmp/adaptador_lora_prueba.pth"
    n_tensores_guardados = guardar_adaptador_lora(modelo, ruta_prueba)
    peso_kb = os.path.getsize(ruta_prueba) / 1024
    print(f"   OK: {n_tensores_guardados} tensores guardados, archivo de {peso_kb:.1f} KB")

    print("\n7) Cargando el adaptador en un modelo NUEVO (con LoRA aplicado pero recién inicializado) y comparando pesos...")
    modelo_nuevo = ElCidV3(CONFIG_PRUEBA)
    aplicar_lora(modelo_nuevo, r=4, alpha=8, nombres_capas=("c_attn", "c_proj", "w1", "w2", "w3"))
    cargar_adaptador_lora(modelo_nuevo, ruta_prueba)

    coincide = True
    for (nombre1, p1), (nombre2, p2) in zip(modelo.named_parameters(), modelo_nuevo.named_parameters()):
        if "lora_A" in nombre1 or "lora_B" in nombre1:
            if not torch.equal(p1, p2):
                coincide = False
                print(f"   ❌ Los pesos de '{nombre1}' NO coinciden tras cargar")
    assert coincide, "Al menos un peso LoRA no coincidió tras guardar/cargar"
    print("   OK: todos los pesos LoRA coinciden exactamente tras guardar y cargar")

    os.remove(ruta_prueba)
    print("\n✅ Todos los checks de humo de LoRA pasaron correctamente.")


if __name__ == "__main__":
    main()
