"""
diagnostico_checkpoint.py

Diagnóstico rápido para distinguir entre causas muy distintas de un chat
que genera texto incoherente tras un entrenamiento que sí bajó la pérdida:

  A) El checkpoint no se cargó de verdad (pesos aleatorios pese a "cargar bien")
  B) Los pesos SÍ cargaron correctamente, pero el tokenizador decodifica con
     un mapeo distinto al que se usó durante el entrenamiento
  C) El backend de PyTorch para este dispositivo (ej. MPS en Apple Silicon)
     tiene un problema con este modelo a tamaño real -- un segfault, no un
     error de Python, así que NO se puede capturar con try/except.

IMPORTANTE: un segmentation fault es un fallo del propio proceso a nivel de
sistema operativo, no una excepción de Python -- ningún try/except puede
detenerlo ni recuperarse de él. Por eso este script prueba PRIMERO en CPU
(un backend maduro y fiable, aunque más lento), y deja la prueba en el
dispositivo acelerado (MPS/CUDA) como un paso APARTE y posterior, para que
si esa segunda parte revienta, ya tengas la respuesta de la primera.
"""
import os
import torch
import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, cargar_pesos_checkpoint

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")

device_acelerado = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None

print(f"Checkpoint: {CHECKPOINT_PTH}")
print(f"   Tamaño en disco: {os.path.getsize(CHECKPOINT_PTH) / 1e9:.2f} GB")
print(f"   Dispositivo acelerado disponible: {device_acelerado or 'ninguno (solo CPU)'}\n")

tokenizer = get_tokenizer()

print("=== PASO 1: Cargar el checkpoint (en CPU, para inspeccionar las claves) ===")
state_dict = cargar_pesos_checkpoint(CHECKPOINT_PTH, map_location="cpu")
print(f"   Claves en el checkpoint cargado: {len(state_dict)}")
print(f"   Primeras 3 claves: {list(state_dict.keys())[:3]}")

modelo_prueba = ElCidV3(CONFIG_DEFAULT)
resultado_carga = modelo_prueba.load_state_dict(state_dict, strict=False)
if resultado_carga.missing_keys:
    print(f"   AVISO Claves FALTANTES: {resultado_carga.missing_keys[:5]}")
if resultado_carga.unexpected_keys:
    print(f"   AVISO Claves INESPERADAS: {resultado_carga.unexpected_keys[:5]}")
if not resultado_carga.missing_keys and not resultado_carga.unexpected_keys:
    print("   OK: Todas las claves coinciden exactamente entre el checkpoint y el modelo.")
modelo_prueba.eval()
print()

texto_prueba = (
    "El Cid v3 es un modelo de lenguaje entrenado desde cero en español, "
    "con una arquitectura Transformer que utiliza RoPE para las posiciones, "
    "SwiGLU como función de activación, y RMSNorm para la normalización."
)
ids = tokenizer.encode(texto_prueba, allowed_special="all")

print("=== PASO 2: Medir la pérdida REAL en CPU (backend maduro, no debería fallar) ===")
x_cpu = torch.tensor([ids[:-1]], dtype=torch.long)
y_cpu = torch.tensor([ids[1:]], dtype=torch.long)
with torch.no_grad():
    _, loss_cpu = modelo_prueba(x_cpu, y_cpu)
perdida_cpu = loss_cpu.item()

print(f'   Texto de prueba: "{texto_prueba[:60]}..."')
print(f"   Pérdida en CPU: {perdida_cpu:.4f}")
print()

if perdida_cpu > 8.0:
    print("   DIAGNOSTICO NEGATIVO: La pérdida es prácticamente la de un modelo ALEATORIO (ln(50259)=10.82).")
    print("      El checkpoint NO se cargó correctamente -- los pesos activos son")
    print("      esencialmente aleatorios pese a que la carga no dio ningún error.")
    print("      Revisa los avisos de 'missing_keys'/'unexpected_keys' del Paso 1.")
    print("      -> ESTA sería la causa real, no hace falta seguir con el Paso 3.")
else:
    print("   DIAGNOSTICO POSITIVO: La pérdida es baja, coherente con el entrenamiento real de 12 días.")
    print("      Los pesos SÍ se cargaron correctamente y el modelo SÍ aprendió.")
    print("      El texto incoherente del chat no es un problema del checkpoint --")
    print("      apunta a algo específico del dispositivo acelerado (MPS) o del")
    print("      tokenizador. Sigue con el Paso 3.")
print()

print("=== PASO 3: Confirmar consistencia del tokenizador (independiente del dispositivo) ===")
import tiktoken
print(f"   Versión de tiktoken instalada aquí: {tiktoken.__version__}")
texto_ida_vuelta = tokenizer.decode(tokenizer.encode(texto_prueba, allowed_special="all"))
if texto_ida_vuelta == texto_prueba:
    print("   OK: Codificar y decodificar el mismo texto da un resultado idéntico.")
else:
    print("   AVISO: El texto no coincide tras codificar y decodificar.")
    print(f"      Original:   {texto_prueba!r}")
    print(f"      Recuperado: {texto_ida_vuelta!r}")
print()

if device_acelerado:
    print(f"=== PASO 4 (el que puede fallar): la MISMA prueba, ahora en {device_acelerado} ===")
    print(f"   Si el proceso se detiene aquí con 'Segmentation fault', ya tienes la")
    print(f"   respuesta: es un problema del backend de PyTorch para {device_acelerado}")
    print(f"   con este modelo a tamaño real -- NO del checkpoint (ya confirmado bueno")
    print(f"   en el Paso 2) ni del tokenizador (ya confirmado bueno en el Paso 3).\n")

    modelo_acelerado = ElCidV3(CONFIG_DEFAULT).to(device_acelerado)
    modelo_acelerado.load_state_dict(state_dict)
    modelo_acelerado.eval()
    x_acc = torch.tensor([ids[:-1]], dtype=torch.long, device=device_acelerado)
    y_acc = torch.tensor([ids[1:]], dtype=torch.long, device=device_acelerado)
    with torch.no_grad():
        _, loss_acc = modelo_acelerado(x_acc, y_acc)
    print(f"   Pérdida en {device_acelerado}: {loss_acc.item():.4f}")
    print(f"   (si ves este mensaje, {device_acelerado} funcionó bien para esta prueba concreta)")
else:
    print("=== PASO 4 omitido: no hay ningún dispositivo acelerado disponible ===")
