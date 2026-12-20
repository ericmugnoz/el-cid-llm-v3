"""
test_terminal_vivo.py

Diagnóstico mínimo, sin Gradio, sin PyTorch, sin nada del proyecto -- solo
Python puro escribiendo a la terminal cada segundo, exactamente con el mismo
patrón (print con \\r y flush=True) que usa finetune_lora_gui.py para su
barra de progreso.

El objetivo es aislar una sola pregunta: ¿tu terminal muestra actualizaciones
en directo de un print() normal con flush=True, sí o no? Si este script
SÍ se ve moverse, el problema es específico de Gradio/finetune_lora_gui.py.
Si este script TAMPOCO se ve moverse, el problema es algo del entorno de
terminal (posiblemente cómo se está lanzando o capturando la salida), no
del proyecto en sí.

Uso:
    python3 test_terminal_vivo.py

Déjalo correr unos 15-20 segundos y mira la terminal en directo. Ctrl+C
para parar en cualquier momento -- no hace falta esperar a que termine.
"""
import time
import sys

print("Si ves este mensaje, el print normal funciona -- ahora la prueba de \\r:")
print()

for i in range(30):
    barra = "█" * (i + 1) + "░" * (29 - i)
    pct = (i + 1) / 30 * 100
    linea = f"\r[{barra}] {pct:.1f}%  (segundo {i+1}/30)"
    print(linea, end="", flush=True)
    time.sleep(1)

print("\n\n✅ Si viste la barra moverse en directo, tu terminal funciona bien con este patrón.")
print("❌ Si NUNCA viste nada moverse y esto apareció todo de golpe al final, el problema es del entorno de terminal, no de finetune_lora_gui.py.")
