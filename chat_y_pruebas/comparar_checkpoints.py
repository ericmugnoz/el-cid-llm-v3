"""
comparar_checkpoints.py

Compara los PESOS REALES de dos checkpoints, tensor a tensor, para
confirmar sin ambigüedad si son distintos -- en vez de inferirlo
indirectamente a partir de un único valor de pérdida, que en teoría
podría coincidir por casualidad incluso si los pesos cambiaron un poco.

Uso:
    python3 comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
"""
import sys
import torch
import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import ElCidV3, CONFIG_DEFAULT, cargar_pesos_checkpoint

if len(sys.argv) != 3:
    print("Uso: python3 comparar_checkpoints.py <checkpoint_A.pth> <checkpoint_B.pth>")
    sys.exit(1)

ruta_a, ruta_b = sys.argv[1], sys.argv[2]

print(f"Checkpoint A: {ruta_a}")
print(f"Checkpoint B: {ruta_b}\n")

print("Cargando ambos en CPU...")
state_a = cargar_pesos_checkpoint(ruta_a, map_location="cpu")
state_b = cargar_pesos_checkpoint(ruta_b, map_location="cpu")

claves_a = set(state_a.keys())
claves_b = set(state_b.keys())
if claves_a != claves_b:
    print(f"⚠️  Las claves NO coinciden entre ambos checkpoints.")
    print(f"   Solo en A: {claves_a - claves_b}")
    print(f"   Solo en B: {claves_b - claves_a}")
    sys.exit(1)

print(f"✅ Mismas {len(claves_a)} claves en ambos.\n")

print("Comparando tensor a tensor...")
tensores_identicos = 0
tensores_distintos = 0
diferencia_maxima_global = 0.0
primer_tensor_distinto = None

for clave in state_a:
    t_a = state_a[clave]
    t_b = state_b[clave]
    if torch.equal(t_a, t_b):
        tensores_identicos += 1
    else:
        tensores_distintos += 1
        diferencia = (t_a.float() - t_b.float()).abs().max().item()
        diferencia_maxima_global = max(diferencia_maxima_global, diferencia)
        if primer_tensor_distinto is None:
            primer_tensor_distinto = (clave, diferencia)

print(f"\n=== RESULTADO ===")
print(f"Tensores IDÉNTICOS (bit a bit): {tensores_identicos} de {len(claves_a)}")
print(f"Tensores DISTINTOS: {tensores_distintos} de {len(claves_a)}")

if tensores_distintos == 0:
    print("\n❌ CONCLUSIÓN: los dos checkpoints tienen pesos EXACTAMENTE IDÉNTICOS.")
    print("   El segundo archivo no refleja ningún cambio real respecto al primero --")
    print("   algo impidió que el ajuste fino se guardara de verdad en este archivo,")
    print("   pese al mensaje de 'completado exitosamente'.")
else:
    print(f"\n✅ CONCLUSIÓN: los pesos SÍ cambiaron entre ambos checkpoints.")
    print(f"   Diferencia máxima absoluta encontrada: {diferencia_maxima_global:.6f}")
    print(f"   Primer tensor distinto: {primer_tensor_distinto[0]} (diferencia: {primer_tensor_distinto[1]:.6f})")
    print(f"   El ajuste fino sí modificó los pesos -- el checkpoint es genuinamente distinto.")
