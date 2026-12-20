"""
probar_checkpoint_preguntas.py

Prueba un checkpoint cualquiera contra el conjunto FIJO de preguntas de
preguntas_prueba_fijas.py, con generación determinista (temperature=0) --
sin aleatoriedad, así que la MISMA pregunta sobre el MISMO checkpoint
siempre da la MISMA respuesta, lo que hace que comparar dos checkpoints
entre sí (por ejemplo, antes y después de una época de ajuste fino) sea
una comparación justa y repetible, no una muestra al azar que podría
salir distinta cada vez que se ejecuta.

Guarda los resultados a un archivo de texto con el nombre del checkpoint
y una marca de tiempo, para poder comparar el histórico más adelante sin
tener que volver a ejecutar nada.

Uso:
    python3 probar_checkpoint_preguntas.py
    python3 probar_checkpoint_preguntas.py --checkpoint cerebro_el_cid_500M_preentrenado_v1.pth
    python3 probar_checkpoint_preguntas.py --checkpoint cerebro_el_cid_500M.pth --max-tokens 100
"""
import argparse
import os
from datetime import datetime

import torch

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
_sys_bootstrap.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))), "entrenamiento"))
from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, IM_END_ID, cargar_pesos_checkpoint, formatear_chatml, SYSTEM_PROMPT
from preguntas_prueba_fijas import PREGUNTAS_PRUEBA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DEFECTO = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")


def detectar_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cargar_modelo(ruta_checkpoint, device):
    if not os.path.exists(ruta_checkpoint):
        print(f"❌ No se encontró el checkpoint en {ruta_checkpoint}")
        raise SystemExit(1)
    model = ElCidV3(CONFIG_DEFAULT).to(device)
    state_dict = cargar_pesos_checkpoint(ruta_checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def generar_respuesta(model, tokenizer, pregunta, device, max_tokens, temperature):
    mensajes = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": pregunta}]
    prompt = formatear_chatml(mensajes) + "<|im_start|>assistant\n"
    input_ids = torch.tensor([tokenizer.encode(prompt, allowed_special="all")], dtype=torch.long, device=device)
    with torch.no_grad():
        salida = model.generar(
            input_ids, max_new_tokens=max_tokens, temperature=temperature, top_k=40, eos_token_id=IM_END_ID
        )
    tokens_generados = salida[0, input_ids.size(1):].tolist()
    return tokenizer.decode(tokens_generados).strip()


def main():
    parser = argparse.ArgumentParser(description="Prueba un checkpoint contra el conjunto fijo de preguntas de evaluación.")
    parser.add_argument("--checkpoint", type=str, default=CHECKPOINT_DEFECTO, help="Ruta al checkpoint a probar (por defecto: el activo, cerebro_el_cid_500M.pth)")
    parser.add_argument("--max-tokens", type=int, default=200, help="Máximo de tokens por respuesta (por defecto: 200)")
    parser.add_argument("--device", type=str, default=None, help="Forzar cpu/mps/cuda (por defecto: detección automática)")
    parser.add_argument("--tambien-con-muestreo", action="store_true", help="Además de la respuesta determinista (temp=0), generar también una con muestreo normal (temp=0.2), para ver variabilidad real")
    args = parser.parse_args()

    device = args.device or detectar_device()
    ruta_checkpoint = os.path.abspath(args.checkpoint)

    print(f"📡 Cargando checkpoint: {ruta_checkpoint}")
    print(f"   Dispositivo: {device}\n")

    tokenizer = get_tokenizer()
    model = cargar_modelo(ruta_checkpoint, device)

    resultados = []
    for p in PREGUNTAS_PRUEBA:
        print(f"[{p['id']}] {p['pregunta']}")
        respuesta_determinista = generar_respuesta(model, tokenizer, p["pregunta"], device, args.max_tokens, temperature=0.0)
        print(f"   (temp=0): {respuesta_determinista}\n")

        entrada_resultado = {
            "id": p["id"],
            "pregunta": p["pregunta"],
            "respuesta_temp0": respuesta_determinista,
        }

        if args.tambien_con_muestreo:
            respuesta_muestreo = generar_respuesta(model, tokenizer, p["pregunta"], device, args.max_tokens, temperature=0.2)
            print(f"   (temp=0.2): {respuesta_muestreo}\n")
            entrada_resultado["respuesta_temp07"] = respuesta_muestreo

        resultados.append(entrada_resultado)

    # Aviso de diagnóstico automático: si dos respuestas de temp=0 a preguntas
    # DISTINTAS resultan casi idénticas, es la misma señal de plantilla
    # memorizada que se detectó el 15 de septiembre -- se comprueba aquí de
    # forma automática, comparando cada par de respuestas entre sí.
    print("=" * 70)
    print("REVISIÓN AUTOMÁTICA: ¿alguna respuesta se repite entre preguntas distintas?")
    print("=" * 70)
    aviso_encontrado = False
    for i in range(len(resultados)):
        for j in range(i + 1, len(resultados)):
            r_i = resultados[i]["respuesta_temp0"]
            r_j = resultados[j]["respuesta_temp0"]
            if not r_i or not r_j:
                continue
            palabras_i = set(r_i.split())
            palabras_j = set(r_j.split())
            if not palabras_i or not palabras_j:
                continue
            solapamiento = len(palabras_i & palabras_j) / min(len(palabras_i), len(palabras_j))
            if solapamiento > 0.6:
                aviso_encontrado = True
                print(f"⚠️  Respuestas muy parecidas entre '{resultados[i]['id']}' y '{resultados[j]['id']}' "
                      f"({solapamiento*100:.0f}% de palabras en común) -- posible plantilla memorizada, revisar a mano.")
    if not aviso_encontrado:
        print("✅ Ninguna pareja de respuestas se solapa de forma sospechosa.")

    # Guardar todo a archivo, con el nombre del checkpoint probado
    # NUEVO (16 de septiembre): antes se guardaba en la raíz del proyecto,
    # donde se fue acumulando uno por cada prueba a lo largo de la sesión
    # hasta ensuciar visualmente la carpeta principal. Ahora van a su propia
    # carpeta dedicada, creada automáticamente si no existe.
    CARPETA_PRUEBAS = os.path.join(BASE_DIR, "datos", "pruebas_preguntas")
    os.makedirs(CARPETA_PRUEBAS, exist_ok=True)
    nombre_checkpoint = os.path.splitext(os.path.basename(ruta_checkpoint))[0]
    ruta_salida = os.path.join(CARPETA_PRUEBAS, f"prueba_preguntas_{nombre_checkpoint}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(ruta_salida, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint probado: {ruta_checkpoint}\n")
        f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dispositivo: {device} | max_tokens: {args.max_tokens}\n\n")
        for r in resultados:
            f.write(f"[{r['id']}] {r['pregunta']}\n")
            f.write(f"  (temp=0): {r['respuesta_temp0']}\n")
            if "respuesta_temp07" in r:
                f.write(f"  (temp=0.2): {r['respuesta_temp07']}\n")
            f.write("\n")

    print(f"\n💾 Resultados guardados en: {ruta_salida}")


if __name__ == "__main__":
    main()
