"""
generar_conversaciones_largas_ollama.py

Versión de consola de generar_conversaciones_largas_ollama_gui.py -- pensada
para dejar corriendo sin supervisión durante horas (toda la noche), a
diferencia de la interfaz gráfica (tope de 100 por tanda, hay que pulsar
el botón cada vez).

Robustez pensada para un uso real de "toda la noche, sin mirar":
  - Cada conversación válida se escribe al archivo INMEDIATAMENTE, no al
    final -- si se corta a las 4 de la mañana, todo lo generado hasta ese
    momento queda guardado.
  - Un error de Ollama en una conversación concreta (timeout, modelo no
    responde) NO detiene el proceso completo -- se registra y se sigue
    con la siguiente.
  - Ctrl+C interrumpe limpiamente, mostrando el resumen de lo generado
    hasta ese momento -- no hace falta esperar a que "termine" para tener
    resultados aprovechables.
  - Un contador de fallos CONSECUTIVOS (no total) detiene el proceso si
    Ollama deja de responder del todo (por ejemplo, si se cierra la app
    de Ollama a mitad de la noche) -- para no quedarse reintentando
    indefinidamente sin avanzar y sin que nadie se entere hasta la mañana.

Uso:
    # Generar hasta alcanzar un número objetivo de conversaciones válidas
    python3 generar_conversaciones_largas_ollama.py --objetivo 500 --perfil Cotidiano

    # O generar durante un número de horas fijo, el que sea más cómodo
    python3 generar_conversaciones_largas_ollama.py --horas 8 --perfil "Generalista / Mixto"

    # Con bancos de temas concretos (por defecto, usa TODOS los bancos disponibles)
    python3 generar_conversaciones_largas_ollama.py --objetivo 500 --bancos cotidiano,historia_cultura

    # Con un modelo concreto en vez de rotar entre los de la categoría
    python3 generar_conversaciones_largas_ollama.py --objetivo 500 --modelo gemma4:12b
"""
import argparse
import json
import os
import random
import time
from datetime import datetime, timedelta

from generar_dataset_ollama_gui import PERFILES, CATEGORIAS, CARPETA_BANCOS_TEMAS, listar_bancos_de_temas
from generar_conversaciones_largas_ollama_gui import (
    construir_prompt, resolver_perfil_efectivo, parsear_conversaciones, validar_conversacion,
)
from generar_corpus_ollama import llamar_ollama_streaming

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_SALIDA = os.path.join(BASE_DIR, "datos", "carpetas_datos", "conversaciones_largas_generadas")
os.makedirs(CARPETA_SALIDA, exist_ok=True)

MAX_FALLOS_CONSECUTIVOS = 8  # si Ollama deja de responder del todo, no reintentar para siempre


def cargar_temas_de_bancos(nombres_bancos):
    """
    nombres_bancos: lista de fragmentos de nombre (ej. "cotidiano" encuentra
    "bancos_temas_cotidiano.txt") -- o None/vacío para usar TODOS los bancos
    disponibles en bancos_de_temas/, que es lo más sensato para una tanda
    larga sin supervisión (más variedad, menos riesgo de agotar un tema).
    """
    archivos_disponibles = listar_bancos_de_temas()
    if not archivos_disponibles:
        return [], []

    if nombres_bancos:
        seleccionados = []
        for fragmento in nombres_bancos:
            coincidencias = [f for f in archivos_disponibles if fragmento.lower() in f.lower()]
            seleccionados.extend(coincidencias)
        seleccionados = sorted(set(seleccionados))
    else:
        seleccionados = archivos_disponibles

    temas = []
    vistos = set()
    for nombre_archivo in seleccionados:
        ruta = os.path.join(CARPETA_BANCOS_TEMAS, nombre_archivo)
        try:
            with open(ruta, encoding="utf-8", errors="replace") as f:
                for linea in f:
                    t = linea.strip()
                    if t and not t.startswith("#") and t not in vistos:
                        temas.append(t)
                        vistos.add(t)
        except Exception:
            continue

    return temas, seleccionados


def main():
    parser = argparse.ArgumentParser(
        description="Genera conversaciones multi-turno con Ollama, sin supervisión, durante horas.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grupo_limite = parser.add_mutually_exclusive_group(required=True)
    grupo_limite.add_argument("--objetivo", type=int, help="Detener al alcanzar este número de conversaciones VÁLIDAS.")
    grupo_limite.add_argument("--horas", type=float, help="Detener tras este número de horas, sin importar cuántas se hayan generado.")

    parser.add_argument("--perfil", type=str, default="Generalista / Mixto",
                         choices=list(PERFILES.keys()) + ["Generalista / Mixto"],
                         help="Perfil a usar (por defecto: Generalista / Mixto, rota entre Programador/Escritor/Científico).")
    parser.add_argument("--bancos", type=str, default=None,
                         help="Bancos de temas a usar, separados por coma (ej. cotidiano,historia_cultura). "
                              "Por defecto, usa TODOS los bancos disponibles en bancos_de_temas/.")
    parser.add_argument("--modelo", type=str, default=None,
                         help="Modelo Ollama concreto a usar en vez de rotar entre los de la categoría del perfil.")
    parser.add_argument("--salida", type=str, default=None,
                         help="Ruta del .jsonl de salida. Por defecto, uno nuevo con marca de tiempo en carpetas_datos/conversaciones_largas_generadas/.")

    # NUEVO (18 de septiembre de 2026): tres patrones de diálogo que el
    # dataset nunca mostraba -- confirmado que doblar el volumen sin ellos
    # (236 -> 469 conversaciones) no mejoraba nada la comparación entre
    # turnos, así que hay que pedirlos explícitamente, no esperar a que
    # aparezcan solos con más cantidad de lo mismo. Configurables por si
    # conviene subir/bajar la proporción de cada uno entre tandas.
    parser.add_argument("--prob-comparacion", type=float, default=35,
                         help="Porcentaje (0-100) de conversaciones de 3+ turnos que fuerzan una comparación explícita entre dos turnos anteriores. Por defecto: 35.")
    parser.add_argument("--prob-informal", type=float, default=25,
                         help="Porcentaje (0-100) de conversaciones cuyo primer turno se escribe de forma informal (sin tildes, sin '¿'). Por defecto: 25.")
    parser.add_argument("--prob-correccion", type=float, default=20,
                         help="Porcentaje (0-100) de conversaciones de 3+ turnos donde el usuario se corrige a mitad de conversación. Por defecto: 20.")
    args = parser.parse_args()

    nombres_bancos = [b.strip() for b in args.bancos.split(",")] if args.bancos else None
    temas, bancos_usados = cargar_temas_de_bancos(nombres_bancos)
    if not temas:
        print("❌ No se encontraron temas -- revisa que bancos_de_temas/ tenga archivos .txt, o que --bancos apunte a nombres reales.")
        return

    marca_inicio = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_salida = args.salida or os.path.join(CARPETA_SALIDA, f"conversaciones_largas_nocturno_{marca_inicio}.jsonl")

    limite_horas = args.horas
    limite_objetivo = args.objetivo
    tiempo_limite = (datetime.now() + timedelta(hours=limite_horas)) if limite_horas else None

    print(f"🌙 Generación nocturna de conversaciones multi-turno")
    print(f"   Perfil: {args.perfil}")
    print(f"   Bancos de temas usados: {', '.join(bancos_usados)} ({len(temas)} temas en total)")
    print(f"   Modelo: {args.modelo or '(rotando según categoría de cada perfil)'}")
    print(f"   Patrones forzados: {args.prob_comparacion:.0f}% comparación, {args.prob_informal:.0f}% P1 informal, {args.prob_correccion:.0f}% corrección de turno")
    if limite_objetivo:
        print(f"   Objetivo: {limite_objetivo} conversaciones válidas")
    else:
        print(f"   Límite de tiempo: {limite_horas} horas (hasta las {tiempo_limite.strftime('%H:%M')})")
    print(f"   Guardando en: {ruta_salida}")
    print(f"   Ctrl+C para detener en cualquier momento -- lo generado hasta ese punto queda guardado.\n")

    n_validas = 0
    n_descartadas = 0
    n_errores = 0
    fallos_consecutivos = 0
    t_inicio = time.time()

    try:
        with open(ruta_salida, "a", encoding="utf-8") as f_out:
            while True:
                if limite_objetivo and n_validas >= limite_objetivo:
                    print(f"\n🎯 Objetivo de {limite_objetivo} conversaciones alcanzado.")
                    break
                if tiempo_limite and datetime.now() >= tiempo_limite:
                    print(f"\n⏰ Límite de {limite_horas} horas alcanzado.")
                    break
                if fallos_consecutivos >= MAX_FALLOS_CONSECUTIVOS:
                    print(f"\n❌ {MAX_FALLOS_CONSECUTIVOS} fallos consecutivos de Ollama -- deteniendo para no "
                          f"reintentar indefinidamente sin avanzar. Revisa que Ollama esté corriendo "
                          f"(ollama list) y vuelve a lanzar -- lo generado hasta ahora queda guardado.")
                    break

                tema = random.choice(temas)
                perfil_efectivo = resolver_perfil_efectivo(args.perfil)
                datos_perfil = PERFILES[perfil_efectivo]
                categoria = datos_perfil["categoria"]
                instruccion_estilo = datos_perfil["instruccion_persona"]
                modelo = args.modelo or random.choice(CATEGORIAS[categoria]["modelos"])

                n_turnos = random.choice([2, 2, 3, 3, 4])
                forzar_comparacion = n_turnos >= 3 and random.random() < (args.prob_comparacion / 100)
                primer_turno_informal = random.random() < (args.prob_informal / 100)
                forzar_correccion = n_turnos >= 3 and random.random() < (args.prob_correccion / 100)

                marcas_estado = []
                if forzar_comparacion:
                    marcas_estado.append("cmp")
                if primer_turno_informal:
                    marcas_estado.append("inf")
                if forzar_correccion:
                    marcas_estado.append("cor")
                etiqueta_marcas = f" [{'+'.join(marcas_estado)}]" if marcas_estado else ""

                # NUEVO: línea de estado que se actualiza en CADA intento, no
                # solo cada 10 conversaciones válidas -- sin esto, la primera
                # tanda (que puede tardar varios minutos generando hasta 2.000
                # tokens con Ollama en local) se ve como silencio total, sin
                # ninguna señal de que el proceso sigue vivo.
                print(f"\r🔄 [{n_validas} válidas] Generando ({n_turnos} turnos{etiqueta_marcas}) con {modelo} -- tema: {tema[:40]}...", end="", flush=True)

                prompt = construir_prompt(perfil_efectivo, instruccion_estilo, tema, n_turnos, forzar_comparacion, primer_turno_informal, forzar_correccion)
                # Margen más generoso que la GUI (500 en vez de 400 por turno) --
                # encontramos hoy varias conversaciones cortadas a media frase
                # por quedarse justas de tokens.
                num_tokens = max(1100, n_turnos * 500)

                texto_generado = None
                try:
                    for evento in llamar_ollama_streaming(modelo, prompt, num_tokens=num_tokens, temperatura=0.85, timeout_segundos=180):
                        if evento["tipo"] == "completo":
                            texto_generado = evento["texto"]
                    fallos_consecutivos = 0  # una llamada que responde (aunque el contenido no valide) cuenta como éxito de conexión
                except Exception as e:
                    n_errores += 1
                    fallos_consecutivos += 1
                    print(f"\n❌ Error de Ollama con '{modelo}' (tema: {tema[:50]}): {e}")
                    continue

                if texto_generado is None:
                    n_errores += 1
                    continue

                conversaciones = parsear_conversaciones(texto_generado)
                if not conversaciones:
                    n_descartadas += 1
                    continue

                for turnos in conversaciones:
                    es_valida, motivo = validar_conversacion(turnos)
                    if not es_valida:
                        n_descartadas += 1
                        continue

                    entrada = {
                        "messages": [
                            msg
                            for p, r in turnos
                            for msg in ({"role": "user", "content": p}, {"role": "assistant", "content": r})
                        ]
                    }
                    f_out.write(json.dumps(entrada, ensure_ascii=False) + "\n")
                    f_out.flush()  # escribir a disco de inmediato, no solo al buffer -- crítico para no perder nada si se corta a medianoche
                    n_validas += 1

                if n_validas % 5 == 0 and n_validas > 0:
                    transcurrido = time.time() - t_inicio
                    print(f"\n   📊 {n_validas} válidas | {n_descartadas} descartadas | {n_errores} errores | "
                          f"{transcurrido/60:.0f} min transcurridos | ritmo: {n_validas/(transcurrido/3600):.1f}/hora")

    except KeyboardInterrupt:
        print(f"\n⏹️  Interrumpido por el usuario.")

    transcurrido = time.time() - t_inicio
    print(f"\n✅ Terminado.")
    print(f"   Conversaciones válidas guardadas: {n_validas}")
    print(f"   Descartadas por validación: {n_descartadas}")
    print(f"   Errores de Ollama: {n_errores}")
    print(f"   Tiempo total: {transcurrido/60:.1f} minutos ({transcurrido/3600:.1f} horas)")
    print(f"   Archivo: {ruta_salida}")
    print(f"\nPara revisar e incorporar por la mañana:")
    print(f"   python3 incorporar_conversaciones_largas_gui.py")


if __name__ == "__main__":
    main()
