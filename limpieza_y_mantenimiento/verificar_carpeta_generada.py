"""
verificar_carpeta_generada.py

Verifica TODOS los archivos .txt de una carpeta de una sola vez, y genera
automáticamente un archivo consolidado ya limpio, listo para importar --
pensado para revisar la salida de generar_dataset_ollama_gui.py (que crea
un archivo por tanda, ej. carpetas_datos/dataset_generado/) antes de
importarlos con ampliar_dataset_txt_gui.py, sin pasos manuales intermedios.

IMPORTANTE: ampliar_dataset_txt_gui.py solo deduplica -- no filtra
plantillas sin rellenar, texto en inglés, ni código roto. Por eso este
script hace ese trabajo primero y entrega un archivo ya limpio de todo,
en vez de solo informar y dejar la limpieza como un paso aparte.

Reutiliza exactamente las mismas comprobaciones que verificar_dataset_sft.py
(código roto, plantillas sin rellenar, texto en inglés, duplicados exactos
y difusos, longitud) y el mismo parser real que usa la importación
(parsear_txt de ampliar_dataset_txt_gui.py) -- así lo que aquí se valida
como "bueno" es exactamente lo que luego se importaría de verdad.

Uso:
    python3 verificar_carpeta_generada.py
    python3 verificar_carpeta_generada.py --carpeta ruta/a/otra/carpeta
    python3 verificar_carpeta_generada.py --salida mi_archivo_limpio.txt
"""
import argparse
import glob
import os
import re
import sys as _sys_bootstrap

# modelo.py está en la raíz del proyecto; ampliar_dataset_txt_gui.py y
# generar_dataset_ollama_gui.py viven en generacion_datos/.
_sys_bootstrap.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_sys_bootstrap.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generacion_datos"))

from ampliar_dataset_txt_gui import parsear_txt
from preparar_corpus_bin import DeduplicadorDifuso
from generar_dataset_ollama_gui import _parece_ingles, _parece_plantilla_sin_rellenar, _contiene_metacomentario_de_formato
from verificar_dataset_sft import _extraer_bloques_de_codigo, _parece_codigo_aplastado
from verificar_diversidad_redaccion import _shingles, agrupar_aperturas_similares
from modelo import CONFIG_DEFAULT, get_tokenizer

# NUEVO (bug real encontrado el 16 de septiembre: deepseek-r1 -- modelo de
# origen chino -- mezcló caracteres chinos en medio de frases en español,
# ej. "no puedo预知未来一个月的彩票号码", sin ningún aviso, porque
# _parece_ingles() solo comprueba palabras funcionales del inglés, nunca se
# diseñó para detectar chino). A diferencia del inglés (que hay que
# detectar por palabras, ya que comparte el alfabeto latino), el chino usa
# un rango Unicode propio y completamente distinto del español -- una
# simple comprobación de rango de caracteres es mucho más fiable aquí que
# una lista de palabras, y no puede dar falsos negativos por vocabulario
# no previsto.
_PATRON_CJK = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]')


def _contiene_caracteres_cjk(texto):
    """ Detecta caracteres chinos, japoneses o coreanos mezclados en el texto -- cualquier aparición es una señal real, no hace falta umbral de cantidad como con el inglés. """
    return bool(_PATRON_CJK.search(texto))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_POR_DEFECTO = os.path.join(BASE_DIR, "datos", "carpetas_datos", "dataset_generado")


def main():
    parser = argparse.ArgumentParser(description="Verifica una carpeta completa de archivos .txt generados, antes de importarlos.")
    parser.add_argument("--carpeta", type=str, default=CARPETA_POR_DEFECTO, help="Carpeta con los archivos .txt a verificar")
    parser.add_argument("--salida", type=str, default=None, help="Ruta del archivo consolidado limpio a generar (por defecto: dataset_carpeta_verificada_limpio.txt)")
    args = parser.parse_args()

    if not os.path.isdir(args.carpeta):
        print(f"❌ No se encontró la carpeta: {args.carpeta}")
        return

    archivos = sorted(
        f for f in glob.glob(os.path.join(args.carpeta, "*.txt"))
        if not os.path.basename(f).startswith(".")
    )

    if not archivos:
        print(f"⚠️  No hay ningún archivo .txt en {args.carpeta}")
        return

    print(f"📂 Carpeta: {args.carpeta}")
    print(f"📄 Archivos .txt encontrados: {len(archivos)}\n")

    tokenizer = get_tokenizer()
    block_size = CONFIG_DEFAULT["block_size"]

    todos_bloques = []
    for ruta in archivos:
        with open(ruta, encoding="utf-8", errors="ignore") as f:
            contenido = f.read()
        bloques = parsear_txt(contenido)
        nombre = os.path.basename(ruta)
        for p, t, r in bloques:
            todos_bloques.append((nombre, p, t, r))

    print(f"📊 Bloques P:/R: detectados en total: {len(todos_bloques)}\n")

    if not todos_bloques:
        print("⚠️  Ningún archivo contenía bloques con el formato esperado (P:/THOUGHT:/R:/---).")
        return

    # --- Deduplicación exacta + difusa, entre TODOS los archivos a la vez ---
    print("=" * 70)
    print("1. DUPLICADOS (dentro de esta carpeta, entre todos los archivos)")
    print("=" * 70)
    dedup = DeduplicadorDifuso(
        ruta_indice=os.path.join(BASE_DIR, "datos", "cache_y_datasets", "indice_verificacion_temporal.db"),
        tamano_shingle=3, umbral_jaccard=0.5,
    )
    vistos_exactos = set()
    unicos = []
    duplicados = []
    try:
        for nombre, p, t, r in todos_bloques:
            clave = (p.strip(), r.strip())
            if clave in vistos_exactos:
                duplicados.append((nombre, p, "exacto"))
                continue
            texto_comparable = f"{p.strip()}\n{r.strip()}"
            es_dup, motivo = dedup.es_duplicado(texto_comparable)
            if es_dup:
                duplicados.append((nombre, p, motivo))
                continue
            vistos_exactos.add(clave)
            dedup.registrar(texto_comparable)
            unicos.append((nombre, p, t, r))
    finally:
        dedup.conn.close()
        for suf in ("", "-wal", "-shm"):
            ruta_temp = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "indice_verificacion_temporal.db") + suf
            if os.path.exists(ruta_temp):
                os.remove(ruta_temp)

    if duplicados:
        print(f"⚠️  Duplicados encontrados: {len(duplicados)}")
        for nombre, p, motivo in duplicados[:15]:
            print(f"   [{motivo}] ({nombre}) {p[:65]}")
        if len(duplicados) > 15:
            print(f"   ... y {len(duplicados) - 15} más")
    else:
        print("✅ Sin duplicados entre los archivos de esta carpeta.")
    print()

    # --- Plantillas sin rellenar / texto en inglés / metacomentario / demasiado corto ---
    print("=" * 70)
    print("2. PLANTILLAS SIN RELLENAR, INGLÉS, METACOMENTARIO DE FORMATO, Y LONGITUD")
    print("=" * 70)
    buenos = []
    descartados = []
    for nombre, p, t, r in unicos:
        if _parece_plantilla_sin_rellenar(p) or _parece_plantilla_sin_rellenar(r):
            descartados.append((nombre, p[:60], "plantilla sin rellenar"))
            continue
        # NUEVO (bug real encontrado: un ejemplo así llegó a colarse hasta
        # el dataset ya importado): detecta cuando el modelo narra su
        # propio proceso de generación del formato P:/THOUGHT:/R: en vez
        # de responder directamente -- un patrón que ni la detección de
        # inglés ni la de plantillas cubrían, porque el texto en español
        # dominaba en volumen y el marcador no era un placeholder corto.
        if _contiene_metacomentario_de_formato(p) or _contiene_metacomentario_de_formato(r):
            descartados.append((nombre, p[:60], "metacomentario de formato"))
            continue
        # NUEVO (bug real encontrado el 16 de septiembre: varios ejemplos de RoPE
        # tenían el THOUGHT en inglés y la respuesta R: en español -- se colaban
        # porque este filtro solo comprobaba p y r, nunca t, aunque t estaba
        # disponible en el bucle desde el principio).
        if _parece_ingles(f"{p} {t} {r}"):
            descartados.append((nombre, p[:60], "parece inglés"))
            continue
        if _contiene_caracteres_cjk(f"{p} {t} {r}"):
            descartados.append((nombre, p[:60], "caracteres chinos/japoneses/coreanos mezclados"))
            continue
        if len(p.strip()) < 8 or len(r.strip()) < 15:
            descartados.append((nombre, p[:60], "demasiado corto"))
            continue
        buenos.append((nombre, p, t, r))

    if descartados:
        print(f"⚠️  Descartados por calidad: {len(descartados)}")
        for nombre, p, motivo in descartados[:15]:
            print(f"   [{motivo}] ({nombre}) {p}")
        if len(descartados) > 15:
            print(f"   ... y {len(descartados) - 15} más")
    else:
        print("✅ Ningún problema de plantilla, idioma o longitud.")
    print()

    # --- Código roto ---
    print("=" * 70)
    print("3. CÓDIGO PYTHON ROTO O TRUNCADO")
    print("=" * 70)
    validos_finales = []
    problemas_codigo = 0
    for nombre, p, t, r in buenos:
        if _parece_codigo_aplastado(r):
            print(f"❌ Código aplastado ({nombre}): {p[:60]}")
            problemas_codigo += 1
            continue
        roto = False
        for candidato in _extraer_bloques_de_codigo(r):
            try:
                compile(candidato, "<test>", "exec")
            except SyntaxError as e:
                print(f"❌ No compila / posible truncamiento ({nombre}): {p[:60]} -- {e}")
                problemas_codigo += 1
                roto = True
                break
        if not roto:
            validos_finales.append((nombre, p, t, r))

    if problemas_codigo == 0:
        print("✅ Ningún bloque de código con problemas.")
    print()

    # --- Longitud frente a la ventana de contexto ---
    print("=" * 70)
    print("4. LONGITUD FRENTE A LA VENTANA DE CONTEXTO")
    print("=" * 70)
    # CORREGIDO: antes esta comprobación solo AVISABA de las entradas
    # demasiado largas por consola, pero nunca las quitaba realmente de
    # ninguna lista -- el resumen final calculaba el total "listo para
    # importar" restando el conteo, en vez de excluir de verdad esas
    # entradas del archivo que se genera. Ahora se construye la lista
    # definitiva excluyéndolas de verdad.
    listos_para_importar = []
    demasiado_largos = 0
    for nombre, p, t, r in validos_finales:
        texto_formateado = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
        if t:
            texto_formateado += f"<thought>\n{t}\n</thought>\n\n"
        texto_formateado += f"{r}<|im_end|>\n"
        n_tokens = len(tokenizer.encode(texto_formateado, allowed_special="all"))
        if n_tokens > block_size:
            print(f"⚠️  Supera la ventana de contexto ({n_tokens} > {block_size}) en ({nombre}): {p[:55]}")
            demasiado_largos += 1
            continue
        listos_para_importar.append((nombre, p, t, r))
    if demasiado_largos == 0:
        print("✅ Todas las entradas caben dentro de la ventana de contexto.")
    print()

    # --- Generar automáticamente el archivo consolidado, ya limpio ---
    ruta_salida = args.salida or os.path.join(BASE_DIR, "dataset_carpeta_verificada_limpio.txt")
    lineas_salida = []
    for nombre, p, t, r in listos_para_importar:
        bloque = [f"P: {p}"]
        if t:
            bloque.append("THOUGHT:")
            bloque.append(t)
        bloque.append(f"R: {r}")
        bloque.append("---")
        lineas_salida.append("\n".join(bloque))
    with open(ruta_salida, "w", encoding="utf-8") as f:
        f.write("\n\n".join(lineas_salida) + ("\n" if lineas_salida else ""))

    # --- NUEVO: diversidad de redacción -- mismo criterio que
    # verificar_diversidad_redaccion.py, pero aplicado ANTES de importar, no después.
    # Compara tanto dentro de esta tanda nueva como contra el dataset principal ya
    # existente (si lo hay) -- una tanda puede parecer diversa vista sola y aun así
    # duplicar en exceso algo que el dataset principal ya tiene de sobra.
    print("=" * 70)
    print("7. DIVERSIDAD DE REDACCIÓN (nueva tanda, y contra el dataset principal)")
    print("=" * 70)
    entradas_nuevas = [(i + 1, p, " ".join(r.split()[:12])) for i, (nombre, p, t, r) in enumerate(listos_para_importar)]

    ruta_dataset_principal = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")
    entradas_previas = []
    if os.path.exists(ruta_dataset_principal):
        import json as _json
        with open(ruta_dataset_principal, encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    data = _json.loads(linea)
                    msgs = data.get("messages", [])
                    if len(msgs) >= 2:
                        r_previa = msgs[1].get("content", "").strip()
                        entradas_previas.append((0, "(dataset principal)", " ".join(r_previa.split()[:12])))
                except _json.JSONDecodeError:
                    continue

    todas_las_entradas = entradas_previas + entradas_nuevas
    grupos = agrupar_aperturas_similares(todas_las_entradas, umbral=0.2)
    grupos_con_algo_nuevo = [g for g in grupos if any(num > 0 for num, _, _ in g)]

    if not grupos_con_algo_nuevo:
        print("✅ La tanda nueva no forma grupos de redacción repetida, ni consigo misma ni con el dataset principal.")
    else:
        print(f"⚠️  {len(grupos_con_algo_nuevo)} grupo(s) donde la tanda nueva repite redacción "
              f"(consigo misma o con contenido ya existente):\n")
        for grupo in grupos_con_algo_nuevo:
            n_nuevas = sum(1 for num, _, _ in grupo if num > 0)
            n_previas = sum(1 for num, _, _ in grupo if num == 0)
            print(f"   Grupo de {len(grupo)} ({n_nuevas} en esta tanda, {n_previas} ya en el dataset principal): "
                  f"\"{grupo[0][2][:60]}...\"")
        print("\n   Considera revisar si esta tanda está aportando variedad real, o si conviene")
        print("   cambiar de tema antes de importar -- ver también generar_dataset_ollama_gui.py,")
        print("   que ahora rota de tema automáticamente al superar 3 repeticiones.")
    print()

    # --- Resumen final ---
    print("=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)
    print(f"Bloques totales detectados:        {len(todos_bloques)}")
    print(f"  - Duplicados descartados:         {len(duplicados)}")
    print(f"  - Plantilla/inglés/corto:         {len(descartados)}")
    print(f"  - Código roto/truncado:           {problemas_codigo}")
    print(f"  - Demasiado largos:               {demasiado_largos}")
    print(f"Listos para importar:              {len(listos_para_importar)}")
    print()
    if listos_para_importar:
        print(f"📝 Archivo limpio generado: {ruta_salida}")
        print(f"   Ya sin duplicados, plantillas, inglés, código roto ni entradas demasiado largas.")
        print(f"   Súbelo directamente a ampliar_dataset_txt_gui.py para importarlo.")
    else:
        print("⚠️  Ningún bloque pasó todos los filtros -- no se generó ningún archivo.")


if __name__ == "__main__":
    main()
