"""
verificar_dataset_sft.py

Verifica la salud completa de profesor_dataset_500M.jsonl (el dataset de
ajuste fino compartido, alimentado por crear_dataset_grande.py,
ampliar_dataset_txt_gui.py y generar_dataset_ollama_gui.py).

Comprueba:
  1. Validez JSON de cada línea
  2. Estructura correcta (messages con user + assistant)
  3. Contenido vacío o sospechosamente corto
  4. Código Python roto (el mismo tipo de fallo que encontramos antes:
     indentación destruida, statements aplastados en una sola línea)
  5. Duplicados, exactos y difusos (reutilizando el mismo índice
     compartido que ya usan las herramientas de importación)
  6. Longitud de cada conversación frente a la ventana de contexto real
     del modelo (block_size)
  7. Balance de las etiquetas <thought>/</thought>

No modifica el dataset -- solo diagnostica. Para reparar duplicados hay
que volver a pasar por las herramientas de importación; para código roto,
hay que corregir el .txt de origen y reimportarlo.

Uso:
    python3 verificar_dataset_sft.py
"""
import json
import os
import re
import sys

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import get_tokenizer, CONFIG_DEFAULT
from preparar_corpus_bin import DeduplicadorDifuso

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "datos", "datasets", "sft", "profesor_dataset_sft_generalista.jsonl")
RUTA_INDICE_DEDUP_SFT = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "indice_dedup_sft.db")

LONGITUD_MINIMA_RESPUESTA = 15  # caracteres; menos que esto es sospechoso


def cargar_lineas_crudas():
    if not os.path.exists(DATASET_PATH):
        print(f"❌ No se encontró {DATASET_PATH}. Genera o importa algo primero.")
        sys.exit(1)
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return f.readlines()


def validar_json_y_estructura(lineas):
    """
    Devuelve (entradas_validas, problemas) -- entradas_validas es una lista
    de (numero_linea, pregunta, respuesta); problemas es una lista de
    strings describiendo cada línea que falló, con su número.
    """
    entradas_validas = []
    problemas = []

    for num, linea in enumerate(lineas, start=1):
        linea = linea.strip()
        if not linea:
            continue

        try:
            data = json.loads(linea)
        except json.JSONDecodeError as e:
            problemas.append(f"Línea {num}: JSON inválido ({e})")
            continue

        msgs = data.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            problemas.append(f"Línea {num}: no tiene 'messages' con al menos 2 elementos")
            continue

        rol_0 = msgs[0].get("role")
        rol_1 = msgs[1].get("role")
        if rol_0 != "user" or rol_1 != "assistant":
            problemas.append(f"Línea {num}: roles inesperados ({rol_0!r}, {rol_1!r}) -- se esperaba (user, assistant)")
            continue

        pregunta = msgs[0].get("content", "").strip()
        respuesta = msgs[1].get("content", "").strip()

        if not pregunta or not respuesta:
            problemas.append(f"Línea {num}: pregunta o respuesta vacía")
            continue

        if len(respuesta) < LONGITUD_MINIMA_RESPUESTA:
            problemas.append(f"Línea {num}: respuesta sospechosamente corta ({len(respuesta)} caracteres): {respuesta!r}")

        entradas_validas.append((num, pregunta, respuesta))

    return entradas_validas, problemas


def _extraer_bloques_de_codigo(texto):
    """
    Localiza posibles bloques de código Python dentro de una respuesta más
    larga que puede mezclar prosa y código.

    CORREGIDO (falso positivo real encontrado al verificar el dataset de
    verdad): la primera versión partía el texto por cada línea en blanco
    (párrafos), lo que ROMPÍA un único bloque de código con líneas en
    blanco entre métodos (estilo Python normal, ej. entre __init__ y el
    siguiente método de una clase) en varios trozos independientes. Un
    trozo que empezaba a mitad de la clase, como "    def push(self):",
    fallaba al compilar con "unexpected indent" -- no porque el código
    estuviera mal, sino porque se le había arrancado de su "class Pila:"
    de origen antes de intentar compilarlo.

    Ahora se recorre línea a línea: al encontrar una línea SIN indentar
    que empieza por 'def '/'class '/'@', se seguyen incluyendo todas las
    líneas siguientes mientras sean blancas, estén indentadas, o sean
    ellas mismas otra línea de nivel superior 'def '/'class '/'@' --
    deteniéndose solo al volver a texto en prosa sin indentar. Así todo
    un bloque de clase con varios métodos se captura y compila como una
    sola unidad, igual que ocurriría de verdad al entrenar con él.
    """
    candidatos = []

    # Bloques delimitados con ``` (con o sin especificar el lenguaje)
    for bloque in re.findall(r"```(?:python)?\n(.*?)```", texto, re.DOTALL):
        candidatos.append(bloque)

    lineas = texto.splitlines()
    i = 0
    while i < len(lineas):
        linea = lineas[i]
        if linea.startswith("def ") or linea.startswith("class ") or linea.startswith("@"):
            bloque_lineas = [linea]
            j = i + 1
            while j < len(lineas):
                siguiente = lineas[j]
                es_continuacion = (
                    siguiente.strip() == "" or
                    siguiente.startswith((" ", "\t")) or
                    siguiente.startswith(("def ", "class ", "@"))
                )
                if not es_continuacion:
                    break
                bloque_lineas.append(siguiente)
                j += 1
            candidatos.append("\n".join(bloque_lineas))
            i = j
        else:
            i += 1

    return candidatos


def _parece_codigo_aplastado(texto):
    """
    Señal de alarma barata (sin necesidad de compilar): un texto que
    contiene DOS O MÁS apariciones de 'def ' en una misma línea física es
    casi con toda seguridad código que debería estar en líneas separadas y
    quedó pegado -- el mismo síntoma exacto del bug que encontramos.
    """
    for linea in texto.splitlines():
        if linea.count("def ") >= 2 or linea.count("class ") >= 2:
            return True
    return False


def verificar_codigo(entradas_validas):
    """
    Devuelve una lista de (numero_linea, motivo) para respuestas que
    contienen código Python que no compila, o que muestra el patrón
    característico de haber sido aplastado a una sola línea.
    """
    problemas_codigo = []

    for num, pregunta, respuesta in entradas_validas:
        if _parece_codigo_aplastado(respuesta):
            problemas_codigo.append((num, "código con varias sentencias 'def'/'class' en la misma línea -- probablemente aplastado"))
            continue

        for candidato in _extraer_bloques_de_codigo(respuesta):
            try:
                compile(candidato, "<verificacion>", "exec")
            except SyntaxError as e:
                problemas_codigo.append((num, f"bloque de código no compila: {e}"))
                break  # un aviso por entrada es suficiente

    return problemas_codigo


def verificar_duplicados(entradas_validas):
    """
    Deduplicación exacta + difusa sobre TODO el dataset de una vez.

    CORREGIDO (bug real encontrado al verificar un dataset ya importado de
    verdad): antes se usaba el índice PERSISTENTE compartido
    (RUTA_INDICE_DEDUP_SFT), el mismo que usan las herramientas de
    importación para ir acumulando estado entre ejecuciones reales. Si el
    dataset que se está verificando ya se había importado antes con esas
    herramientas, ese índice YA tenía registradas todas las entradas --
    así que la primera pasada de verificación las encontraba TODAS como
    "ya registradas" = duplicadas, incluida la primera entrada del
    archivo, que no tiene nada anterior con lo que compararse.

    Una verificación es una operación de LECTURA sobre el dataset, no debe
    depender de (ni alterar) el estado acumulado real -- usa un índice
    TEMPORAL y desechable, igual que ya hace auditar_duplicados_corpus.py,
    para comparar las entradas solo entre sí en esta pasada.
    """
    import tempfile

    vistos_exactos = {}
    duplicados_exactos = []

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        ruta_temporal = tmp.name

    dedup = DeduplicadorDifuso(ruta_indice=ruta_temporal, tamano_shingle=3, umbral_jaccard=0.5)
    duplicados_difusos = []

    try:
        for num, pregunta, respuesta in entradas_validas:
            clave_exacta = (pregunta, respuesta)
            if clave_exacta in vistos_exactos:
                duplicados_exactos.append((num, vistos_exactos[clave_exacta]))
                continue
            vistos_exactos[clave_exacta] = num

            texto_comparable = f"{pregunta}\n{respuesta}"
            es_dup, motivo = dedup.es_duplicado(texto_comparable)
            if es_dup:
                duplicados_difusos.append((num, motivo))
            else:
                dedup.registrar(texto_comparable)
    finally:
        dedup.conn.close()
        os.remove(ruta_temporal)
        for sufijo in ("-wal", "-shm"):
            ruta_extra = ruta_temporal + sufijo
            if os.path.exists(ruta_extra):
                os.remove(ruta_extra)

    return duplicados_exactos, duplicados_difusos


def verificar_longitud(entradas_validas):
    """ Tokeniza cada entrada con el tokenizador real y la compara contra block_size. """
    tokenizer = get_tokenizer()
    block_size = CONFIG_DEFAULT["block_size"]
    demasiado_largas = []

    for num, pregunta, respuesta in entradas_validas:
        texto_completo = f"<|im_start|>user\n{pregunta}<|im_end|>\n<|im_start|>assistant\n{respuesta}<|im_end|>\n"
        n_tokens = len(tokenizer.encode(texto_completo, allowed_special="all"))
        if n_tokens > block_size:
            demasiado_largas.append((num, n_tokens))

    return demasiado_largas, block_size


def verificar_thought_balanceado(entradas_validas):
    desbalanceadas = []
    for num, pregunta, respuesta in entradas_validas:
        n_abre = respuesta.count("<thought>")
        n_cierra = respuesta.count("</thought>")
        if n_abre != n_cierra:
            desbalanceadas.append((num, n_abre, n_cierra))
    return desbalanceadas


# NUEVO (bug real encontrado: un ejemplo así llegó a colarse hasta el
# dataset ya importado, sin que ninguna comprobación existente lo
# detectara). Reutiliza la misma detección que ya se añadió en
# generar_dataset_ollama_gui.py y verificar_carpeta_generada.py, para
# que el dataset final tenga la misma protección como última puerta
# antes del ajuste fino, no solo en la verificación previa a importar.
def verificar_metacomentario_formato(entradas_validas):
    from generar_dataset_ollama_gui import _contiene_metacomentario_de_formato
    encontradas = []
    for num, pregunta, respuesta in entradas_validas:
        if _contiene_metacomentario_de_formato(pregunta) or _contiene_metacomentario_de_formato(respuesta):
            encontradas.append(num)
    return encontradas


# NUEVO (bug real encontrado el 16 de septiembre: varios ejemplos de RoPE ya
# importados al dataset tenían el <thought> en inglés y la respuesta final en
# español -- ni generar_dataset_ollama_gui.py ni verificar_carpeta_generada.py
# lo detectaban en su momento porque el filtro de idioma solo comprobaba la
# respuesta final, nunca el thought; y este script, la última puerta antes
# del entrenamiento, no comprobaba idioma en absoluto). Como aquí el thought
# ya viene embebido dentro de "respuesta" (formato ChatML, no los tres campos
# separados del .txt), una sola comprobación sobre respuesta cubre ambos.
def verificar_idioma_dataset(entradas_validas):
    from generar_dataset_ollama_gui import _parece_ingles, _contiene_caracteres_cjk
    con_ingles = []
    con_cjk = []
    for num, pregunta, respuesta in entradas_validas:
        if _parece_ingles(f"{pregunta} {respuesta}"):
            con_ingles.append(num)
        if _contiene_caracteres_cjk(f"{pregunta} {respuesta}"):
            con_cjk.append(num)
    return con_ingles, con_cjk


def main():
    lineas = cargar_lineas_crudas()
    print(f"📄 Archivo: {DATASET_PATH}")
    print(f"📊 Líneas totales en el archivo: {len(lineas):,}\n")

    print("=" * 65)
    print("1. VALIDEZ JSON Y ESTRUCTURA")
    print("=" * 65)
    entradas_validas, problemas_estructura = validar_json_y_estructura(lineas)
    print(f"✅ Entradas válidas: {len(entradas_validas):,}")
    print(f"{'⚠️' if problemas_estructura else '✅'} Problemas encontrados: {len(problemas_estructura)}")
    for p in problemas_estructura[:10]:
        print(f"   {p}")
    if len(problemas_estructura) > 10:
        print(f"   ... y {len(problemas_estructura) - 10} más")

    print("\n" + "=" * 65)
    print("2. CÓDIGO PYTHON ROTO")
    print("=" * 65)
    problemas_codigo = verificar_codigo(entradas_validas)
    if problemas_codigo:
        print(f"⚠️  {len(problemas_codigo)} entradas con código sospechoso o que no compila:")
        for num, motivo in problemas_codigo[:10]:
            print(f"   Línea {num}: {motivo}")
        if len(problemas_codigo) > 10:
            print(f"   ... y {len(problemas_codigo) - 10} más")
    else:
        print("✅ Ningún bloque de código detectado con problemas de sintaxis.")

    print("\n" + "=" * 65)
    print("3. DUPLICADOS (exactos + difusos)")
    print("=" * 65)
    duplicados_exactos, duplicados_difusos = verificar_duplicados(entradas_validas)
    print(f"{'⚠️' if duplicados_exactos else '✅'} Duplicados exactos: {len(duplicados_exactos)}")
    for num, num_original in duplicados_exactos[:5]:
        print(f"   Línea {num} es duplicado exacto de la línea {num_original}")
    print(f"{'⚠️' if duplicados_difusos else '✅'} Duplicados difusos (similares): {len(duplicados_difusos)}")
    for num, motivo in duplicados_difusos[:5]:
        print(f"   Línea {num}: {motivo}")

    print("\n" + "=" * 65)
    print("4. LONGITUD FRENTE A LA VENTANA DE CONTEXTO")
    print("=" * 65)
    demasiado_largas, block_size = verificar_longitud(entradas_validas)
    print(f"Ventana de contexto del modelo (block_size): {block_size} tokens")
    if demasiado_largas:
        print(f"⚠️  {len(demasiado_largas)} entradas superan el límite:")
        for num, n_tokens in demasiado_largas[:10]:
            print(f"   Línea {num}: {n_tokens} tokens")
    else:
        print("✅ Todas las entradas caben dentro de la ventana de contexto.")

    print("\n" + "=" * 65)
    print("5. ETIQUETAS <thought> BALANCEADAS")
    print("=" * 65)
    desbalanceadas = verificar_thought_balanceado(entradas_validas)
    if desbalanceadas:
        print(f"⚠️  {len(desbalanceadas)} entradas con <thought>/</thought> desbalanceados:")
        for num, n_abre, n_cierra in desbalanceadas[:10]:
            print(f"   Línea {num}: {n_abre} aperturas, {n_cierra} cierres")
    else:
        print("✅ Todas las etiquetas <thought> están correctamente balanceadas.")

    print("\n" + "=" * 65)
    print("6. METACOMENTARIO DE FORMATO (el modelo narrando su propio proceso)")
    print("=" * 65)
    con_metacomentario = verificar_metacomentario_formato(entradas_validas)
    if con_metacomentario:
        print(f"⚠️  {len(con_metacomentario)} entradas donde el modelo narra el formato P:/THOUGHT:/R: en vez de responder directamente:")
        for num in con_metacomentario[:10]:
            print(f"   Línea {num}")
        if len(con_metacomentario) > 10:
            print(f"   ... y {len(con_metacomentario) - 10} más")
    else:
        print("✅ Ninguna entrada con metacomentario de formato detectado.")

    print("\n" + "=" * 65)
    print("7. IDIOMA (inglés y caracteres chinos/japoneses/coreanos mezclados)")
    print("=" * 65)
    con_ingles, con_cjk = verificar_idioma_dataset(entradas_validas)
    if con_ingles:
        print(f"⚠️  {len(con_ingles)} entradas con inglés detectado (incluye el <thought>, no solo la respuesta final):")
        for num in con_ingles[:10]:
            print(f"   Línea {num}")
        if len(con_ingles) > 10:
            print(f"   ... y {len(con_ingles) - 10} más")
    else:
        print("✅ Ninguna entrada con inglés detectado.")
    if con_cjk:
        print(f"⚠️  {len(con_cjk)} entradas con caracteres chinos/japoneses/coreanos mezclados:")
        for num in con_cjk[:10]:
            print(f"   Línea {num}")
        if len(con_cjk) > 10:
            print(f"   ... y {len(con_cjk) - 10} más")
    else:
        print("✅ Ninguna entrada con caracteres chinos/japoneses/coreanos detectada.")

    print("\n" + "=" * 65)
    print("RESUMEN FINAL")
    print("=" * 65)
    # CORREGIDO: 'problemas_estructura' cuenta líneas que NUNCA llegaron a
    # formar parte de 'entradas_validas' (se descartaron en el paso 1) --
    # incluirlas aquí y restarlas de len(entradas_validas) las restaba DOS
    # veces, pudiendo dar un resultado negativo sin sentido ("-2 de 8").
    # El recuento de "limpias" solo debe restar problemas encontrados
    # DENTRO de las entradas que sí pasaron el paso 1.
    problemas_dentro_de_validas = (
        len(problemas_codigo) + len(duplicados_exactos) + len(duplicados_difusos) +
        len(demasiado_largas) + len(desbalanceadas) + len(con_metacomentario) +
        len(con_ingles) + len(con_cjk)
    )
    total_problemas = len(problemas_estructura) + problemas_dentro_de_validas
    print(f"Entradas válidas y limpias: {len(entradas_validas) - problemas_dentro_de_validas:,} de {len(entradas_validas):,}")
    if total_problemas == 0:
        print("✅ El dataset está en buen estado -- sin problemas detectados.")
    else:
        print(f"⚠️  Se encontraron {total_problemas} problemas en total (ver detalle arriba).")


if __name__ == "__main__":
    main()
