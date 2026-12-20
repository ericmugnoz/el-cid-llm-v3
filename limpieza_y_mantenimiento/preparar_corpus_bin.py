"""
preparar_corpus_bin.py

Ingiere texto masivo hacia 'cache_y_datasets/datos_entrenamiento.bin' SIN
cargar el corpus completo en memoria, con deduplicación en DOS niveles:

  1. EXACTA: hash del documento completo -- detecta copias byte a byte.
  2. DIFUSA (MinHash + LSH): detecta documentos "casi iguales" aunque no
     sean idénticos byte a byte (una frase institucional reformateada, un
     párrafo con una palabra cambiada, boilerplate repetido entre fuentes
     distintas). Es la misma familia de técnicas que usan los pipelines de
     limpieza de corpus reales (C4, RefinedWeb, etc.), implementada aquí
     sin depender de ninguna librería externa nueva -- solo hashlib y
     sqlite3, que ya tienes.

Cómo funciona la deduplicación difusa, en corto:
  - Cada documento se trocea en "shingles" (ventanas de 5 palabras).
  - Se calcula una "firma" MinHash: 64 números que resumen el conjunto de
    shingles de forma que dos documentos parecidos tienden a tener firmas
    parecidas (comparten muchas posiciones iguales).
  - La firma se divide en bandas (LSH); si dos documentos comparten la
    misma banda, son CANDIDATOS a duplicado -- así no hay que comparar cada
    documento nuevo contra todos los anteriores (eso sería intratable a
    millones de documentos), solo contra los pocos que ya coinciden en
    alguna banda.
  - Antes de descartar un candidato, se calcula la similitud de Jaccard
    real estimada entre firmas; solo se omite si supera el umbral
    (por defecto 0.8 -- bastante parecido, no solo "tienen palabras en
    común").

El índice de deduplicación (hashes exactos + firmas + bandas) se guarda en
'cache_y_datasets/indice_dedup.db' (SQLite) y persiste entre ejecuciones
distintas del script, en días distintos, con fuentes distintas.

REQUISITOS (instalar solo lo que vayas a usar):
    pip install datasets --break-system-packages     # para la fuente Hugging Face
    (tiktoken y pypdf ya los necesitas para el resto del proyecto)

EJEMPLOS DE USO
----------------

1) Bajar ~200 millones de tokens de un corpus general en español desde
   Hugging Face (streaming, sin descargar el dataset entero):

    python3 preparar_corpus_bin.py huggingface \\
        --dataset josecannete/large_spanish_corpus \\
        --config all_wikis \\
        --split train \\
        --objetivo-tokens 200000000

2) Ingerir una carpeta local de .txt/.pdf:

    python3 preparar_corpus_bin.py local --carpeta ./literatura_publica

Puedes cortar el proceso en cualquier momento con Ctrl+C: lo que ya se
escribió en el .bin (y el índice de deduplicación) queda guardado.
"""

import argparse
import hashlib
import multiprocessing
import os
import random
import re
import sqlite3
import sys

import numpy as np

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import get_tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")
RUTA_INDICE_DEDUP = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "indice_dedup.db")
os.makedirs(os.path.dirname(DATOS_BIN), exist_ok=True)

TIMEOUT_LECTURA_PDF_SEGUNDOS = 20


class TiempoAgotadoPDF(Exception):
    """ Se lanza cuando pypdf tarda más de la cuenta intentando abrir un PDF. """
    pass


def _leer_pdf_worker(ruta, extraer_texto, cola_resultado):
    """
    Se ejecuta en un PROCESO aparte (no un hilo) -- por eso puede matarse
    de verdad desde fuera si se cuelga, sin dejar nada corriendo en
    segundo plano consumiendo CPU indefinidamente.
    """
    try:
        import pypdf
        reader = pypdf.PdfReader(ruta)
        if extraer_texto:
            texto = ""
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    texto += t + "\n"
            cola_resultado.put(("ok", texto))
        else:
            n_paginas = len(reader.pages)
            if n_paginas > 0:
                reader.pages[0].extract_text()
            cola_resultado.put(("ok", None))
    except Exception as e:
        # Se guarda tipo+mensaje como texto, no la excepcion en si -- no
        # todas las excepciones de pypdf se pueden enviar entre procesos
        # (pickle) de forma fiable.
        cola_resultado.put(("error", type(e).__name__, str(e)))


def leer_pdf_con_timeout(ruta, timeout_segundos=TIMEOUT_LECTURA_PDF_SEGUNDOS, extraer_texto=True):
    """
    Abre un PDF con pypdf bajo un límite de tiempo REAL -- función
    compartida usada tanto por entrenar_gui.py (extracción real,
    extraer_texto=True) como por detectar_pdfs_invalidos.py (solo
    comprobación, extraer_texto=False).

    CORREGIDO (dos bugs reales, encontrados en producción):

    1. Un PDF con corrupción severa (miles de referencias internas rotas)
       puede hacer que el mecanismo de recuperación de pypdf tarde
       muchísimo -- sin ningún límite, un solo archivo así podía bloquear
       TODO el procesamiento de un lote de cientos de libros de forma
       indefinida.

    2. La primera versión de este límite usaba signal.alarm(), que SOLO
       funciona en el hilo principal de Python -- Gradio (con .queue(),
       usado en entrenar_gui.py) ejecuta los manejadores de botones en un
       hilo secundario, así que signal.signal() fallaba con
       ValueError('signal only works in main thread...') en TODOS los
       archivos, no solo en los corruptos, aunque el error real quedaba
       oculto dentro del except genérico de más arriba. La solución real
       usa un PROCESO separado (multiprocessing), que funciona igual sin
       importar desde qué hilo se llame, y que además se puede terminar
       de verdad si se cuelga, no solo "abandonar".

    Si extraer_texto=True, devuelve el texto completo concatenado de
    todas las páginas. Si es False, solo fuerza la lectura de la
    estructura y la primera página (más rápido, para diagnóstico).
    """
    cola_resultado = multiprocessing.Queue()
    proceso = multiprocessing.Process(
        target=_leer_pdf_worker, args=(ruta, extraer_texto, cola_resultado)
    )
    proceso.start()
    proceso.join(timeout=timeout_segundos)

    if proceso.is_alive():
        proceso.terminate()
        proceso.join()
        raise TiempoAgotadoPDF()

    if not cola_resultado.empty():
        resultado = cola_resultado.get()
        if resultado[0] == "ok":
            return resultado[1]
        else:
            _, tipo_error, mensaje_error = resultado
            raise RuntimeError(f"{tipo_error}: {mensaje_error}")

    raise RuntimeError("El proceso de lectura del PDF terminó sin resultado (posible fallo interno).")

# ==============================================================================
# DEDUPLICACIÓN DIFUSA (MinHash + LSH)
# ==============================================================================
NUM_PERM = 64            # tamaño de la firma MinHash (más = más preciso, más lento/memoria)
NUM_BANDAS = 16           # bandas para LSH (más bandas = detecta más parecidos, más falsos positivos candidatos)
FILAS_POR_BANDA = NUM_PERM // NUM_BANDAS  # 4
UMBRAL_JACCARD = 0.8      # similitud mínima estimada para considerar "casi duplicado"
TAMANO_SHINGLE = 5        # palabras por shingle
PRIME_GRANDE = (1 << 61) - 1  # primo de Mersenne, estándar en implementaciones MinHash

# Semilla FIJA a propósito: los coeficientes de las funciones hash tienen que
# ser IDÉNTICOS en cada ejecución del script (hoy, mañana, la semana que
# viene), o dos ejecuciones distintas generarían firmas distintas para el
# MISMO texto y la deduplicación entre sesiones dejaría de funcionar.
_rng = random.Random(42)
_COEFS_A = [_rng.randint(1, PRIME_GRANDE - 1) for _ in range(NUM_PERM)]
_COEFS_B = [_rng.randint(0, PRIME_GRANDE - 1) for _ in range(NUM_PERM)]


def _hash_documento(texto):
    return hashlib.blake2b(texto.encode("utf-8"), digest_size=16).hexdigest()


def _shingles(texto, tamano_shingle=TAMANO_SHINGLE):
    palabras = re.findall(r"\w+", texto.lower())
    if len(palabras) < tamano_shingle:
        return {" ".join(palabras)} if palabras else set()
    return {" ".join(palabras[i:i + tamano_shingle]) for i in range(len(palabras) - tamano_shingle + 1)}


def _hash_shingle(shingle):
    return int(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).hexdigest(), 16)


def _firma_minhash(shingles):
    """ 64 números que resumen el documento; documentos parecidos -> firmas parecidas. """
    if not shingles:
        return tuple([0] * NUM_PERM)
    hashes_shingles = [_hash_shingle(s) for s in shingles]
    return tuple(
        min((a * h + b) % PRIME_GRANDE for h in hashes_shingles)
        for a, b in zip(_COEFS_A, _COEFS_B)
    )


def _claves_de_bandas(firma):
    """ Divide la firma en NUM_BANDAS trozos y devuelve una clave (hash corto) por cada uno. """
    claves = []
    for i in range(0, NUM_PERM, FILAS_POR_BANDA):
        trozo = firma[i:i + FILAS_POR_BANDA]
        clave = hashlib.blake2b(str(trozo).encode("utf-8"), digest_size=8).hexdigest()
        claves.append(clave)
    return claves


def _similitud_jaccard_estimada(firma_a, firma_b):
    """ Fracción de posiciones iguales entre dos firmas MinHash -- estima el Jaccard real. """
    iguales = sum(1 for x, y in zip(firma_a, firma_b) if x == y)
    return iguales / len(firma_a)


def _conectar_indice_dedup(ruta_indice=None):
    """
    ruta_indice: si no se indica, usa el índice del corpus por defecto
    (RUTA_INDICE_DEDUP). Se puede pasar una ruta distinta para mantener un
    índice de deduplicación SEPARADO -- por ejemplo, el dataset de ajuste
    fino usa su propio índice, para no mezclar preguntas de entrenamiento
    con texto del corpus general en la misma base de comparación.
    """
    ruta = ruta_indice or RUTA_INDICE_DEDUP
    # timeout=30: si otro proceso está escribiendo en este mismo instante,
    # espera hasta 30 segundos a que termine en vez de fallar de inmediato
    # con "database is locked" -- esto es lo que hace seguro lanzar varias
    # instancias de este script en paralelo, cada una ingiriendo una fuente
    # distinta pero compartiendo el mismo índice de deduplicación.
    conn = sqlite3.connect(ruta, timeout=30)
    with conn:
        # WAL (Write-Ahead Logging): permite que un proceso escriba mientras
        # otros leen sin bloquearse mutuamente -- mejora real de
        # concurrencia frente al modo por defecto de SQLite.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documentos (
                hash_exacto TEXT PRIMARY KEY,
                firma TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bandas_lsh (
                banda_idx INTEGER NOT NULL,
                clave_banda TEXT NOT NULL,
                hash_exacto TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_busqueda_bandas ON bandas_lsh(banda_idx, clave_banda)")
    return conn


class DeduplicadorDifuso:
    """
    Envuelve el índice SQLite (hashes exactos + firmas + bandas LSH) y
    ofrece dos operaciones: es_duplicado(texto) y registrar(texto).
    Mantiene un caché en memoria de las firmas consultadas en esta misma
    ejecución para no golpear la base de datos en cada comparación.

    tamano_shingle / umbral_jaccard: configurables por instancia, con los
    valores del corpus (5 palabras, 0.8) como valores por defecto. Textos
    CORTOS (como preguntas de un dataset SFT) necesitan un shingle más
    pequeño -- con ventanas de 5 palabras, hasta un solo cambio de
    redacción puede desplazar la mayoría de shingles de un texto corto y
    hundir la similitud real muy por debajo de lo que la intuición
    sugeriría (verificado: 0.455 real en un caso con solo 2 palabras
    distintas). Para textos largos del corpus, 5 palabras sigue siendo lo
    adecuado -- no cambia el comportamiento por defecto.
    """
    def __init__(self, ruta_indice=None, tamano_shingle=TAMANO_SHINGLE, umbral_jaccard=UMBRAL_JACCARD):
        self.conn = _conectar_indice_dedup(ruta_indice)
        self._cache_firmas = {}  # hash_exacto -> firma (tuple), para esta ejecución
        self.tamano_shingle = tamano_shingle
        self.umbral_jaccard = umbral_jaccard

    def _firma_de(self, hash_exacto):
        if hash_exacto in self._cache_firmas:
            return self._cache_firmas[hash_exacto]
        fila = self.conn.execute("SELECT firma FROM documentos WHERE hash_exacto = ?", (hash_exacto,)).fetchone()
        if fila is None:
            return None
        firma = tuple(int(x) for x in fila[0].split(","))
        self._cache_firmas[hash_exacto] = firma
        return firma

    def es_duplicado(self, texto):
        """ Devuelve (es_duplicado: bool, motivo: str | None). No registra nada. """
        h = _hash_documento(texto)

        # Nivel 1: exacto (rápido, cubre copias byte a byte)
        existe_exacto = self.conn.execute("SELECT 1 FROM documentos WHERE hash_exacto = ?", (h,)).fetchone()
        if existe_exacto:
            return True, "exacto"

        # Nivel 2: difuso (MinHash + LSH)
        shingles = _shingles(texto, self.tamano_shingle)
        firma = _firma_minhash(shingles)
        claves = _claves_de_bandas(firma)

        candidatos = set()
        for i, clave in enumerate(claves):
            filas = self.conn.execute(
                "SELECT hash_exacto FROM bandas_lsh WHERE banda_idx = ? AND clave_banda = ?", (i, clave)
            ).fetchall()
            for (h_candidato,) in filas:
                candidatos.add(h_candidato)

        for h_candidato in candidatos:
            firma_candidata = self._firma_de(h_candidato)
            if firma_candidata is None:
                continue
            similitud = _similitud_jaccard_estimada(firma, firma_candidata)
            if similitud >= self.umbral_jaccard:
                return True, f"difuso (similitud ~{similitud:.2f})"

        # No es duplicado: guardamos la firma calculada para no repetir el
        # trabajo si registrar() se llama justo después con el mismo texto.
        self._firma_pendiente = (h, firma, claves)
        return False, None

    def registrar(self, texto):
        """ Añade el documento al índice. Reutiliza la firma calculada en es_duplicado() si coincide. """
        h = _hash_documento(texto)
        if getattr(self, "_firma_pendiente", None) and self._firma_pendiente[0] == h:
            _, firma, claves = self._firma_pendiente
        else:
            shingles = _shingles(texto, self.tamano_shingle)
            firma = _firma_minhash(shingles)
            claves = _claves_de_bandas(firma)

        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO documentos (hash_exacto, firma) VALUES (?, ?)",
                (h, ",".join(str(x) for x in firma)),
            )
            self.conn.executemany(
                "INSERT INTO bandas_lsh (banda_idx, clave_banda, hash_exacto) VALUES (?, ?, ?)",
                [(i, clave, h) for i, clave in enumerate(claves)],
            )
        self._cache_firmas[h] = firma

    def cerrar(self):
        self.conn.close()


def contar_tokens_existentes():
    """ Tamaño del .bin en tokens, calculado por tamaño de archivo (uint16 = 2 bytes/token). Sin cargarlo en RAM. """
    if not os.path.exists(DATOS_BIN):
        return 0
    return os.path.getsize(DATOS_BIN) // 2


def escribir_tokens_chunk(tokens_ids):
    """
    Escribe un bloque de tokens al final del .bin, en modo append ('ab').

    Usa un bloqueo de archivo (fcntl.flock) alrededor de la escritura, para
    que sea seguro lanzar varias instancias de este script EN PARALELO
    (por ejemplo, una por cada fuente distinta que se quiera ingerir a la
    vez). Sin este bloqueo, el modo append por sí solo suele funcionar bien
    en la práctica en macOS/Linux para bloques de este tamaño, pero no está
    garantizado al 100% por el sistema operativo -- con flock, cada proceso
    espera su turno para escribir de forma explícita, sin ninguna duda.
    """
    if not tokens_ids:
        return 0
    arr = np.array(tokens_ids, dtype=np.uint16)
    with open(DATOS_BIN, "ab") as f:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)  # espera aquí si otro proceso está escribiendo
        except ImportError:
            pass  # Windows no tiene fcntl; sin él, se pierde la garantía extra pero no falla
        arr.tofile(f)
        try:
            fcntl.flock(f, fcntl.LOCK_UN)
        except NameError:
            pass
    return len(arr)


def ingerir_desde_huggingface(dataset_name, config, split, columna_texto, objetivo_tokens, tamano_buffer_chars):
    """
    Descarga en streaming desde Hugging Face, deduplica cada documento
    (exacto + difuso) antes de acumularlo, y escribe al .bin por bloques.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("❌ Falta la librería 'datasets'. Instálala con: pip install datasets --break-system-packages")
        sys.exit(1)

    enc = get_tokenizer()
    dedup = DeduplicadorDifuso()

    existentes_antes = contar_tokens_existentes()
    print(f"📊 Tokens ya existentes en el .bin: {existentes_antes:,}")
    print(f"🎯 Objetivo de tokens NUEVOS a añadir en esta ejecución: {objetivo_tokens:,}")
    print(f"📥 Cargando '{dataset_name}' (config={config}, split={split}) en modo streaming...")

    ds = load_dataset(dataset_name, config, split=split, streaming=True)

    buffer = []
    buffer_chars = 0
    tokens_nuevos = 0
    duplicados_exactos = 0
    duplicados_difusos = 0

    def volcar_buffer():
        nonlocal buffer, buffer_chars, tokens_nuevos
        if not buffer:
            return 0
        bloque = "\n".join(buffer)
        ids = enc.encode_ordinary(bloque)
        n = escribir_tokens_chunk(ids)
        tokens_nuevos += n
        buffer = []
        buffer_chars = 0
        return n

    try:
        for ejemplo in ds:
            texto = ejemplo.get(columna_texto, "")
            if not texto or not texto.strip():
                continue

            es_dup, motivo = dedup.es_duplicado(texto)
            if es_dup:
                if motivo == "exacto":
                    duplicados_exactos += 1
                else:
                    duplicados_difusos += 1
                continue
            dedup.registrar(texto)

            buffer.append(texto)
            buffer_chars += len(texto)

            if buffer_chars >= tamano_buffer_chars:
                n = volcar_buffer()
                print(
                    f"  +{n:,} tokens  (acumulado nuevo: {tokens_nuevos:,} / objetivo {objetivo_tokens:,}) "
                    f"| duplicados: {duplicados_exactos:,} exactos, {duplicados_difusos:,} difusos"
                )
                if tokens_nuevos >= objetivo_tokens:
                    break

        if tokens_nuevos < objetivo_tokens:
            n = volcar_buffer()
            if n:
                print(f"  +{n:,} tokens  (bloque final)")

    except KeyboardInterrupt:
        print("\n⏹️  Interrumpido por el usuario (Ctrl+C).")
        print("   Lo que ya se escribió en el .bin y el índice de deduplicación se conservan.")
    finally:
        dedup.cerrar()

    total_final = contar_tokens_existentes()
    print(f"\n✅ Terminado. Tokens nuevos añadidos en esta ejecución: {tokens_nuevos:,}")
    print(f"🔁 Duplicados omitidos: {duplicados_exactos:,} exactos + {duplicados_difusos:,} difusos = {duplicados_exactos + duplicados_difusos:,} totales")
    print(f"📊 Total acumulado en '{os.path.basename(DATOS_BIN)}': {total_final:,} tokens")


def ingerir_desde_carpeta_local(carpeta, objetivo_tokens=None, mover_a_carpeta=None):
    """
    Ingiere .txt/.pdf de una carpeta local, deduplicando cada archivo
    (exacto + difuso).

    Si se indica mover_a_carpeta, cada archivo se traslada ahí después de
    procesarlo (tanto si se incorporó como si se descartó por duplicado) --
    así no se vuelve a procesar en la siguiente ejecución. Mismo patrón que
    libros_nuevos -> libros_aprendidos en entrenar_gui.py.
    """
    import shutil
    import pypdf

    if not os.path.isdir(carpeta):
        print(f"❌ La carpeta '{carpeta}' no existe.")
        sys.exit(1)

    if mover_a_carpeta:
        os.makedirs(mover_a_carpeta, exist_ok=True)

    enc = get_tokenizer()
    dedup = DeduplicadorDifuso()
    archivos = sorted(f for f in os.listdir(carpeta) if f.lower().endswith(('.pdf', '.txt')))

    if not archivos:
        print(f"⚠️ No hay archivos .pdf/.txt en '{carpeta}'.")
        return {"tokens_nuevos": 0, "duplicados_exactos": 0, "duplicados_difusos": 0, "archivos_procesados": 0}

    existentes_antes = contar_tokens_existentes()
    print(f"📊 Tokens ya existentes en el .bin: {existentes_antes:,}")
    print(f"📄 Archivos a procesar: {len(archivos)}")

    tokens_nuevos = 0
    duplicados_exactos = 0
    duplicados_difusos = 0
    archivos_procesados = 0
    try:
        for nombre in archivos:
            ruta = os.path.join(carpeta, nombre)
            texto = ""
            try:
                if nombre.lower().endswith('.pdf'):
                    reader = pypdf.PdfReader(ruta)
                    for page in reader.pages:
                        t = page.extract_text()
                        if t:
                            texto += t + "\n"
                else:
                    with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
                        texto = f.read()
            except Exception as e:
                print(f"  ❌ Error leyendo {nombre}: {e}")
                continue

            if not texto.strip():
                print(f"  ⚠️ {nombre}: sin texto extraíble, se omite.")
                continue

            es_dup, motivo = dedup.es_duplicado(texto)
            if es_dup:
                if motivo == "exacto":
                    duplicados_exactos += 1
                else:
                    duplicados_difusos += 1
                print(f"  🔁 {nombre}: duplicado ({motivo}). Se omite.")
                if mover_a_carpeta:
                    shutil.move(ruta, os.path.join(mover_a_carpeta, nombre))
                continue
            dedup.registrar(texto)

            ids = enc.encode_ordinary(texto)
            n = escribir_tokens_chunk(ids)
            tokens_nuevos += n
            archivos_procesados += 1
            print(f"  ✅ {nombre}: +{n:,} tokens  (acumulado nuevo: {tokens_nuevos:,})")

            if mover_a_carpeta:
                shutil.move(ruta, os.path.join(mover_a_carpeta, nombre))

            if objetivo_tokens and tokens_nuevos >= objetivo_tokens:
                print("🎯 Objetivo de tokens alcanzado, deteniendo antes de procesar el resto de archivos.")
                break

    except KeyboardInterrupt:
        print("\n⏹️  Interrumpido por el usuario (Ctrl+C). Lo ya escrito se conserva.")
    finally:
        dedup.cerrar()

    total_final = contar_tokens_existentes()
    print(f"\n✅ Terminado. Tokens nuevos añadidos: {tokens_nuevos:,}")
    print(f"🔁 Duplicados omitidos: {duplicados_exactos:,} exactos + {duplicados_difusos:,} difusos")
    print(f"📊 Total acumulado en '{os.path.basename(DATOS_BIN)}': {total_final:,} tokens")

    return {
        "tokens_nuevos": tokens_nuevos,
        "duplicados_exactos": duplicados_exactos,
        "duplicados_difusos": duplicados_difusos,
        "archivos_procesados": archivos_procesados,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Ingiere corpus de texto hacia datos_entrenamiento.bin en chunks, con deduplicación exacta + difusa."
    )
    subparsers = parser.add_subparsers(dest="modo", required=True)

    p_hf = subparsers.add_parser("huggingface", help="Descargar en streaming desde un dataset de Hugging Face.")
    p_hf.add_argument("--dataset", required=True, help="Nombre del dataset, ej: josecannete/large_spanish_corpus")
    p_hf.add_argument("--config", default=None, help="Config/subset del dataset, ej: all_wikis, gaussian, combined...")
    p_hf.add_argument("--split", default="train", help="Split a usar (por defecto: train)")
    p_hf.add_argument("--columna-texto", default="text", help="Nombre del campo de texto en el dataset (por defecto: text)")
    p_hf.add_argument("--objetivo-tokens", type=int, required=True, help="Cuántos tokens NUEVOS añadir en esta ejecución")
    p_hf.add_argument("--buffer-chars", type=int, default=2_000_000, help="Tamaño del bloque acumulado (en caracteres) antes de tokenizar y escribir")

    p_local = subparsers.add_parser("local", help="Ingerir una carpeta local de .txt/.pdf.")
    p_local.add_argument("--carpeta", required=True, help="Ruta a la carpeta con archivos .txt/.pdf")
    p_local.add_argument("--objetivo-tokens", type=int, default=None, help="Opcional: detener al alcanzar N tokens nuevos")
    p_local.add_argument("--mover-a", default=None, help="Opcional: carpeta donde archivar cada archivo tras procesarlo")

    args = parser.parse_args()

    if args.modo == "huggingface":
        ingerir_desde_huggingface(
            dataset_name=args.dataset,
            config=args.config,
            split=args.split,
            columna_texto=args.columna_texto,
            objetivo_tokens=args.objetivo_tokens,
            tamano_buffer_chars=args.buffer_chars,
        )
    elif args.modo == "local":
        ingerir_desde_carpeta_local(args.carpeta, objetivo_tokens=args.objetivo_tokens, mover_a_carpeta=args.mover_a)


if __name__ == "__main__":
    main()
