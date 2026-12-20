"""
auditar_duplicados_corpus.py

Estima la tasa REAL de duplicación (exacta y difusa) en el corpus ya
tokenizado, tomando una MUESTRA aleatoria en vez de reprocesar los 13,2B
tokens completos -- inviable en tiempo razonable, y no hace falta: una
muestra de varios cientos de fragmentos ya da una estimación fiable de
si el problema es sistemático o marginal.

Reutiliza DeduplicadorDifuso (el mismo motor de deduplicación de
preparar_corpus_bin.py) contra un índice TEMPORAL y desechable -- nunca
toca el índice real del corpus ni el del dataset SFT.

Compara con DOS umbrales a la vez:
  - "Estricto" (0.8, el mismo que usa preparar_corpus_bin.py de verdad):
    cuántos duplicados habría dejado pasar la deduplicación real tal
    como está configurada hoy.
  - "Amplio" (0.5): una red más permisiva, para detectar también
    solapamientos PARCIALES (el mismo documento con distinto recorte o
    fuente) que el umbral estricto podría no capturar.

IMPORTANTE sobre las limitaciones de este método: al ser una MUESTRA
aleatoria, es buena para estimar si la duplicación es un problema
GENERALIZADO, pero puede no encontrar duplicados RAROS y aislados (dos
documentos concretos en todo el corpus) simplemente porque el azar no
hizo que ambos cayeran en la muestra a la vez.

Uso:
    python3 auditar_duplicados_corpus.py
    python3 auditar_duplicados_corpus.py --muestras 1000 --tokens-por-fragmento 750
"""
import argparse
import os
import random
import tempfile

import numpy as np

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import get_tokenizer
from preparar_corpus_bin import DeduplicadorDifuso

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")

UMBRAL_ESTRICTO = 0.8   # el mismo que usa preparar_corpus_bin.py en producción
UMBRAL_AMPLIO = 0.5     # más permisivo, para detectar solapamientos parciales


def _muestrear_fragmentos(n_muestras, tokens_por_fragmento, semilla=None):
    """
    Lee N ventanas aleatorias de tokens_por_fragmento tokens del .bin, y
    las decodifica a texto. No respeta límites de documento (el .bin no
    los conserva) -- los fragmentos pueden empezar/terminar a mitad de
    frase, pero eso no afecta a la comparación de similitud en sí.
    """
    if not os.path.exists(DATOS_BIN):
        print(f"❌ No se encontró {DATOS_BIN}.")
        return []

    data = np.fromfile(DATOS_BIN, dtype=np.uint16)
    total_tokens = len(data)
    print(f"📊 Corpus total: {total_tokens:,} tokens")

    if total_tokens <= tokens_por_fragmento:
        print("❌ El corpus es más pequeño que un solo fragmento -- nada que muestrear.")
        return []

    rng = random.Random(semilla)
    tokenizer = get_tokenizer()
    fragmentos = []

    posiciones_ya_usadas = set()
    intentos = 0
    max_intentos = n_muestras * 5  # margen por si hay colisiones de posición

    while len(fragmentos) < n_muestras and intentos < max_intentos:
        intentos += 1
        inicio = rng.randint(0, total_tokens - tokens_por_fragmento)
        # Evitar solapamiento fuerte entre fragmentos ya elegidos (no es
        # crítico, pero da una muestra algo más representativa)
        if any(abs(inicio - p) < tokens_por_fragmento for p in posiciones_ya_usadas):
            continue
        posiciones_ya_usadas.add(inicio)

        ventana = data[inicio:inicio + tokens_por_fragmento].astype(np.int64).tolist()
        texto = tokenizer.decode(ventana)
        fragmentos.append((inicio, texto))

    return fragmentos


def auditar(n_muestras=500, tokens_por_fragmento=500, semilla=42):
    fragmentos = _muestrear_fragmentos(n_muestras, tokens_por_fragmento, semilla)
    if not fragmentos:
        return

    print(f"🔍 Comparando {len(fragmentos)} fragmentos aleatorios "
          f"({tokens_por_fragmento} tokens cada uno)...\n")

    # Índice TEMPORAL y desechable -- nunca toca los índices reales del
    # corpus ni del dataset SFT. Se crea uno para cada umbral, ya que el
    # umbral se fija al construir el índice de bandas LSH.
    resultados = {}
    for nombre_umbral, umbral in [("estricto", UMBRAL_ESTRICTO), ("amplio", UMBRAL_AMPLIO)]:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            ruta_temporal = tmp.name

        dedup = DeduplicadorDifuso(ruta_indice=ruta_temporal, umbral_jaccard=umbral)
        duplicados_encontrados = []
        try:
            for i, (inicio, texto) in enumerate(fragmentos):
                es_dup, motivo = dedup.es_duplicado(texto)
                if es_dup:
                    duplicados_encontrados.append((inicio, motivo, texto))
                else:
                    dedup.registrar(texto)
        finally:
            dedup.conn.close()
            os.remove(ruta_temporal)
            # Limpiar también los archivos WAL/SHM que SQLite puede dejar
            for sufijo in ("-wal", "-shm"):
                ruta_extra = ruta_temporal + sufijo
                if os.path.exists(ruta_extra):
                    os.remove(ruta_extra)

        resultados[nombre_umbral] = duplicados_encontrados

    total = len(fragmentos)
    n_estricto = len(resultados["estricto"])
    n_amplio = len(resultados["amplio"])

    print("=" * 60)
    print("RESULTADO DE LA AUDITORÍA")
    print("=" * 60)
    print(f"Fragmentos muestreados: {total}")
    print(f"\nUmbral ESTRICTO (0.8, el que usa el corpus en producción):")
    print(f"  Duplicados/casi-duplicados encontrados: {n_estricto} de {total} "
          f"({n_estricto/total*100:.2f}%)")
    print(f"\nUmbral AMPLIO (0.5, detecta también solapamientos parciales):")
    print(f"  Duplicados/casi-duplicados encontrados: {n_amplio} de {total} "
          f"({n_amplio/total*100:.2f}%)")

    if n_amplio > 0:
        print(f"\n📋 Ejemplos encontrados con el umbral amplio (hasta 3):")
        for inicio, motivo, texto in resultados["amplio"][:3]:
            print(f"\n  Posición en el corpus: token {inicio:,}")
            print(f"  Motivo: {motivo}")
            print(f"  Fragmento (primeros 150 caracteres): {texto[:150]!r}")

    print("\n" + "=" * 60)
    if n_estricto == 0 and n_amplio == 0:
        print("✅ No se encontró ningún indicio de duplicación en la muestra --")
        print("   la deduplicación durante la construcción del corpus parece")
        print("   haber funcionado bien. (Recuerda: esto es una muestra, no")
        print("   una garantía absoluta sobre los 13,2B tokens completos.)")
    elif n_estricto == 0 and n_amplio > 0:
        print("ℹ️  No hay duplicados que el umbral de producción (0.8) hubiera")
        print("   dejado pasar, pero sí algunos solapamientos parciales con el")
        print("   umbral más amplio -- revisa los ejemplos de arriba para juzgar")
        print("   si son un problema real o solo temas/frases comunes.")
    else:
        print("⚠️  Se encontraron posibles duplicados incluso con el umbral de")
        print("   producción -- revisa los ejemplos de arriba. Si son duplicados")
        print("   reales, podría valer la pena investigar más a fondo esas fuentes.")


def main():
    parser = argparse.ArgumentParser(description="Audita por muestreo la tasa de duplicación real del corpus.")
    parser.add_argument("--muestras", type=int, default=500, help="Número de fragmentos a comparar (por defecto: 500)")
    parser.add_argument("--tokens-por-fragmento", type=int, default=500, help="Tamaño de cada fragmento en tokens (por defecto: 500)")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla aleatoria, para resultados reproducibles")
    args = parser.parse_args()
    auditar(n_muestras=args.muestras, tokens_por_fragmento=args.tokens_por_fragmento, semilla=args.semilla)


if __name__ == "__main__":
    main()
