"""
verificar_bin.py

Comprueba la salud de cache_y_datasets/datos_entrenamiento.bin: que el
tamaño sea coherente (múltiplo de 2 bytes/token), que todos los ids de
token estén dentro del vocabulario real, y muestra unas cuantas ventanas
de texto decodificado al azar para una inspección visual rápida.

DISEÑADO PARA SER SEGURO mientras otros procesos (preparar_corpus_bin.py,
entrenar_gui.py) siguen escribiendo en el mismo archivo con flock: este
script nunca escribe nada, y solo pide un bloqueo compartido (LOCK_SH) muy
brevemente, al principio, para capturar un tamaño de archivo consistente
-- nunca lee más allá de ese punto, y libera el bloqueo de inmediato para
no interferir con las descargas en curso.

Uso:
    python3 verificar_bin.py
    python3 verificar_bin.py --muestras 10       # más ventanas de texto
    python3 verificar_bin.py --sin-muestras       # solo los chequeos numéricos, más rápido
"""
import argparse
import fcntl
import os
import random

import numpy as np

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import get_tokenizer, CONFIG_DEFAULT

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")

TAMANO_CHUNK_TOKENS = 50_000_000  # 100MB por bloque leído, para no cargar todo en RAM


def obtener_tamano_seguro(ruta):
    """
    Devuelve el tamaño del archivo (en bytes) en un instante consistente:
    ningún escritor tenía el bloqueo exclusivo en el momento de medirlo,
    así que todo lo que hay hasta ese tamaño está completo, nada a medio
    escribir. El bloqueo se libera inmediatamente después, sin mantenerlo
    durante el resto de la verificación.
    """
    with open(ruta, "rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            f.seek(0, os.SEEK_END)
            tamano = f.tell()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    # Redondear hacia abajo al múltiplo de 2 más cercano, por seguridad
    # extra -- ver verificar_tamano_par() para el chequeo real de esto.
    return tamano


def verificar_tamano_par(tamano_bytes):
    """ Cada token ocupa 2 bytes (uint16); un tamaño impar indica corrupción real. """
    if tamano_bytes % 2 != 0:
        return False, (
            f"El archivo mide {tamano_bytes:,} bytes -- un número IMPAR. "
            f"Cada token ocupa exactamente 2 bytes, así que esto indica que "
            f"el último token quedó escrito solo a medias. Esto no debería "
            f"ocurrir con la escritura protegida por flock; si aparece, "
            f"revisa si algún proceso escribió al .bin SIN pasar por "
            f"escribir_tokens_chunk() (por ejemplo, a mano, o con una "
            f"versión antigua de algún script)."
        )
    return True, None


def verificar_rango_tokens(ruta, tamano_bytes_seguro, vocab_size):
    """
    Recorre el archivo POR BLOQUES (sin cargarlo entero en memoria) hasta
    el tamaño seguro capturado, comprobando que cada id de token esté
    dentro del vocabulario real [0, vocab_size). Un valor fuera de rango
    indicaría datos corruptos o escritos con un formato/dtype incorrecto.
    """
    n_tokens_seguro = tamano_bytes_seguro // 2
    fuera_de_rango = 0
    primer_indice_malo = None
    primer_valor_malo = None

    with open(ruta, "rb") as f:
        indice_actual = 0
        while indice_actual < n_tokens_seguro:
            n_leer = min(TAMANO_CHUNK_TOKENS, n_tokens_seguro - indice_actual)
            bloque = np.fromfile(f, dtype=np.uint16, count=n_leer)
            if len(bloque) == 0:
                break

            malos = np.where(bloque >= vocab_size)[0]
            if len(malos) > 0:
                fuera_de_rango += len(malos)
                if primer_indice_malo is None:
                    primer_indice_malo = indice_actual + int(malos[0])
                    primer_valor_malo = int(bloque[malos[0]])

            indice_actual += len(bloque)

    if fuera_de_rango > 0:
        return False, (
            f"{fuera_de_rango:,} tokens fuera del vocabulario válido "
            f"(vocab_size={vocab_size}). Primer caso: posición {primer_indice_malo:,}, "
            f"valor {primer_valor_malo} (debería ser 0-{vocab_size - 1}). "
            f"Esto sugiere datos corruptos o escritos con un dtype incorrecto."
        )
    return True, f"Los {n_tokens_seguro:,} tokens comprobados están dentro del vocabulario válido (0-{vocab_size - 1})."


def muestrear_texto(ruta, tamano_bytes_seguro, tokenizer, n_muestras=5, ventana_tokens=60):
    """
    Extrae n_muestras ventanas de texto en posiciones aleatorias del
    archivo (dentro del tamaño seguro) y las decodifica, para una
    inspección visual rápida -- ¿esto se parece de verdad a español, o hay
    algo raro (basura, un idioma inesperado, texto repetido de forma
    sospechosa)? Usa lecturas puntuales (seek + read acotado), no carga
    nada más que esas ventanas pequeñas en memoria.
    """
    n_tokens_seguro = tamano_bytes_seguro // 2
    if n_tokens_seguro < ventana_tokens:
        return []

    muestras = []
    with open(ruta, "rb") as f:
        for _ in range(n_muestras):
            inicio = random.randint(0, n_tokens_seguro - ventana_tokens)
            f.seek(inicio * 2)
            bloque = np.fromfile(f, dtype=np.uint16, count=ventana_tokens)
            texto = tokenizer.decode(bloque.tolist())
            muestras.append((inicio, texto))
    return muestras


def main():
    parser = argparse.ArgumentParser(description="Verifica la salud de datos_entrenamiento.bin de forma segura.")
    parser.add_argument("--muestras", type=int, default=5, help="Cuántas ventanas de texto mostrar (por defecto: 5)")
    parser.add_argument("--sin-muestras", action="store_true", help="Solo chequeos numéricos, sin decodificar texto")
    args = parser.parse_args()

    if not os.path.exists(DATOS_BIN):
        print(f"❌ No existe {DATOS_BIN} todavía.")
        return

    print("Capturando un tamaño de archivo consistente (bloqueo breve, no interfiere con descargas en curso)...")
    tamano_bytes = obtener_tamano_seguro(DATOS_BIN)
    n_tokens = tamano_bytes // 2
    print(f"📊 Tamaño verificado en este instante: {tamano_bytes:,} bytes (~{n_tokens:,} tokens)\n")

    print("=== 1. Tamaño par (múltiplo de 2 bytes/token) ===")
    ok_tamano, detalle_tamano = verificar_tamano_par(tamano_bytes)
    print(f"{'✅' if ok_tamano else '❌'} {detalle_tamano or 'Tamaño correcto, número par de bytes.'}")

    print("\n=== 2. Todos los tokens dentro del vocabulario válido ===")
    vocab_size = CONFIG_DEFAULT["vocab_size"]
    ok_rango, detalle_rango = verificar_rango_tokens(DATOS_BIN, tamano_bytes, vocab_size)
    print(f"{'✅' if ok_rango else '❌'} {detalle_rango}")

    if not args.sin_muestras:
        print(f"\n=== 3. Muestras de texto decodificado (inspección visual) ===")
        tokenizer = get_tokenizer()
        muestras = muestrear_texto(DATOS_BIN, tamano_bytes, tokenizer, n_muestras=args.muestras)
        for i, (posicion, texto) in enumerate(muestras, 1):
            texto_limpio = texto.replace("\n", " ⏎ ")
            print(f"\n[Muestra {i}, posición de token {posicion:,}]")
            print(f"  {texto_limpio[:300]}")

    print("\n" + "=" * 70)
    if ok_tamano and ok_rango:
        print("✅ El corpus supera las comprobaciones automáticas. Revisa las muestras")
        print("   de texto de arriba a simple vista para confirmar que tienen sentido.")
    else:
        print("❌ Se encontraron problemas -- revisa los detalles de arriba antes de")
        print("   seguir acumulando más datos o de lanzar un entrenamiento con este .bin.")


if __name__ == "__main__":
    main()
