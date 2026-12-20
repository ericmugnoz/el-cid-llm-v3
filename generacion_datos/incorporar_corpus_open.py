"""
incorporar_corpus_open.py

Incorpora automaticamente el contenido de carpetas_datos/corpus_open (el
texto generado con generar_corpus_ollama.py / generar_corpus_ollama_gui.py)
al corpus principal (datos_entrenamiento.bin), con deduplicacion completa
(exacta + difusa MinHash/LSH) -- reutiliza directamente
ingerir_desde_carpeta_local() de preparar_corpus_bin.py, sin duplicar esa
logica.

Tras procesar cada archivo, se archiva en corpus_open_incorporado (tanto si
se incorporo como si se descarto por duplicado), para no volver a
procesarlo la proxima vez que se ejecute este script -- mismo patron que
libros_nuevos -> libros_aprendidos.

Uso:
    python3 incorporar_corpus_open.py
    python3 incorporar_corpus_open.py --objetivo-tokens 5000000
"""
import argparse
import os

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "limpieza_y_mantenimiento"))
from preparar_corpus_bin import ingerir_desde_carpeta_local

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_CORPUS_OPEN = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open")
CARPETA_INCORPORADO = os.path.join(BASE_DIR, "datos", "carpetas_datos", "corpus_open_incorporado")


def main():
    parser = argparse.ArgumentParser(
        description="Incorpora el contenido de corpus_open al corpus principal, con deduplicación."
    )
    parser.add_argument(
        "--objetivo-tokens", type=int, default=None,
        help="Opcional: detener al alcanzar N tokens nuevos incorporados"
    )
    args = parser.parse_args()

    if not os.path.isdir(CARPETA_CORPUS_OPEN) or not os.listdir(CARPETA_CORPUS_OPEN):
        print(f"⚠️ No hay nada que incorporar en '{CARPETA_CORPUS_OPEN}' todavía.")
        print(f"   Genera contenido primero con generar_corpus_ollama_gui.py.")
        return

    print(f"📥 Incorporando contenido de '{CARPETA_CORPUS_OPEN}' al corpus principal...")
    print(f"   (con deduplicación exacta + difusa contra TODO el corpus existente)\n")

    resultado = ingerir_desde_carpeta_local(
        CARPETA_CORPUS_OPEN,
        objetivo_tokens=args.objetivo_tokens,
        mover_a_carpeta=CARPETA_INCORPORADO,
    )

    print(f"\n📦 Archivos procesados y archivados en: {CARPETA_INCORPORADO}")
    print(f"   (no se volverán a procesar en la próxima ejecución)")


if __name__ == "__main__":
    main()
