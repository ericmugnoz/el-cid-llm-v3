"""
detectar_pdfs_invalidos.py

Escaneo de carpetas_datos/libros_nuevos, buscando archivos .pdf
problemáticos, en DOS niveles distintos:

1. Cabecera inválida (rápido): un PDF de verdad SIEMPRE empieza con los
   bytes '%PDF-'. Si no, suele ser una página web (de error, de login, de
   "descarga no disponible") guardada por error con extensión .pdf.

2. Corrupción interna (más lento, pero real): un archivo puede tener la
   cabecera '%PDF-' correcta y aun así estar corrupto por dentro (tabla de
   referencias rota, objetos faltantes...) -- exactamente el tipo de
   archivo que pasa la comprobación de cabecera pero luego falla en
   entrenar_gui.py con errores como 'NullObject' object has no attribute
   'get'. Para detectar ESTOS, hace falta intentar abrirlo de verdad con
   pypdf, la misma librería que usa el procesamiento real.

Pensado para ejecutarse ANTES de entrenar_gui.py con lotes grandes (cientos
de archivos) -- identifica de golpe todos los archivos problemáticos, en
vez de descubrirlos uno a uno durante un procesamiento que puede tardar
horas.

Uso:
    python3 detectar_pdfs_invalidos.py
"""
import os
import shutil

from preparar_corpus_bin import (
    leer_pdf_con_timeout, TiempoAgotadoPDF, TIMEOUT_LECTURA_PDF_SEGUNDOS,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_NUEVOS = os.path.join(BASE_DIR, "datos", "carpetas_datos", "libros_nuevos")
CARPETA_INVALIDOS = os.path.join(BASE_DIR, "datos", "carpetas_datos", "libros_invalidos")


def escanear(carpeta, timeout_por_archivo=TIMEOUT_LECTURA_PDF_SEGUNDOS):
    """
    Devuelve (total_pdfs, lista_de_invalidos) donde cada invalido es una
    tupla (nombre_archivo, motivo, vista_previa_o_detalle).
    """
    archivos_pdf = [f for f in os.listdir(carpeta) if f.lower().endswith(".pdf")]
    invalidos = []

    for i, nombre in enumerate(sorted(archivos_pdf), 1):
        print(f"[{i}/{len(archivos_pdf)}] Comprobando: {nombre}")
        ruta = os.path.join(carpeta, nombre)

        # --- Nivel 1: cabecera ---
        try:
            with open(ruta, "rb") as f:
                inicio = f.read(1024)
        except Exception as e:
            invalidos.append((nombre, "no se pudo abrir", f"[{e}]"))
            continue

        if not inicio.startswith(b"%PDF-"):
            try:
                preview = inicio.decode("utf-8", errors="replace")[:150]
                preview = preview.replace("\n", " ").replace("\r", " ").strip()
            except Exception:
                preview = repr(inicio[:80])
            invalidos.append((nombre, "cabecera inválida", preview))
            continue  # ya se sabe que está mal, no hace falta el nivel 2

        # --- Nivel 2: intento de apertura real con pypdf, con timeout ---
        # Usa la MISMA función que entrenar_gui.py (leer_pdf_con_timeout,
        # compartida desde preparar_corpus_bin.py) para detectar aquí
        # exactamente la misma corrupción interna que causaría un fallo
        # más adelante durante el procesamiento real, incluido el caso de
        # corrupción severa que antes podía bloquear el escaneo entero.
        try:
            leer_pdf_con_timeout(ruta, timeout_por_archivo, extraer_texto=False)
        except TiempoAgotadoPDF:
            invalidos.append((
                nombre, "tiempo límite excedido",
                f"pypdf tardó más de {timeout_por_archivo}s intentando abrirlo -- "
                f"probablemente corrupción severa con muchas referencias rotas"
            ))
        except Exception as e:
            invalidos.append((nombre, "corrupción interna", f"{type(e).__name__}: {e}"))

    return len(archivos_pdf), invalidos


def mover_invalidos(carpeta_origen, carpeta_destino, invalidos):
    """
    Mueve cada archivo inválido a carpeta_destino, creándola si no existe.
    Devuelve cuántos se movieron con éxito.
    """
    os.makedirs(carpeta_destino, exist_ok=True)
    movidos = 0
    for nombre, _, _ in invalidos:
        origen = os.path.join(carpeta_origen, nombre)
        destino = os.path.join(carpeta_destino, nombre)
        try:
            shutil.move(origen, destino)
            movidos += 1
        except Exception as e:
            print(f"❌ No se pudo mover {nombre}: {e}")
    return movidos


def main():
    if not os.path.isdir(CARPETA_NUEVOS):
        print(f"❌ No existe la carpeta {CARPETA_NUEVOS}")
        return

    print(f"Escaneando archivos .pdf en {CARPETA_NUEVOS} ...")
    print("(el nivel 2 -- apertura real con pypdf -- puede tardar un poco más")
    print(" que una comprobación de cabecera, es normal)\n")
    total, invalidos = escanear(CARPETA_NUEVOS)

    if total == 0:
        print("No hay archivos .pdf en la carpeta.")
        return

    n_cabecera = sum(1 for _, motivo, _ in invalidos if motivo == "cabecera inválida")
    n_corrupcion = sum(1 for _, motivo, _ in invalidos if motivo == "corrupción interna")

    print(f"Total de archivos .pdf: {total}")
    print(f"PDFs inválidos encontrados: {len(invalidos)} "
          f"({n_cabecera} con cabecera inválida, {n_corrupcion} con corrupción interna)\n")

    if not invalidos:
        print("✅ Todos los archivos .pdf son válidos y se abren correctamente con pypdf.")
        return

    print("=" * 70)
    for nombre, motivo, detalle in invalidos:
        print(f"⚠️  {nombre}  [{motivo}]")
        print(f"    {detalle!r}\n")

    print("=" * 70)
    print(f"\n{len(invalidos)} de {total} archivos ({len(invalidos)/total*100:.1f}%) "
          f"son problemáticos.")
    print(
        "\nSi varios comparten el mismo motivo y contenido parecido, probablemente "
        "vengan de la misma fuente -- revisa esos títulos concretos y prueba a "
        "descargarlos de una fuente distinta si te interesa conservarlos."
    )

    respuesta = input(
        f"\n¿Mover estos {len(invalidos)} archivos a "
        f"'carpetas_datos/libros_invalidos' (fuera de la cola de "
        f"procesamiento)? [s/N]: "
    )
    if respuesta.strip().lower() == "s":
        movidos = mover_invalidos(CARPETA_NUEVOS, CARPETA_INVALIDOS, invalidos)
        print(f"\n✅ Movidos {movidos}/{len(invalidos)} archivos a {CARPETA_INVALIDOS}")
        print("   La carpeta 'libros_nuevos' ya solo tiene archivos válidos de verdad.")
    else:
        print("\nNo se ha movido nada. Puedes ejecutar este script de nuevo cuando quieras.")


if __name__ == "__main__":
    main()
