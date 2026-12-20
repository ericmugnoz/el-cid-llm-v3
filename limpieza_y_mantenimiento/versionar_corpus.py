"""
versionar_corpus.py

Sistema de snapshots (copias de seguridad con fecha) del corpus
(datos_entrenamiento.bin). Permite guardar el estado actual, listar los
snapshots disponibles, y restaurar uno anterior si hiciera falta.

Mantiene solo los ULTIMOS N snapshots (por defecto 5) -- se borran los
más antiguos automáticamente al crear uno nuevo, para no llenar el disco
indefinidamente con copias completas del corpus (que puede pesar varios
GB o más).

Uso:
    python3 versionar_corpus.py snapshot --nota "antes de mezclar corpus_open"
    python3 versionar_corpus.py listar
    python3 versionar_corpus.py restaurar --nombre datos_entrenamiento_20260901_103000.bin
"""
import argparse
import json
import os
import shutil
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")
CARPETA_VERSIONES = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "versiones_corpus")
RUTA_REGISTRO = os.path.join(CARPETA_VERSIONES, "registro.json")

MAX_SNAPSHOTS_CONSERVADOS = 5


def _cargar_registro():
    if not os.path.exists(RUTA_REGISTRO):
        return []
    try:
        with open(RUTA_REGISTRO, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _guardar_registro(registro):
    ruta_temporal = RUTA_REGISTRO + ".tmp_guardando"
    with open(ruta_temporal, "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=2)
    os.replace(ruta_temporal, RUTA_REGISTRO)


def crear_snapshot(nota="", proteger=None):
    """
    Crea un snapshot del corpus actual.

    proteger: si se indica el nombre de un snapshot, ESE nunca se poda en
    esta llamada, aunque sea el más antiguo y se haya llegado al límite --
    usado por restaurar_snapshot() para que el backup de emergencia previo
    a una restauración no pueda borrar accidentalmente el snapshot que se
    está a punto de restaurar (bug real encontrado en pruebas: sin esto,
    restaurar el snapshot más antiguo cuando ya había MAX_SNAPSHOTS podía
    borrarlo justo antes de usarlo).
    """
    if not os.path.exists(DATOS_BIN):
        print(f"❌ No existe '{DATOS_BIN}' todavía -- no hay nada que guardar.")
        return None

    os.makedirs(CARPETA_VERSIONES, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    nombre_snapshot = f"datos_entrenamiento_{timestamp}.bin"
    ruta_snapshot = os.path.join(CARPETA_VERSIONES, nombre_snapshot)

    tamano_bytes = os.path.getsize(DATOS_BIN)
    tokens = tamano_bytes // 2

    print(f"💾 Copiando {tamano_bytes / 1e9:.2f} GB ({tokens:,} tokens)... esto puede tardar un poco.")
    shutil.copy2(DATOS_BIN, ruta_snapshot)

    registro = _cargar_registro()
    registro.append({
        "nombre": nombre_snapshot,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "tokens": tokens,
        "tamano_bytes": tamano_bytes,
        "nota": nota,
    })

    # Podar snapshots antiguos, manteniendo solo los MAX_SNAPSHOTS_CONSERVADOS
    # más recientes -- evita que las copias completas del corpus llenen el
    # disco indefinidamente con el tiempo. El snapshot indicado en
    # `proteger` (si lo hay) nunca se elige para podar.
    eliminados = []
    while len(registro) > MAX_SNAPSHOTS_CONSERVADOS:
        candidatos = [r for r in registro if r["nombre"] != proteger]
        if not candidatos:
            break  # todo lo que queda está protegido -- no se poda más
        mas_antiguo = min(candidatos, key=lambda r: r["fecha"])
        registro.remove(mas_antiguo)
        ruta_a_borrar = os.path.join(CARPETA_VERSIONES, mas_antiguo["nombre"])
        if os.path.exists(ruta_a_borrar):
            os.remove(ruta_a_borrar)
        eliminados.append(mas_antiguo["nombre"])

    _guardar_registro(registro)

    print(f"✅ Snapshot creado: {nombre_snapshot}")
    if nota:
        print(f"   Nota: {nota}")
    if eliminados:
        print(f"🗑️  Snapshots antiguos eliminados (límite de {MAX_SNAPSHOTS_CONSERVADOS}): {eliminados}")

    return nombre_snapshot


def listar_snapshots():
    registro = _cargar_registro()
    if not registro:
        print("📭 No hay ningún snapshot guardado todavía.")
        return registro

    print(f"📋 Snapshots disponibles ({len(registro)}):\n")
    for r in sorted(registro, key=lambda x: x["fecha"], reverse=True):
        nota_str = f" -- {r['nota']}" if r.get("nota") else ""
        print(f"  {r['nombre']}")
        print(f"    {r['fecha']}  |  {r['tokens']:,} tokens  |  "
              f"{r['tamano_bytes'] / 1e9:.2f} GB{nota_str}")
    return registro


def restaurar_snapshot(nombre):
    registro = _cargar_registro()
    coincidencia = next((r for r in registro if r["nombre"] == nombre), None)
    if coincidencia is None:
        print(f"❌ No se encontró ningún snapshot llamado '{nombre}'. Usa 'listar' para ver los disponibles.")
        return False

    ruta_snapshot = os.path.join(CARPETA_VERSIONES, nombre)
    if not os.path.exists(ruta_snapshot):
        print(f"❌ El registro menciona '{nombre}' pero el archivo ya no existe en disco.")
        return False

    # SEGURIDAD: antes de restaurar, se guarda el corpus ACTUAL como un
    # snapshot de emergencia -- así restaurar nunca es una operación sin
    # vuelta atrás, incluso si no se había guardado antes a propósito.
    if os.path.exists(DATOS_BIN):
        print("💾 Guardando el corpus actual como snapshot de emergencia antes de restaurar...")
        crear_snapshot(nota=f"Automático, antes de restaurar {nombre}", proteger=nombre)

    print(f"♻️  Restaurando '{nombre}'...")
    # Escritura atómica: se copia a un temporal y se reemplaza solo si la
    # copia se completó -- un corte a mitad nunca deja el .bin corrupto.
    ruta_temporal = DATOS_BIN + ".tmp_restaurando"
    os.makedirs(os.path.dirname(DATOS_BIN), exist_ok=True)
    shutil.copy2(ruta_snapshot, ruta_temporal)
    os.replace(ruta_temporal, DATOS_BIN)

    print(f"✅ Corpus restaurado a la versión '{nombre}' "
          f"({coincidencia['tokens']:,} tokens, del {coincidencia['fecha']}).")
    return True


def main():
    parser = argparse.ArgumentParser(description="Gestiona snapshots (versiones) del corpus.")
    subparsers = parser.add_subparsers(dest="comando", required=True)

    p_snapshot = subparsers.add_parser("snapshot", help="Crear un snapshot del corpus actual")
    p_snapshot.add_argument("--nota", default="", help="Nota opcional describiendo este snapshot")

    subparsers.add_parser("listar", help="Listar los snapshots disponibles")

    p_restaurar = subparsers.add_parser("restaurar", help="Restaurar un snapshot anterior")
    p_restaurar.add_argument("--nombre", required=True, help="Nombre exacto del snapshot (ver 'listar')")

    args = parser.parse_args()

    if args.comando == "snapshot":
        crear_snapshot(nota=args.nota)
    elif args.comando == "listar":
        listar_snapshots()
    elif args.comando == "restaurar":
        restaurar_snapshot(args.nombre)


if __name__ == "__main__":
    main()
