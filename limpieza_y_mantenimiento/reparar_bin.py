"""
reparar_bin.py

Herramienta de emergencia: si datos_entrenamiento.bin quedo con un tamano
IMPAR (senal de que el proceso se corto a mitad de escribir el ultimo
fragmento -- por ejemplo, si se cerro la terminal de entrenar_gui.py
mientras procesaba un libro), este script recorta el archivo al ultimo
token COMPLETO, descartando solo el byte suelto sobrante.

No hace falta ejecutarlo nunca si verificar_bin.py no reporta ningun
problema de tamano -- es una red de seguridad para el caso raro en que
si ocurra, no un paso habitual del flujo de trabajo.

Uso:
    python3 verificar_bin.py          # primero, para confirmar si hace falta
    python3 reparar_bin.py            # solo si el anterior reporto tamano impar
"""
import os
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")


def main():
    if not os.path.exists(DATOS_BIN):
        print(f"❌ No existe {DATOS_BIN}.")
        return

    tamano = os.path.getsize(DATOS_BIN)

    if tamano % 2 == 0:
        print(f"✅ El archivo ya tiene un tamaño correcto ({tamano:,} bytes, "
              f"{tamano // 2:,} tokens). No hace falta reparar nada.")
        return

    print(f"⚠️  Tamaño actual: {tamano:,} bytes -- es IMPAR, señal de un token "
          f"escrito solo a medias (probablemente por un corte inesperado del "
          f"proceso mientras escribía).")

    tamano_reparado = tamano - 1
    respuesta = input(
        f"\n¿Recortar el archivo a {tamano_reparado:,} bytes "
        f"({tamano_reparado // 2:,} tokens completos), descartando solo "
        f"el último byte suelto? Se hace una copia de seguridad antes. [s/N]: "
    )
    if respuesta.strip().lower() != "s":
        print("Cancelado, no se ha tocado nada.")
        return

    copia_seguridad = DATOS_BIN + ".backup_antes_de_reparar"
    print(f"Haciendo copia de seguridad en {copia_seguridad} ...")
    shutil.copy2(DATOS_BIN, copia_seguridad)

    with open(DATOS_BIN, "r+b") as f:
        f.truncate(tamano_reparado)

    print(f"\n✅ Reparado. Nuevo tamaño: {tamano_reparado:,} bytes "
          f"({tamano_reparado // 2:,} tokens).")
    print(f"   Copia de seguridad del archivo original (por si acaso) en:")
    print(f"   {copia_seguridad}")
    print(f"   Puedes borrar esa copia cuando confirmes que todo va bien.")


if __name__ == "__main__":
    main()
