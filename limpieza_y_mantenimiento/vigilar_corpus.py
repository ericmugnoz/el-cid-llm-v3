"""
vigilar_corpus.py

Compara el tamano ACTUAL del corpus (datos_entrenamiento.bin) contra el
tamano que tenia cuando se lanzo el ULTIMO entrenamiento, y avisa si ha
crecido lo suficiente como para que merezca la pena reentrenar.

NO lanza ningun entrenamiento automaticamente -- entrenar cuesta tiempo y
dinero real (GPU alquilada), asi que la decision de verdad la sigue
tomando la persona. Este script solo informa.

El marcador de "ultimo entrenamiento" se actualiza automaticamente cuando
motor_entrenamiento.py termina un pre-entrenamiento con exito -- tambien
se puede actualizar a mano con --marcar-entrenado si hace falta.

Uso:
    python3 vigilar_corpus.py                    # comprobar y mostrar recomendación
    python3 vigilar_corpus.py --marcar-entrenado  # marcar el corpus actual como "ya entrenado"
"""
import argparse
import json
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_BIN = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "datos_entrenamiento.bin")
RUTA_ESTADO = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "estado_entrenamiento.json")

# Umbral por defecto: se recomienda reentrenar si el corpus creció al menos
# esto desde el último entrenamiento (en tokens NUEVOS, no porcentaje --
# un umbral absoluto es más fácil de razonar y no se dispara de forma
# extraña cuando el corpus ya es muy grande).
UMBRAL_TOKENS_NUEVOS_POR_DEFECTO = 500_000_000  # 500M tokens


def contar_tokens_actuales():
    if not os.path.exists(DATOS_BIN):
        return 0
    return os.path.getsize(DATOS_BIN) // 2  # uint16 = 2 bytes/token


def cargar_estado():
    if not os.path.exists(RUTA_ESTADO):
        return None
    try:
        with open(RUTA_ESTADO, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def guardar_estado(tokens, nota=""):
    """
    Escritura atómica del marcador de estado -- mismo patrón de seguridad
    que el resto del proyecto: se escribe en un temporal y se reemplaza
    solo si la escritura se completó, para no dejar el archivo de estado
    corrupto si algo se corta a mitad.
    """
    os.makedirs(os.path.dirname(RUTA_ESTADO), exist_ok=True)
    estado = {
        "tokens_en_ultimo_entrenamiento": tokens,
        "fecha_ultimo_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "nota": nota,
    }
    ruta_temporal = RUTA_ESTADO + ".tmp_guardando"
    with open(ruta_temporal, "w", encoding="utf-8") as f:
        json.dump(estado, f, ensure_ascii=False, indent=2)
    os.replace(ruta_temporal, RUTA_ESTADO)
    return estado


def comprobar(umbral_tokens_nuevos=UMBRAL_TOKENS_NUEVOS_POR_DEFECTO):
    """
    Devuelve un diccionario con la comparación completa -- usado tanto por
    la CLI como potencialmente por una futura GUI, sin duplicar lógica.
    """
    tokens_actuales = contar_tokens_actuales()
    estado = cargar_estado()

    if estado is None:
        return {
            "hay_estado_previo": False,
            "tokens_actuales": tokens_actuales,
            "tokens_nuevos": None,
            "recomienda_reentrenar": tokens_actuales > 0,
            "mensaje": (
                "No hay ningún entrenamiento registrado todavía -- si ya tienes "
                "corpus, este sería el primer entrenamiento." if tokens_actuales > 0
                else "No hay corpus ni entrenamiento registrado todavía."
            ),
        }

    tokens_en_ultimo = estado["tokens_en_ultimo_entrenamiento"]
    tokens_nuevos = max(0, tokens_actuales - tokens_en_ultimo)
    porcentaje_crecimiento = (tokens_nuevos / tokens_en_ultimo * 100) if tokens_en_ultimo > 0 else 0
    recomienda = tokens_nuevos >= umbral_tokens_nuevos

    return {
        "hay_estado_previo": True,
        "tokens_actuales": tokens_actuales,
        "tokens_en_ultimo_entrenamiento": tokens_en_ultimo,
        "fecha_ultimo_entrenamiento": estado["fecha_ultimo_entrenamiento"],
        "tokens_nuevos": tokens_nuevos,
        "porcentaje_crecimiento": porcentaje_crecimiento,
        "recomienda_reentrenar": recomienda,
        "mensaje": (
            f"El corpus creció {tokens_nuevos:,} tokens ({porcentaje_crecimiento:.1f}%) "
            f"desde el último entrenamiento ({estado['fecha_ultimo_entrenamiento'][:10]}). "
            + ("Supera el umbral -- puede merecer la pena reentrenar."
               if recomienda else
               f"Aún no llega al umbral de {umbral_tokens_nuevos:,} tokens nuevos.")
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Vigila el crecimiento del corpus frente al último entrenamiento.")
    parser.add_argument("--marcar-entrenado", action="store_true",
                         help="Marca el corpus actual como 'ya entrenado' (actualiza el marcador)")
    parser.add_argument("--nota", default="", help="Nota opcional al marcar como entrenado (ej: 'v1, 3 épocas')")
    parser.add_argument("--umbral", type=int, default=UMBRAL_TOKENS_NUEVOS_POR_DEFECTO,
                         help="Tokens nuevos necesarios para recomendar reentrenar (por defecto: 500M)")
    args = parser.parse_args()

    if args.marcar_entrenado:
        tokens_actuales = contar_tokens_actuales()
        estado = guardar_estado(tokens_actuales, nota=args.nota)
        print(f"✅ Marcado: {tokens_actuales:,} tokens registrados como 'último entrenamiento' "
              f"({estado['fecha_ultimo_entrenamiento']}).")
        return

    resultado = comprobar(umbral_tokens_nuevos=args.umbral)
    print(f"📊 Tokens actuales en el corpus: {resultado['tokens_actuales']:,}")
    if resultado["hay_estado_previo"]:
        print(f"📅 Último entrenamiento: {resultado['fecha_ultimo_entrenamiento']} "
              f"({resultado['tokens_en_ultimo_entrenamiento']:,} tokens)")
    print(f"\n{'🔔' if resultado['recomienda_reentrenar'] else 'ℹ️'} {resultado['mensaje']}")


if __name__ == "__main__":
    main()
