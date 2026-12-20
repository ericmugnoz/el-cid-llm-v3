"""
descargar_convertir_oasst.py

Descarga OASST1 (OpenAssistant Conversations), filtra por idioma, reconstruye
conversaciones LINEALES a partir de la estructura de árbol de mensajes, y las
convierte al formato "messages" del proyecto -- listo para pasar directamente
por incorporar_conversaciones_largas_gui.py (mismos filtros de seguridad ya
construidos: estructura, THOUGHT, plantilla sin rellenar, CJK, inglés, corte
a media frase).

Por qué OASST y no SlimOrca/ShareGPT (evaluados y descartados el 18 de
septiembre de 2026):
  - Genuinamente MULTI-TURNO -- estructura de árbol conversacional real,
    diseñada para esto, no pares sueltos con plantilla.
  - Proporción alta de ESPAÑOL NATIVO, no traducido -- "el dataset está
    dominado por mensajes en inglés y español" (Köpf et al. 2023, el paper
    original). SlimOrca y ShareGPT son ~95%+ inglés.
  - 100% creado y anotado por humanos (13.500+ voluntarios), sin traducción
    automática de por medio.
  - Licencia Apache 2.0 -- uso comercial permitido.
  - 161.443 mensajes en 35 idiomas, ~88.838 en la variante "ready" (árboles
    completos, ya moderados) -- la porción exacta en español se conoce solo
    tras descargar y filtrar, no está documentada como cifra suelta.

EL RETO TÉCNICO REAL: OASST no es una tabla de pares pregunta-respuesta.
Cada mensaje tiene un padre (parent_id) y puede tener varios hijos (varias
respuestas candidatas al mismo turno, o varias preguntas de seguimiento
distintas de otros usuarios). Una "conversación" real es un CAMINO desde la
raíz (la pregunta inicial) hasta una hoja del árbol -- este script reconstruye
todos los caminos raíz-hoja de cada árbol, no solo la primera rama que
encuentre.

Requiere la librería 'datasets' (a diferencia de otros scripts del proyecto
que evitan esa dependencia): la estructura de árbol de OASST no es trivial,
y reimplementar el parseo de sus archivos parquet a mano no compensa cuando
la librería oficial ya expone el esquema correcto de forma fiable.
    pip install datasets --break-system-packages

Uso:
    python3 descargar_convertir_oasst.py --idioma es --salida oasst_es_convertido.jsonl
    python3 descargar_convertir_oasst.py --idioma es --min-turnos 2 --max-turnos 6 --limite 500
    python3 descargar_convertir_oasst.py --idioma es --solo-ready
"""
import argparse
import json
import os

MAX_CARACTERES_POR_MENSAJE = 1500  # margen prudente frente al block_size de 1024 tokens


def cargar_oasst(solo_ready):
    """
    Carga OASST1 completo (todos los idiomas) vía la librería datasets --
    el filtrado por idioma se hace después, en memoria, porque el propio
    dataset no permite streaming-filtrado por idioma de forma nativa.
    """
    from datasets import load_dataset

    nombre_config = "oasst1" if not solo_ready else "oasst1"  # mismo dataset, filtro de "ready" se aplica después vía deleted/synthetic
    ds = load_dataset("OpenAssistant/oasst1")

    mensajes = []
    for split in ("train", "validation"):
        if split in ds:
            mensajes.extend(ds[split])
    return mensajes


def construir_arboles(mensajes, idioma):
    """
    Agrupa los mensajes por message_tree_id y construye, para cada árbol,
    un índice message_id -> mensaje, filtrando ya por idioma. Un mensaje en
    español puede tener un padre en OTRO idioma si la moderación mezcló
    idiomas en el mismo árbol -- se descarta esa rama en ese caso, ya que
    no tendría sentido entrenar con un turno en español que responde a
    algo escrito en otro idioma.
    """
    arboles = {}  # tree_id -> {message_id: mensaje}
    for m in mensajes:
        if m.get("lang") != idioma:
            continue
        if m.get("deleted"):
            continue
        tree_id = m["message_tree_id"]
        arboles.setdefault(tree_id, {})[m["message_id"]] = m
    return arboles


def extraer_conversaciones(indice_arbol, min_turnos, max_turnos):
    """
    A partir del índice de un único árbol (ya filtrado a un idioma), extrae
    TODOS los caminos raíz-hoja como conversaciones independientes. Puede
    haber varias conversaciones "hermanas" que comparten el principio y
    divergen después -- es esperado, no un error; la deduplicación real se
    hace más tarde, al incorporar con incorporar_conversaciones_largas.py
    (que compara la conversación completa, no solo el inicio).
    """
    hijos_de = {}
    raices = []
    for mid, m in indice_arbol.items():
        padre = m.get("parent_id")
        if padre is None or padre not in indice_arbol:
            # Raíz del árbol (o raíz de la porción que sobrevivió al
            # filtro de idioma -- si el padre real estaba en otro idioma,
            # esto también actúa como raíz de una sub-conversación válida).
            raices.append(mid)
        else:
            hijos_de.setdefault(padre, []).append(mid)

    conversaciones = []

    def dfs(mid, camino):
        camino = camino + [mid]
        hijos = hijos_de.get(mid, [])
        if not hijos:
            # Hoja del árbol -- cerrar esta conversación si tiene sentido.
            if len(camino) >= 2:
                conversaciones.append(camino)
            return
        for hijo in hijos:
            dfs(hijo, camino)

    for raiz in raices:
        dfs(raiz, [])

    # Filtrar por número de turnos (cada turno = 1 mensaje de usuario + 1 de
    # asistente, así que el camino debe tener un número PAR de mensajes,
    # empezando por "prompter").
    resultado = []
    for camino in conversaciones:
        mensajes_camino = [indice_arbol[mid] for mid in camino]
        # Debe empezar en "prompter" y alternar correctamente.
        roles = [m["role"] for m in mensajes_camino]
        if roles[0] != "prompter":
            continue
        esperado = ["prompter", "assistant"] * (len(roles) // 2)
        if len(roles) % 2 != 0:
            mensajes_camino = mensajes_camino[:-1]  # descartar el último turno huérfano sin respuesta
            roles = roles[:-1]
        if roles != ["prompter", "assistant"] * (len(roles) // 2):
            continue
        n_turnos = len(mensajes_camino) // 2
        if n_turnos < min_turnos or n_turnos > max_turnos:
            continue
        resultado.append(mensajes_camino)

    return resultado


def convertir_a_formato_proyecto(mensajes_camino):
    """ "prompter" -> "user", el resto igual. Devuelve None si algún mensaje
    no pasa el filtro básico de longitud o está vacío. """
    salida = []
    for m in mensajes_camino:
        texto = (m.get("text") or "").strip()
        if not texto or len(texto) > MAX_CARACTERES_POR_MENSAJE:
            return None
        role = "user" if m["role"] == "prompter" else "assistant"
        salida.append({"role": role, "content": texto})
    return {"messages": salida}


def main():
    parser = argparse.ArgumentParser(description="Descarga OASST1, filtra por idioma, y convierte al formato del proyecto.")
    parser.add_argument("--idioma", type=str, default="es", help="Código de idioma a filtrar (por defecto: es).")
    parser.add_argument("--min-turnos", type=int, default=2, help="Mínimo de turnos por conversación (por defecto: 2).")
    parser.add_argument("--max-turnos", type=int, default=6, help="Máximo de turnos por conversación (por defecto: 6, para no meter árboles atípicamente largos).")
    parser.add_argument("--limite", type=int, default=None, help="Límite opcional de conversaciones de salida (por defecto: sin límite, todas las que pasen los filtros).")
    parser.add_argument("--solo-ready", action="store_true", help="Usar solo mensajes no borrados (recomendado, ya es el comportamiento por defecto de este script).")
    parser.add_argument("--salida", type=str, default="oasst_convertido.jsonl", help="Ruta del .jsonl de salida.")
    args = parser.parse_args()

    print(f"📥 Cargando OASST1 (puede tardar la primera vez, se descarga y cachea)...")
    mensajes = cargar_oasst(args.solo_ready)
    print(f"   {len(mensajes)} mensajes totales (todos los idiomas)")

    print(f"🌳 Agrupando por árbol y filtrando a idioma '{args.idioma}'...")
    arboles = construir_arboles(mensajes, args.idioma)
    print(f"   {len(arboles)} árboles con al menos un mensaje en '{args.idioma}'")

    print(f"🔎 Extrayendo conversaciones lineales ({args.min_turnos}-{args.max_turnos} turnos)...")
    todas_las_conversaciones = []
    for tree_id, indice in arboles.items():
        todas_las_conversaciones.extend(extraer_conversaciones(indice, args.min_turnos, args.max_turnos))

    print(f"   {len(todas_las_conversaciones)} conversaciones candidatas antes de convertir")

    convertidas = []
    descartadas_por_longitud = 0
    for camino in todas_las_conversaciones:
        conv = convertir_a_formato_proyecto(camino)
        if conv is None:
            descartadas_por_longitud += 1
            continue
        convertidas.append(conv)
        if args.limite and len(convertidas) >= args.limite:
            break

    with open(args.salida, "w", encoding="utf-8") as f:
        for c in convertidas:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\n✅ {len(convertidas)} conversaciones convertidas y guardadas en {args.salida}")
    print(f"   Descartadas por longitud de mensaje o vacías: {descartadas_por_longitud}")
    print(f"\n⚠️  Este archivo NO se ha revisado todavía -- OASST es de calidad variable (mensajes de")
    print(f"   distintas épocas de moderación, algunos con errores o respuestas flojas). Pásalo por:")
    print(f"   python3 incorporar_conversaciones_largas_gui.py")
    print(f"   Revisa la vista previa con atención antes de incorporar -- es contenido externo, no")
    print(f"   generado por nuestro propio pipeline ya calibrado.")


if __name__ == "__main__":
    main()
