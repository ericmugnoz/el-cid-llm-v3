import os
import re
import sqlite3
from collections import Counter
from datetime import datetime

import numpy as np
import pypdf
import torch
import gradio as gr
import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, IM_END_ID, cargar_pesos_checkpoint, SYSTEM_PROMPT

# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS Y DISPOSITIVOS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")
DB_PATH = os.path.join(BASE_DIR, "historial_chats.db")
CARPETA_EXPORTADOS = os.path.join(BASE_DIR, "datos", "respuestas_exportadas")
os.makedirs(CARPETA_EXPORTADOS, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

enc = get_tokenizer()

# Carga del modelo PyTorch
model = None
if os.path.exists(CHECKPOINT_PTH):
    try:
        model = ElCidV3(CONFIG_DEFAULT).to(device)
        model.load_state_dict(cargar_pesos_checkpoint(CHECKPOINT_PTH, map_location=device))
        model.eval()
        print("🧠 Modelo El Cid v3 (500M) cargado correctamente.")
    except Exception as e:
        print(f"❌ Error cargando el modelo: {e}")
        model = None

# ==============================================================================
# 2. PERSISTENCIA DE CHATS EN SQLITE
# ==============================================================================
# CAMBIO respecto a la versión anterior (historial_chats.json):
#
# El JSON anterior tenía dos problemas reales, no cosméticos:
#   1. guardar_todos_los_chats() reescribía el archivo COMPLETO (todos los
#      chats, todos los mensajes) en cada turno de conversación, aunque solo
#      hubiera cambiado uno. Con muchos chats o conversaciones largas, cada
#      mensaje se vuelve más lento de guardar de lo necesario.
#   2. open(CHATS_FILE, "w") trunca el archivo ANTES de escribir el JSON
#      nuevo. Si el proceso se corta a mitad de esa escritura (crash, cierre
#      forzado, corte de luz), el archivo queda a medias y es JSON inválido:
#      se pierden TODOS los chats, no solo el que se estaba escribiendo.
#
# SQLite arregla ambos de raíz: cada escritura es una transacción atómica
# (o se aplica entera o no se aplica nada — nunca queda un estado a medias),
# y aquí además solo se tocan las filas del chat que realmente cambió.
# ==============================================================================


def extraer_texto_mensaje(content):
    """
    Normaliza el campo "content" de un mensaje a texto plano.

    CORREGIDO (bug nuevo con Gradio 6): el componente gr.Chatbot de Gradio 6
    puede representar internamente el contenido de un mensaje como una LISTA
    de "bloques de contenido" (para soportar mensajes ricos/multimedia), no
    siempre como un string plano, incluso si tú solo escribiste texto. Esto
    rompía dos cosas en silencio:
      1. guardar_historial() fallaba con sqlite3.ProgrammingError al intentar
         guardar una lista de Python en una columna TEXT.
      2. responder_chat() habría escrito la representación literal del objeto
         Python (algo tipo "[{'type': 'text', ...}]") dentro del prompt en
         vez del texto real, sin dar ningún error — el modelo simplemente
         habría recibido un prompt con basura.
    Esta función se usa en AMBOS sitios para blindarlos.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        partes = []
        for item in content:
            if isinstance(item, str):
                partes.append(item)
            elif isinstance(item, dict):
                partes.append(str(item.get("text", item.get("value", ""))))
            else:
                partes.append(str(item))
        return "".join(partes)
    if isinstance(content, dict):
        return str(content.get("text", content.get("value", content)))
    return str(content)


def guardar_ultima_respuesta_txt(history):
    """
    Guarda solo el último mensaje del asistente (por ejemplo, un bloque de
    código recién generado) como un .txt independiente y descargable.
    """
    if not history:
        return None, "⚠️ No hay ninguna respuesta que guardar todavía."

    ultimo_assistant = None
    for msg in reversed(history):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            ultimo_assistant = extraer_texto_mensaje(msg.get("content", ""))
            break

    if not ultimo_assistant or not ultimo_assistant.strip():
        return None, "⚠️ No hay ninguna respuesta del asistente que guardar todavía."

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    nombre_archivo = f"respuesta_{timestamp}.txt"
    ruta = os.path.join(CARPETA_EXPORTADOS, nombre_archivo)

    with open(ruta, "w", encoding="utf-8") as f:
        f.write(ultimo_assistant)

    return ruta, f"✅ Guardado como `{nombre_archivo}` -- pulsa el enlace de arriba para descargarlo."


def guardar_conversacion_completa_txt(history):
    """ Guarda la conversación completa (ambos roles) como un único .txt. """
    if not history:
        return None, "⚠️ No hay ninguna conversación que guardar todavía."

    lineas = []
    for msg in history:
        if not isinstance(msg, dict):
            continue
        rol = "Tú" if msg.get("role") == "user" else "El Cid v3"
        texto = extraer_texto_mensaje(msg.get("content", ""))
        lineas.append(f"[{rol}]\n{texto}\n")

    if not lineas:
        return None, "⚠️ No hay ningún mensaje que guardar todavía."

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    nombre_archivo = f"conversacion_{timestamp}.txt"
    ruta = os.path.join(CARPETA_EXPORTADOS, nombre_archivo)

    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))

    return ruta, f"✅ Guardado como `{nombre_archivo}` -- pulsa el enlace de arriba para descargarlo."


def conectar_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")  # necesario para que ON DELETE CASCADE funcione
    return conn


def inicializar_db():
    """ Crea las tablas si no existen, y garantiza que exista al menos un chat. """
    conn = conectar_db()
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    nombre TEXT NOT NULL UNIQUE,
                    creado_en TEXT DEFAULT (datetime('now'))
                )
            """)
            # ON DELETE CASCADE: al borrar un chat, sus mensajes se borran
            # solos, sin tener que hacer un segundo DELETE manual.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mensajes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    posicion INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                )
            """)
            # RAG: fragmentos de documentos adjuntados a un chat concreto.
            # Un documento subido se trocea en varios fragmentos (chunks) de
            # tamaño acotado en tokens, para poder recuperar solo el trozo
            # relevante en vez de meter el documento entero en el prompt
            # (con block_size=1024 no cabría ni de lejos un documento real).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documentos_rag (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    nombre_archivo TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    contenido TEXT NOT NULL
                )
            """)
            if conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0] == 0:
                conn.execute("INSERT INTO chats (nombre) VALUES (?)", ("Chat 1",))
    finally:
        conn.close()


def listar_chats():
    """ Devuelve [(id, nombre), ...] ordenado por id de creación. """
    conn = conectar_db()
    try:
        return conn.execute("SELECT id, nombre FROM chats ORDER BY id").fetchall()
    finally:
        conn.close()


def cargar_historial(chat_id):
    """ Devuelve el historial de un chat como lista de {"role","content"}, en orden. """
    conn = conectar_db()
    try:
        filas = conn.execute(
            "SELECT role, content FROM mensajes WHERE chat_id = ? ORDER BY posicion",
            (chat_id,),
        ).fetchall()
        return [{"role": r, "content": c} for r, c in filas]
    finally:
        conn.close()


def guardar_historial(chat_id, historial):
    """
    Reemplaza el historial completo de UN chat dentro de una única transacción
    (DELETE + INSERT de todas sus filas). Al estar en la misma transacción,
    o se aplican ambas operaciones o ninguna — nunca puede quedar el chat con
    mensajes duplicados ni a medio borrar. El resto de chats no se tocan.
    """
    conn = conectar_db()
    try:
        with conn:
            conn.execute("DELETE FROM mensajes WHERE chat_id = ?", (chat_id,))
            conn.executemany(
                "INSERT INTO mensajes (chat_id, posicion, role, content) VALUES (?, ?, ?, ?)",
                [(chat_id, i, m["role"], extraer_texto_mensaje(m["content"])) for i, m in enumerate(historial)],
            )
    finally:
        conn.close()


def crear_chat(nombre):
    conn = conectar_db()
    try:
        with conn:
            cur = conn.execute("INSERT INTO chats (nombre) VALUES (?)", (nombre,))
            return cur.lastrowid
    finally:
        conn.close()


def renombrar_chat_db(chat_id, nuevo_nombre):
    """ Devuelve True si se renombró, False si el nombre ya existía en OTRO chat. """
    conn = conectar_db()
    try:
        existe = conn.execute(
            "SELECT id FROM chats WHERE nombre = ? AND id != ?", (nuevo_nombre, chat_id)
        ).fetchone()
        if existe:
            return False
        with conn:
            conn.execute("UPDATE chats SET nombre = ? WHERE id = ?", (nuevo_nombre, chat_id))
        return True
    finally:
        conn.close()


def eliminar_chat_db(chat_id):
    conn = conectar_db()
    try:
        with conn:
            conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            if conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0] == 0:
                conn.execute("INSERT INTO chats (nombre) VALUES (?)", ("Chat 1",))
    finally:
        conn.close()


inicializar_db()

# ==============================================================================
# 2bis. RAG: RECUPERACIÓN DE FRAGMENTOS DE DOCUMENTOS POR CHAT
# ==============================================================================
# Diseño deliberadamente ligero: TF-IDF + similitud coseno en NumPy puro, sin
# ninguna librería de embeddings adicional (nada de sentence-transformers ni
# modelos extra que instalar). Es más simple y 100% offline, a cambio de una
# limitación real que conviene saber: TF-IDF compara palabras literales, no
# significado — "velero" y "vela" no se reconocen como relacionadas, por
# ejemplo. Por eso se recuperan varios fragmentos (top-k), no solo el mejor:
# así, aunque el más relevante no quede primero, sigue llegando al modelo.
#
# LIMITACIÓN DE CONTEXTO IMPORTANTE: el modelo tiene block_size=1024. Cada
# fragmento recuperado le resta espacio al historial de conversación y a la
# generación. Con documentos adjuntados, la "memoria conversacional" efectiva
# se acorta bastante — es una limitación real del tamaño del modelo, no algo
# que el diseño de RAG por sí solo pueda evitar.
# ==============================================================================

STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "ante", "bajo",
    "con", "contra", "desde", "en", "entre", "hacia", "hasta", "para", "por", "según", "sin", "so",
    "sobre", "tras", "y", "e", "o", "u", "ni", "que", "como", "cuando", "donde", "pero", "sino",
    "si", "no", "se", "su", "sus", "lo", "le", "les", "me", "mi", "mis", "tu", "tus", "nos",
    "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella", "es",
    "son", "fue", "ser", "muy", "más", "menos", "ya", "también", "eso", "esto", "así", "qué",
    "cuál", "cuáles", "quién", "cómo", "porque",
}


def _tokenizar_simple(texto):
    tokens = re.findall(r"[a-záéíóúñü0-9]+", texto.lower())
    return [t for t in tokens if t not in STOPWORDS_ES and len(t) > 1]


def _construir_indice_tfidf(chunks):
    """ Devuelve (vocabulario, idf, matriz_tfidf_normalizada). Verificado con casos de prueba reales. """
    docs_tokens = [_tokenizar_simple(c) for c in chunks]
    vocabulario = {}
    for tokens in docs_tokens:
        for t in set(tokens):
            if t not in vocabulario:
                vocabulario[t] = len(vocabulario)
    n_docs, n_vocab = len(chunks), len(vocabulario)
    if n_vocab == 0:
        return vocabulario, np.zeros(0), np.zeros((n_docs, 0))
    tf = np.zeros((n_docs, n_vocab))
    df = np.zeros(n_vocab)
    for i, tokens in enumerate(docs_tokens):
        counts = Counter(tokens)
        total = len(tokens) or 1
        for palabra, c in counts.items():
            tf[i, vocabulario[palabra]] = c / total
        for palabra in set(tokens):
            df[vocabulario[palabra]] += 1
    idf = np.log((1 + n_docs) / (1 + df)) + 1
    tfidf = tf * idf
    normas = np.linalg.norm(tfidf, axis=1, keepdims=True)
    normas[normas == 0] = 1
    return vocabulario, idf, tfidf / normas


def _vectorizar_consulta(consulta, vocabulario, idf):
    tokens = _tokenizar_simple(consulta)
    vec = np.zeros(len(vocabulario))
    counts = Counter(tokens)
    total = len(tokens) or 1
    for palabra, c in counts.items():
        if palabra in vocabulario:
            j = vocabulario[palabra]
            vec[j] = (c / total) * idf[j]
    norma = np.linalg.norm(vec)
    return vec / norma if norma > 0 else vec


def _trocear_texto(texto, tokens_por_chunk=200, solape=40):
    """
    Trocea texto en fragmentos de ~tokens_por_chunk tokens, con solape entre
    fragmentos consecutivos para no cortar una idea justo por la mitad en el
    borde entre dos chunks. Usa el tokenizador real del modelo (no caracteres
    ni palabras) para que el tamaño en tokens sea exacto y predecible al
    construir el prompt luego.
    """
    ids = enc.encode_ordinary(texto)
    if not ids:
        return []
    chunks = []
    inicio = 0
    while inicio < len(ids):
        fin = min(inicio + tokens_por_chunk, len(ids))
        chunks.append(enc.decode(ids[inicio:fin]))
        if fin == len(ids):
            break
        inicio += tokens_por_chunk - solape
    return chunks


# Caché en memoria del índice TF-IDF por chat, para no recalcularlo en cada
# mensaje. Se invalida (se borra la entrada) cada vez que se ingiere o se
# elimina un documento de ese chat.
_cache_indices_rag = {}


def _obtener_indice_rag(chat_id):
    """ Devuelve (vocabulario, idf, tfidf_norm, chunks) para un chat, usando caché. """
    if chat_id in _cache_indices_rag:
        return _cache_indices_rag[chat_id]

    conn = conectar_db()
    try:
        filas = conn.execute(
            "SELECT contenido FROM documentos_rag WHERE chat_id = ? ORDER BY id", (chat_id,)
        ).fetchall()
    finally:
        conn.close()

    chunks = [f[0] for f in filas]
    if not chunks:
        indice = (None, None, None, [])
    else:
        vocabulario, idf, tfidf_norm = _construir_indice_tfidf(chunks)
        indice = (vocabulario, idf, tfidf_norm, chunks)

    _cache_indices_rag[chat_id] = indice
    return indice


def ingerir_documento_rag(chat_id, ruta_archivo):
    """
    Lee un .txt/.pdf, lo trocea y guarda los fragmentos para ese chat.
    Devuelve un mensaje de estado legible para mostrar en la UI.
    """
    nombre = os.path.basename(ruta_archivo)
    texto = ""
    try:
        if ruta_archivo.lower().endswith(".pdf"):
            reader = pypdf.PdfReader(ruta_archivo)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    texto += t + "\n"
        else:
            with open(ruta_archivo, "r", encoding="utf-8", errors="ignore") as f:
                texto = f.read()
    except Exception as e:
        return f"❌ Error leyendo {nombre}: {e}"

    if not texto.strip():
        return f"⚠️ {nombre}: no se pudo extraer texto."

    chunks = _trocear_texto(texto)
    if not chunks:
        return f"⚠️ {nombre}: el texto extraído quedó vacío tras trocear."

    conn = conectar_db()
    try:
        with conn:
            conn.executemany(
                "INSERT INTO documentos_rag (chat_id, nombre_archivo, chunk_index, contenido) VALUES (?, ?, ?, ?)",
                [(chat_id, nombre, i, c) for i, c in enumerate(chunks)],
            )
    finally:
        conn.close()

    _cache_indices_rag.pop(chat_id, None)  # invalidar caché: hay documentos nuevos
    return f"✅ {nombre}: {len(chunks)} fragmentos indexados para este chat."


def listar_documentos_rag(chat_id):
    conn = conectar_db()
    try:
        filas = conn.execute(
            "SELECT DISTINCT nombre_archivo FROM documentos_rag WHERE chat_id = ? ORDER BY nombre_archivo",
            (chat_id,),
        ).fetchall()
    finally:
        conn.close()
    return [f[0] for f in filas]


def quitar_documentos_rag(chat_id):
    conn = conectar_db()
    try:
        with conn:
            conn.execute("DELETE FROM documentos_rag WHERE chat_id = ?", (chat_id,))
    finally:
        conn.close()
    _cache_indices_rag.pop(chat_id, None)
    return "🗑️ Documentos del chat eliminados."


def buscar_contexto_rag(chat_id, pregunta, top_k=3, umbral=0.05):
    """
    Devuelve una lista de (fragmento_texto, score) relevantes para la
    pregunta, o [] si el chat no tiene documentos adjuntados o nada supera
    el umbral mínimo de similitud.
    """
    vocabulario, idf, tfidf_norm, chunks = _obtener_indice_rag(chat_id)
    if not chunks:
        return []

    vq = _vectorizar_consulta(pregunta, vocabulario, idf)
    if not np.any(vq):
        return []

    sims = tfidf_norm @ vq
    indices = np.argsort(-sims)[:top_k]
    return [(chunks[i], float(sims[i])) for i in indices if sims[i] >= umbral]


# ==============================================================================
# 3. MOTOR DE INFERENCIA EN STREAMING
# ==============================================================================
def responder_chat(prompt, history, temp, top_k, chat_id=None):
    if model is None:
        yield "⚠️ Error: el modelo no está disponible (no se encontró 'cerebro_el_cid_500M.pth' o el checkpoint no se pudo cargar; revisa la consola)."
        return

    # El system prompt va siempre al principio del contexto, antes del historial.
    # Ancla la identidad y la política de honestidad del modelo en toda conversación.
    prompt_full = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    for msg in history:
        if isinstance(msg, dict):
            role = msg.get("role", "user")
            content = extraer_texto_mensaje(msg.get("content", ""))
            if role == "user":
                prompt_full += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt_full += f"<|im_start|>assistant\n{content}<|im_end|>\n"

    # RAG: si este chat tiene documentos adjuntados, se busca el contexto
    # relevante y se inyecta DENTRO del turno de usuario, justo antes de la
    # pregunta real (no al principio del prompt). Esto es deliberado: si el
    # prompt completo supera block_size, la ventana de generación recorta
    # desde el principio (ver idx_cond más abajo), así que lo que está al
    # final —el contexto recuperado y la pregunta— es lo último en perderse.
    # El historial viejo es lo primero que se sacrifica si no cabe todo.
    pregunta_final = prompt
    if chat_id is not None:
        fragmentos = buscar_contexto_rag(chat_id, prompt)
        if fragmentos:
            bloque_contexto = "\n\n".join(
                f"[Fragmento {i + 1}]\n{texto}" for i, (texto, score) in enumerate(fragmentos)
            )
            pregunta_final = (
                f"Usa este contexto de referencia si es relevante para responder:\n\n"
                f"{bloque_contexto}\n\nPregunta: {prompt}"
            )

    prompt_full += f"<|im_start|>user\n{pregunta_final}<|im_end|>\n<|im_start|>assistant\n"

    input_ids = torch.tensor(
        [enc.encode(prompt_full, allowed_special="all")],
        dtype=torch.long,
        device=device,
    )
    # Igual que generar() en modelo.py: se recorta el prompt dejando
    # RESERVADO el margen necesario para la generación (hasta 256 tokens),
    # no solo el techo de block_size a secas. Sin esto, un prompt que ya
    # llegue a block_size (fácil con RAG, que inyecta contexto) dejaría
    # cero sitio para generar ninguna respuesta -- encontrado probando en
    # hardware real con benchmark_inferencia.py.
    block_size = CONFIG_DEFAULT['block_size']
    margen_generacion = min(256, block_size - 1)
    max_prompt_len = max(1, block_size - margen_generacion)
    if input_ids.size(1) > max_prompt_len:
        input_ids = input_ids[:, -max_prompt_len:]

    tokens_gen = []

    # CAMBIO (caché KV): antes, cada token nuevo recalculaba el forward pass
    # COMPLETO sobre todo el historial de la conversación -- medido en
    # benchmark_inferencia.py, esto causaba una caída del 85% en tokens/seg
    # con conversaciones largas (18 tok/s -> 2.7 tok/s). Ahora, igual que en
    # modelo.py generar(), el prompt se procesa una única vez para
    # inicializar la caché, y cada paso siguiente SOLO reprocesa el último
    # token generado, reutilizando lo ya calculado del resto. El resultado
    # final es matemáticamente idéntico (verificado numéricamente) -- solo
    # cambia la velocidad, no lo que se genera.
    with torch.no_grad():
        logits, _, past_key_values = model(input_ids, use_cache=True)
        logits = logits[0, -1, :]

        for _ in range(256):
            if temp <= 1e-3:
                next_token = torch.argmax(logits, dim=-1, keepdim=True).unsqueeze(0)
            else:
                logits_escalados = logits / temp
                if top_k > 0:
                    v, _ = torch.topk(logits_escalados, min(top_k, logits_escalados.size(-1)))
                    logits_escalados[logits_escalados < v[[-1]]] = -float('Inf')

                probs = torch.softmax(logits_escalados, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)

            token_id = next_token.item()

            if token_id == IM_END_ID:
                break

            tokens_gen.append(token_id)

            texto_actual = enc.decode(tokens_gen)
            yield texto_actual

            # Mismo techo de contexto que antes (block_size): si la caché ya
            # llegó al límite, se para -- una ventana deslizante real
            # requeriría renumerar posiciones para RoPE, fuera del alcance
            # de esta mejora concreta.
            cached_len = past_key_values[0][0].size(2)
            if cached_len >= block_size:
                break

            # CLAVE: solo se pasa el token recién generado, no todo
            # input_ids -- esto es lo que hace que cada paso sea O(1).
            logits, _, past_key_values = model(next_token, past_key_values=past_key_values, use_cache=True)
            logits = logits[0, -1, :]

# ==============================================================================
# 4. LÓGICA DE CONTROL DEL CHATBOT Y DE LA INTERFAZ
# ==============================================================================
def user_turn(user_message, history):
    if not user_message.strip():
        return "", history
    if history is None:
        history = []

    nueva_historia = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": ""}
    ]
    return "", nueva_historia

def bot_turn(history, chat_id_activo, temp, top_k):
    if not history or len(history) < 1:
        yield history
        return

    user_message = extraer_texto_mensaje(history[-2]["content"]) if len(history) >= 2 else ""
    history_past = history[:-2] if len(history) >= 2 else []

    for parcial in responder_chat(user_message, history_past, temp, top_k, chat_id=chat_id_activo):
        history[-1]["content"] = parcial
        yield history

    # Se guarda UNA sola vez al terminar la generación completa (no en cada
    # token), igual que hacía la versión anterior — el cambio no está en
    # CUÁNTAS veces se guarda, sino en CÓMO: transacción atómica y solo
    # sobre este chat_id, no un volcado del archivo entero.
    guardar_historial(chat_id_activo, history)

# --- OPERACIONES DE GESTIÓN DE CHATS ---

def _etiqueta_documentos(chat_id):
    docs = listar_documentos_rag(chat_id)
    if not docs:
        return "📎 Sin documentos adjuntados en este chat."
    return "📎 Documentos adjuntados: " + ", ".join(docs)

def cambiar_chat(chat_id):
    return cargar_historial(chat_id), chat_id, _etiqueta_documentos(chat_id)

def crear_nuevo_chat():
    nombres_existentes = {nombre for _, nombre in listar_chats()}
    count = 1
    nuevo_nombre = f"Chat {count}"
    while nuevo_nombre in nombres_existentes:
        count += 1
        nuevo_nombre = f"Chat {count}"

    nuevo_id = crear_chat(nuevo_nombre)

    opciones = [(nombre, id_) for id_, nombre in listar_chats()]
    return [], gr.update(choices=opciones, value=nuevo_id), nuevo_id, "", _etiqueta_documentos(nuevo_id)

def subir_documento(archivo, chat_id_activo):
    if archivo is None:
        return "⚠️ Selecciona un archivo .txt o .pdf primero.", _etiqueta_documentos(chat_id_activo)
    ruta = archivo.name if hasattr(archivo, "name") else archivo
    resultado = ingerir_documento_rag(chat_id_activo, ruta)
    return resultado, _etiqueta_documentos(chat_id_activo)

def quitar_documentos(chat_id_activo):
    resultado = quitar_documentos_rag(chat_id_activo)
    return resultado, _etiqueta_documentos(chat_id_activo)

def renombrar_chat(nuevo_nombre, chat_id_actual):
    nuevo_nombre = nuevo_nombre.strip()
    if not nuevo_nombre:
        return gr.update(), chat_id_actual, ""

    ok = renombrar_chat_db(chat_id_actual, nuevo_nombre)
    if not ok:
        # ya existía otro chat con ese nombre: no se cambia nada
        return gr.update(), chat_id_actual, ""

    opciones = [(nombre, id_) for id_, nombre in listar_chats()]
    return gr.update(choices=opciones, value=chat_id_actual), chat_id_actual, ""

def eliminar_chat(chat_id_actual):
    eliminar_chat_db(chat_id_actual)

    opciones_raw = listar_chats()
    opciones = [(nombre, id_) for id_, nombre in opciones_raw]
    siguiente_id = opciones_raw[0][0]
    historial = cargar_historial(siguiente_id)

    return historial, gr.update(choices=opciones, value=siguiente_id), siguiente_id, "", _etiqueta_documentos(siguiente_id)

def cargar_estado_inicial():
    """
    CORREGIDO (bug reportado): el desplegable de chats solo se rellenaba UNA
    vez, con el estado de la base de datos en el instante en que arrancaba
    el script de Python (`chats_iniciales = listar_chats()` a nivel de
    módulo). Si reiniciabas el script pero dejabas la misma pestaña del
    navegador abierta, el frontend de Gradio no volvía a pedir esos datos
    por su cuenta — se quedaba con la foto inicial hasta que algún evento
    (como pulsar "Nuevo Chat") forzaba un gr.update() sobre el desplegable.

    demo.load() se dispara automáticamente cada vez que la página se carga
    O RECONECTA, así que ahora la UI siempre se resincroniza sola con lo
    que de verdad hay en historial_chats.db, sin depender de que el usuario
    dispare una acción primero.
    """
    chats = listar_chats()
    primer_id, _ = chats[0]
    historial = cargar_historial(primer_id)
    opciones = [(nombre, id_) for id_, nombre in chats]
    return historial, gr.update(choices=opciones, value=primer_id), primer_id, _etiqueta_documentos(primer_id)

# ==============================================================================
# 5. CONSTRUCCIÓN DE LA INTERFAZ GRÁFICA (Gradio UI)
# ==============================================================================
chats_iniciales = listar_chats()
primer_chat_id, primer_chat_nombre = chats_iniciales[0]
primer_chat_history = cargar_historial(primer_chat_id)
etiqueta_docs_inicial = _etiqueta_documentos(primer_chat_id)

with gr.Blocks(title="El Cid v3 - Chat Studio Pro", analytics_enabled=False) as demo:
    # CAMBIO: el estado activo ahora guarda el chat_id (entero, estable),
    # no el nombre del chat. El nombre puede cambiar (renombrar_chat), pero
    # el id nunca — así el chat activo no se "pierde" al renombrarlo.
    state_chat_activo = gr.State(primer_chat_id)

    gr.Markdown("# 💬 El Cid v3 (500M) - Chat Studio Pro")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📂 Gestor de Chats")
            btn_nuevo = gr.Button("➕ Nuevo Chat", variant="primary")

            # gr.Dropdown acepta choices como tuplas (etiqueta_visible, valor_real):
            # se muestra el nombre del chat, pero el valor que viaja por la UI
            # es el chat_id.
            selector_chats = gr.Dropdown(
                choices=[(nombre, id_) for id_, nombre in chats_iniciales],
                value=primer_chat_id,
                label="Conversaciones Guardadas",
                interactive=True
            )

            with gr.Accordion("✏️ Modificar Chat Actual", open=False):
                txt_nuevo_nombre = gr.Textbox(placeholder="Nuevo nombre...", label="Nuevo Nombre")
                btn_renombrar = gr.Button("✏️ Renombrar")
                btn_eliminar = gr.Button("🗑️ Eliminar Chat", variant="stop")

            gr.Markdown("---")
            gr.Markdown("### 📎 Documentos (RAG)")
            gr.Markdown(
                "Adjunta un `.txt`/`.pdf` a ESTE chat. El modelo buscará los "
                "fragmentos más relevantes del documento para responder tus "
                "preguntas. Recuerda: el modelo tiene una ventana de contexto "
                "pequeña (1024 tokens), así que con documentos adjuntados la "
                "memoria de conversación se acorta bastante."
            )
            lbl_documentos = gr.Markdown(etiqueta_docs_inicial)
            archivo_rag = gr.File(label="Subir documento", file_types=[".txt", ".pdf"])
            with gr.Row():
                btn_subir_doc = gr.Button("📎 Adjuntar al Chat")
                btn_quitar_docs = gr.Button("🗑️ Quitar Documentos", variant="secondary")
            out_estado_doc = gr.Markdown("")

            gr.Markdown("---")
            gr.Markdown("### 🎛️ Hiperparámetros")
            temp = gr.Slider(0.0, 1.5, value=0.2, label="Temperatura")
            top_k = gr.Slider(0, 100, value=40, step=1, label="Top-K")

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(value=primer_chat_history, height=550)
            with gr.Row():
                msg = gr.Textbox(placeholder="Escribe tu mensaje aquí...", label="Mensaje", scale=4)
                btn_enviar = gr.Button("Enviar", variant="primary", scale=1)

            with gr.Accordion("💾 Exportar a .txt", open=False):
                gr.Markdown(
                    "Guarda una respuesta (por ejemplo, código generado) o la "
                    "conversación completa como un archivo `.txt` descargable."
                )
                with gr.Row():
                    btn_guardar_ultima = gr.Button("💾 Guardar última respuesta")
                    btn_guardar_todo = gr.Button("💾 Guardar conversación completa")
                out_archivo_exportado = gr.File(label="Descargar")
                out_estado_exportado = gr.Markdown("")

    # --- EVENTOS ---
    btn_enviar.click(
        user_turn, [msg, chatbot], [msg, chatbot]
    ).then(
        bot_turn, [chatbot, state_chat_activo, temp, top_k], [chatbot]
    )

    msg.submit(
        user_turn, [msg, chatbot], [msg, chatbot]
    ).then(
        bot_turn, [chatbot, state_chat_activo, temp, top_k], [chatbot]
    )

    btn_guardar_ultima.click(
        guardar_ultima_respuesta_txt, inputs=[chatbot], outputs=[out_archivo_exportado, out_estado_exportado]
    )

    btn_guardar_todo.click(
        guardar_conversacion_completa_txt, inputs=[chatbot], outputs=[out_archivo_exportado, out_estado_exportado]
    )

    selector_chats.change(
        cambiar_chat, inputs=[selector_chats], outputs=[chatbot, state_chat_activo, lbl_documentos]
    )

    btn_nuevo.click(
        crear_nuevo_chat, outputs=[chatbot, selector_chats, state_chat_activo, txt_nuevo_nombre, lbl_documentos]
    )

    btn_renombrar.click(
        renombrar_chat, inputs=[txt_nuevo_nombre, state_chat_activo], outputs=[selector_chats, state_chat_activo, txt_nuevo_nombre]
    )

    btn_eliminar.click(
        eliminar_chat, inputs=[state_chat_activo], outputs=[chatbot, selector_chats, state_chat_activo, txt_nuevo_nombre, lbl_documentos]
    )

    btn_subir_doc.click(
        subir_documento, inputs=[archivo_rag, state_chat_activo], outputs=[out_estado_doc, lbl_documentos]
    )

    btn_quitar_docs.click(
        quitar_documentos, inputs=[state_chat_activo], outputs=[out_estado_doc, lbl_documentos]
    )

    # Se dispara en cada carga/reconexión de la página (incluida la primera),
    # no solo al arrancar el script -- ver comentario en cargar_estado_inicial().
    demo.load(
        cargar_estado_inicial, outputs=[chatbot, selector_chats, state_chat_activo, lbl_documentos]
    )

demo.queue().launch()
