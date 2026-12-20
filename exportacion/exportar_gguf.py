import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import gguf
from modelo import ElCidV3, CONFIG_DEFAULT, get_tokenizer, IM_START_ID, IM_END_ID, PAD_ID, cargar_pesos_checkpoint

# ==============================================================================
# ⚠️ AVISO IMPORTANTE ANTES DE USAR ESTE SCRIPT
# ==============================================================================
# Este exportador asume que tu checkpoint (`cerebro_el_cid_500M.pth`) fue
# entrenado con la versión de modelo.py que usa RoPE (Rotary Position
# Embeddings) en vez de la tabla de posiciones aprendida `wpe` de versiones
# anteriores. Si tu checkpoint es de ANTES de ese cambio, este export
# cargará (porque `strict` no se usa en el propio checkpoint local), pero
# el modelo no habrá visto RoPE durante el entrenamiento y la generación en
# llama.cpp será incoherente. Reentrena/adapta primero con la arquitectura
# nueva antes de exportar en serio.
#
# Además: no he podido validar este script contra la librería `gguf`
# instalada de verdad (no tengo torch ni gguf disponibles en el entorno
# donde escribo esto). La forma general del export es correcta según la
# documentación de llama.cpp, pero si tu versión de `gguf` (pip show gguf)
# expone nombres de métodos ligeramente distintos para el tokenizador,
# ajusta esa sección puntual — el resto (tensores y metadatos numéricos)
# usa la API estable de GGUFWriter y no debería cambiar.
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PTH = os.path.join(BASE_DIR, "cerebro_el_cid_500M.pth")
OUTPUT_GGUF = os.path.join(BASE_DIR, "el_cid_v3_500M_f16.gguf")

device = "cpu"


def exportar_a_gguf():
    if not os.path.exists(CHECKPOINT_PTH):
        print(f"❌ Error: No se encontró el archivo {CHECKPOINT_PTH}")
        return

    print("🧠 Cargando modelo PyTorch...")
    model = ElCidV3(CONFIG_DEFAULT)
    # strict=False: permite migrar checkpoints antiguos que aún tuvieran
    # `transformer.wpe.weight` (ya no existe en la arquitectura con RoPE).
    faltantes, inesperadas = model.load_state_dict(
        cargar_pesos_checkpoint(CHECKPOINT_PTH, device), strict=False
    )
    if inesperadas:
        print(f"⚠️ Claves ignoradas del checkpoint (no usadas por la arquitectura actual): {inesperadas}")
    if faltantes:
        print(f"⚠️ Claves de la arquitectura actual que NO estaban en el checkpoint: {faltantes}")
    model.eval()

    state_dict = model.state_dict()
    cfg = model.config
    n_layer = cfg['n_layer']
    n_embd = cfg['n_embd']
    n_head = cfg['n_head']
    head_size = n_embd // n_head

    writer = gguf.GGUFWriter(OUTPUT_GGUF, "llama")

    # --------------------------------------------------------------------
    # METADATOS DE ARQUITECTURA
    # --------------------------------------------------------------------
    writer.add_name("El Cid v3 500M")
    writer.add_description("LLM en Español con razonamiento nativo (RoPE)")
    writer.add_context_length(cfg['block_size'])
    writer.add_embedding_length(n_embd)
    writer.add_block_count(n_layer)
    writer.add_head_count(n_head)

    # CORREGIDO: antes faltaba por completo. La arquitectura "llama" en
    # GGUF requiere head_count_kv incluso si no usas Grouped Query
    # Attention (GQA); al ser atención estándar (una K/V por cada cabeza
    # de Q, sin compartir), head_count_kv debe ser igual a head_count.
    writer.add_head_count_kv(n_head)

    # CORREGIDO: antes faltaba. Sin esto llama.cpp no sabe con qué
    # dimensión ni con qué base de frecuencia aplicar RoPE, y sin RoPE
    # bien configurado el modelo genera texto sin sentido aunque los
    # pesos se hayan cargado "correctamente".
    writer.add_rope_dimension_count(head_size)
    writer.add_rope_freq_base(cfg.get('rope_theta', 10000.0))

    # CORREGIDO: antes faltaba. Debe coincidir con el eps real usado en
    # RMSNorm (modelo.py usa eps=1e-5 por defecto en todas las instancias).
    writer.add_layer_norm_rms_eps(1e-5)

    # CORREGIDO: antes se asumía feed_forward_length = 4*n_embd, pero
    # SwiGLU (modelo.py) usa hidden_dim = redondeo_a_64(4*n_embd*(2/3)),
    # NO 4*n_embd directamente. Aquí se lee la dimensión REAL del tensor
    # w1 de la primera capa en vez de recalcularla a mano, para no
    # arriesgarse a que la fórmula se desincronice si SwiGLU cambia.
    ffn_hidden_dim = state_dict["transformer.h.0.mlp.w1.weight"].shape[0]
    writer.add_feed_forward_length(ffn_hidden_dim)

    writer.add_vocab_size(cfg['vocab_size'])
    writer.add_tokenizer_model("gpt2")

    # --------------------------------------------------------------------
    # TENSORES
    # --------------------------------------------------------------------
    print("⚡ Convirtiendo y mapeando tensores a FP16...")

    # Embeddings de token y proyección de salida (weight tying: son el
    # mismo tensor en PyTorch, pero GGUF espera ambos nombres presentes).
    writer.add_tensor("token_embd.weight", state_dict["transformer.wte.weight"].detach().cpu().to(torch.float16).numpy())
    writer.add_tensor("output.weight", state_dict["lm_head.weight"].detach().cpu().to(torch.float16).numpy())
    writer.add_tensor("output_norm.weight", state_dict["transformer.ln_f.weight"].detach().cpu().to(torch.float16).numpy())
    # NOTA: ya NO se exporta "pos_embd.weight" — no existe `wpe` en esta
    # arquitectura; la posición la calcula llama.cpp con RoPE en tiempo real.

    for i in range(n_layer):
        prefijo_pt = f"transformer.h.{i}"
        prefijo_gguf = f"blk.{i}"

        writer.add_tensor(
            f"{prefijo_gguf}.attn_norm.weight",
            state_dict[f"{prefijo_pt}.ln_1.weight"].detach().cpu().to(torch.float16).numpy(),
        )
        writer.add_tensor(
            f"{prefijo_gguf}.ffn_norm.weight",
            state_dict[f"{prefijo_pt}.ln_2.weight"].detach().cpu().to(torch.float16).numpy(),
        )

        # CORREGIDO (bug principal de tensores): antes se exportaba
        # `c_attn.weight` completo como un único tensor "attn_qkv.weight",
        # pero la arquitectura "llama" de GGUF espera Q, K y V como TRES
        # tensores separados (attn_q, attn_k, attn_v). El propio forward()
        # de CausalSelfAttention en modelo.py ya divide esta matriz así:
        #   q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # es decir, las primeras n_embd filas del peso son Q, las
        # siguientes n_embd son K, y las últimas n_embd son V. Aquí se
        # replica exactamente ese mismo corte para exportarlas por separado.
        c_attn_w = state_dict[f"{prefijo_pt}.attn.c_attn.weight"]  # (3*n_embd, n_embd)
        wq, wk, wv = c_attn_w.split(n_embd, dim=0)

        writer.add_tensor(f"{prefijo_gguf}.attn_q.weight", wq.detach().cpu().to(torch.float16).numpy())
        writer.add_tensor(f"{prefijo_gguf}.attn_k.weight", wk.detach().cpu().to(torch.float16).numpy())
        writer.add_tensor(f"{prefijo_gguf}.attn_v.weight", wv.detach().cpu().to(torch.float16).numpy())

        writer.add_tensor(
            f"{prefijo_gguf}.attn_output.weight",
            state_dict[f"{prefijo_pt}.attn.c_proj.weight"].detach().cpu().to(torch.float16).numpy(),
        )

        # CORREGIDO (bug de nombres invertidos): el script original mapeaba
        #   w1 -> ffn_gate  (correcto)
        #   w2 -> ffn_down  (INCORRECTO)
        #   w3 -> ffn_up    (INCORRECTO)
        # Pero el forward real de SwiGLU es:
        #   w3( silu(w1(x)) * w2(x) )
        # así que w1 = gate (pasa por SiLU), w2 = up (rama de valor sin
        # activar), y w3 = down (proyección final de vuelta a n_embd).
        # Con el mapeo anterior, llama.cpp habría cargado los pesos de
        # "up" y "down" en el orden equivocado durante toda la MLP.
        writer.add_tensor(
            f"{prefijo_gguf}.ffn_gate.weight",
            state_dict[f"{prefijo_pt}.mlp.w1.weight"].detach().cpu().to(torch.float16).numpy(),
        )
        writer.add_tensor(
            f"{prefijo_gguf}.ffn_up.weight",
            state_dict[f"{prefijo_pt}.mlp.w2.weight"].detach().cpu().to(torch.float16).numpy(),
        )
        writer.add_tensor(
            f"{prefijo_gguf}.ffn_down.weight",
            state_dict[f"{prefijo_pt}.mlp.w3.weight"].detach().cpu().to(torch.float16).numpy(),
        )

    # --------------------------------------------------------------------
    # VOCABULARIO (CORREGIDO: antes no se exportaba en absoluto)
    # --------------------------------------------------------------------
    # Sin esto, llama.cpp no tiene forma de tokenizar texto de entrada ni
    # de decodificar los ids que genera el modelo — el .gguf anterior era
    # inutilizable aunque los tensores hubieran estado bien, porque no
    # traía consigo ningún tokenizador.
    print("🔤 Exportando vocabulario BPE y tokens especiales...")
    _exportar_vocabulario(writer)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"✅ ¡Exportación completada! Archivo generado: {OUTPUT_GGUF}")


def _exportar_vocabulario(writer):
    """
    Reconstruye la lista de tokens en orden de id (0..vocab_size-1) a partir
    del tokenizador BPE de tiktoken (get_tokenizer(), definido en modelo.py)
    y se la pasa al GGUFWriter junto con los ids de los tokens especiales.

    NOTA DE VERIFICACIÓN: los nombres exactos de estos métodos (add_token_list,
    add_token_types, add_bos_token_id, etc.) corresponden a la API pública de
    gguf-py documentada por llama.cpp, pero no he podido importar `gguf` en
    este entorno para confirmarlos contra tu versión instalada exacta. Antes
    de dar por bueno el .gguf resultante, verifica con:
        python3 -c "import gguf; print([m for m in dir(gguf.GGUFWriter) if 'token' in m])"
    y ajusta los nombres si tu versión de gguf-py difiere.
    """
    enc = get_tokenizer()

    # tiktoken guarda el vocabulario BPE como {bytes_del_token: id}. Hay que
    # invertirlo y ordenarlo por id para obtener la lista posicional que
    # espera GGUF (el token en la posición N debe tener id == N).
    id_a_bytes = {v: k for k, v in enc._mergeable_ranks.items()}
    for token_especial, id_especial in enc._special_tokens.items():
        id_a_bytes[id_especial] = token_especial.encode("utf-8")

    vocab_size = CONFIG_DEFAULT['vocab_size']
    tokens = []
    token_types = []  # 1 = normal, 3 = control/especial (convención GGUF)

    for token_id in range(vocab_size):
        if token_id in id_a_bytes:
            raw = id_a_bytes[token_id]
            # decode con errors="replace" porque un token BPE individual
            # puede ser una secuencia de bytes que no forma un carácter
            # UTF-8 válido por sí sola (es normal en BPE a nivel de byte).
            texto = raw.decode("utf-8", errors="replace")
            tokens.append(texto)
            token_types.append(3 if token_id in (IM_START_ID, IM_END_ID, PAD_ID) else 1)
        else:
            # No debería ocurrir si vocab_size coincide con el tokenizador,
            # pero se deja un relleno seguro para no romper el export.
            tokens.append(f"<unused_{token_id}>")
            token_types.append(1)

    writer.add_token_list(tokens)
    writer.add_token_types(token_types)

    # --------------------------------------------------------------------
    # MERGES DE BPE
    # --------------------------------------------------------------------
    # tiktoken NO expone las reglas de fusión (merges) como pares de texto
    # explícitos "izquierda derecha" — solo guarda un ranking interno de
    # bytes (mergeable_ranks) que usa su propio motor en Rust para tokenizar.
    # llama.cpp, en cambio, reimplementa el algoritmo BPE por su cuenta y
    # SÍ necesita la lista de merges explícita para reconstruir el mismo
    # comportamiento de tokenización con texto nuevo (no solo decodificar
    # ids ya conocidos). Reconstruir esos merges exactos a partir del
    # ranking de tiktoken no es trivial ni está garantizado que coincida
    # al 100%.
    #
    # Como el vocabulario base es literalmente el de GPT-2 (tiktoken
    # "gpt2"), la solución práctica es usar el archivo `merges.txt`
    # estándar de GPT-2 (el mismo que trae cualquier checkpoint de GPT-2
    # en HuggingFace) y colocarlo junto a este script como
    # "gpt2_merges.txt". Si no lo encuentra, este script exporta el
    # vocabulario SIN merges y te avisa con claridad: el .gguf resultante
    # podrá cargar, pero la tokenización de texto nuevo en llama.cpp no
    # será fiable (solo funcionaría bien con secuencias que casualmente
    # coincidan con tokens completos de un solo paso).
    ruta_merges = os.path.join(BASE_DIR, "gpt2_merges.txt")
    if os.path.exists(ruta_merges):
        with open(ruta_merges, "r", encoding="utf-8") as f:
            lineas = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        try:
            writer.add_token_merges(lineas)
            print(f"   ✅ {len(lineas)} reglas de fusión BPE cargadas desde gpt2_merges.txt.")
        except AttributeError:
            print("   ⚠️ Tu versión de gguf-py no tiene 'add_token_merges'. Revisa la API de tu GGUFWriter instalado.")
    else:
        print(
            "   ⚠️ No se encontró 'gpt2_merges.txt' junto a este script. Se exporta el "
            "vocabulario SIN reglas de fusión BPE. Descarga el merges.txt estándar de "
            "GPT-2 (por ejemplo desde el tokenizer de GPT-2 en HuggingFace) y colócalo "
            "como 'gpt2_merges.txt' en esta carpeta para una tokenización fiable en llama.cpp."
        )

    writer.add_bos_token_id(IM_START_ID)
    writer.add_eos_token_id(IM_END_ID)
    writer.add_pad_token_id(PAD_ID)


if __name__ == "__main__":
    exportar_a_gguf()
