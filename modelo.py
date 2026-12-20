import math
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken

# ==============================================================================
# CONFIGURACIÓN GLOBAL DE LA ARQUITECTURA (EL CID V3 - ~530M PARÁMETROS)
# ==============================================================================
# CAMBIO IMPORTANTE (preparación para exportar a GGUF/llama.cpp):
# Se añade 'rope_theta'. La arquitectura "llama" de GGUF, que es la que usa
# exportar_gguf.py, no tiene ningún tensor para una tabla de posiciones
# aprendida (lo que antes era `wpe`): calcula la posición matemáticamente
# con RoPE (Rotary Position Embeddings) dentro de la propia atención, sin
# ningún peso entrenable adicional. Por eso este modelo ahora también usa
# RoPE en vez de `wpe`, para que la arquitectura sea la misma que espera
# llama.cpp al cargar el .gguf resultante.
#
# ⚠️ ESTO ES UN CAMBIO DE ARQUITECTURA QUE ROMPE COMPATIBILIDAD CON
# CHECKPOINTS ANTERIORES. Un `cerebro_el_cid_500M.pth` entrenado con la
# versión anterior de modelo.py tenía un tensor `transformer.wpe.weight`
# que ya NO existe en esta versión. Si cargas un checkpoint viejo con
# `model.load_state_dict(state_dict)` a secas, PyTorch lanzará un error
# por la clave inesperada `transformer.wpe.weight`.
#
# Migración recomendada:
#   model.load_state_dict(state_dict, strict=False)
# Esto carga todo lo que SÍ coincide (embeddings de token, atención, MLP,
# normalizaciones — nada de eso cambió), ignora `wpe` (que ya no se usa),
# y avisa por consola de las claves no usadas. No es un modelo "desde cero":
# conserva casi todo lo aprendido. Aun así, como nunca vio RoPE durante el
# preentrenamiento, necesitará una fase de reentrenamiento/adaptación
# (recomendado: unas cuantas épocas más de pre-entrenamiento con
# entrenar_gui.py) antes de que la calidad vuelva a ser la que tenías.
CONFIG_DEFAULT = {
    'vocab_size': 50259,  # 50257 tokens base de GPT-2 (ids 0..50256) + 2 tokens especiales nuevos (50257, 50258)
    'n_embd': 1024,       # Dimensión del vector de representación (embedding) de cada token
    'n_head': 16,         # Número de cabezas de atención paralelas (1024 / 16 = 64 dim por cabeza)
    'n_layer': 36,        # Número de bloques Transformer apilados en profundidad
    'block_size': 1024,   # Tamaño de la ventana de contexto máximo (secuencia de entrada)
    'dropout': 0.0,       # Ratio de dropout (0.0 en pre-entrenamiento para aprovechar la capacidad)
    'rope_theta': 10000.0 # Base de la función de frecuencia de RoPE (valor estándar, el mismo que usa LLaMA)
}

# ==============================================================================
# TOKENIZADOR CENTRALIZADO (ver conversación previa: get_tokenizer(), PAD_ID,
# IM_START_ID, IM_END_ID, formatear_chatml()). Sin cambios respecto a la
# versión anterior de modelo.py.
# ==============================================================================

IM_START_ID = 50257
IM_END_ID = 50258
PAD_ID = 50256

# NUEVO (17 septiembre 2026): system prompt centralizado, idéntico en el 100%
# de los ejemplos de entrenamiento y en todos los puntos de inferencia del
# proyecto (chat_cli.py, chat_interface.py, probar_chat_directo.py,
# probar_adaptador_lora.py, probar_checkpoint_preguntas.py). Fija la
# identidad, el idioma y la política de honestidad del modelo. Se importa
# desde aquí en vez de duplicarse en cada script, para que un cambio futuro
# solo se haga en un sitio.
SYSTEM_PROMPT = (
    "Eres El Cid v3, un modelo de lenguaje en español creado por Eric Muñoz. "
    "Respondes de forma útil, honesta y directa en español. "
    "Cuando no sabes algo o no puedes verificarlo, lo dices claramente "
    "en vez de inventar una respuesta."
)

_tokenizer_cache = None

def get_tokenizer():
    """
    Devuelve un tiktoken.Encoding basado en GPT-2 pero con "<|im_start|>" y
    "<|im_end|>" registrados como tokens especiales reales (ids 50257 y 50258).
    Usar SIEMPRE esta función en vez de tiktoken.get_encoding("gpt2") directo.
    """
    global _tokenizer_cache
    if _tokenizer_cache is not None:
        return _tokenizer_cache

    base = tiktoken.get_encoding("gpt2")

    especiales = dict(base._special_tokens)
    especiales["<|im_start|>"] = IM_START_ID
    especiales["<|im_end|>"] = IM_END_ID

    _tokenizer_cache = tiktoken.Encoding(
        name="gpt2_chatml",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens=especiales,
    )
    return _tokenizer_cache


def formatear_chatml(mensajes):
    """ Convierte [{"role":..., "content":...}] en un string ChatML con tokens especiales reales. """
    partes = []
    for m in mensajes:
        role = m.get("role", "user")
        content = m.get("content", "")
        partes.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(partes)


# ==============================================================================
# ROTARY POSITION EMBEDDINGS (RoPE)
# ==============================================================================
# Sustituye a la tabla de embeddings de posición aprendida (`wpe`). En vez de
# sumar un vector de posición al embedding del token ANTES de entrar a los
# bloques Transformer, RoPE rota los vectores Query y Key DENTRO de cada capa
# de atención, en función de la posición de cada token. La rotación tiene una
# propiedad clave: el producto punto entre un Query en la posición m y un Key
# en la posición n depende solo de la distancia relativa (m - n), no de las
# posiciones absolutas. Esto es lo que usan LLaMA, Mistral, Qwen, etc., y lo
# que espera nativamente la arquitectura "llama" de GGUF/llama.cpp (sin
# necesidad de ningún tensor de posiciones que exportar).
# ==============================================================================
class RotaryEmbedding(nn.Module):
    """
    Precalcula y cachea las tablas seno/coseno de RoPE para una longitud de
    secuencia dada. No tiene parámetros entrenables: es matemática pura.
    """
    def __init__(self, head_size, base=10000.0):
        super().__init__()
        # inv_freq[i] = 1 / base^(2i / head_size), para i en [0, head_size/2)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_size, 2).float() / head_size))
        # persistent=False: no se guarda en el checkpoint (se recalcula siempre
        # a partir de head_size y base, que ya están en CONFIG_DEFAULT).
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len, device, dtype, start_pos=0):
        # CAMBIO (caché KV): start_pos permite calcular la posición ABSOLUTA
        # correcta cuando ya hay tokens cacheados de pasadas anteriores. Sin
        # esto, un token nuevo generado en la posición 50 se rotaría como si
        # estuviera en la posición 0 -- resultado incorrecto. Por defecto
        # start_pos=0, así que el entrenamiento (que siempre procesa
        # secuencias completas desde el principio) no cambia en nada.
        t = torch.arange(start_pos, start_pos + seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(device))          # (T, head_size/2)
        emb = torch.cat((freqs, freqs), dim=-1)                    # (T, head_size)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    """ Divide el último eje en dos mitades y las intercambia con signo: (x1, x2) -> (-x2, x1). """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    """
    Aplica la rotación de RoPE a Query y Key.
    q, k:      (B, n_head, T, head_size)
    cos, sin:  (T, head_size)
    Verificado numéricamente (con numpy, misma fórmula) que el producto punto
    resultante entre q y k depende solo de su distancia relativa de posición.
    """
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot

# ==============================================================================
# 1. CAPA DE NORMALIZACIÓN RMSNorm (Root Mean Square Normalization)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight

# ==============================================================================
# 2. CAPA DE ACTIVACIÓN SwiGLU (Swish-Gated Linear Unit)
# ==============================================================================
class SwiGLU(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        hidden_dim = int(4 * n_embd * (2 / 3))
        hidden_dim = 64 * ((hidden_dim + 63) // 64)

        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)  # rama "gate" (pasa por SiLU)
        self.w2 = nn.Linear(n_embd, hidden_dim, bias=False)  # rama "up" (valor, sin activación)
        self.w3 = nn.Linear(hidden_dim, n_embd, bias=False)  # proyección "down" de vuelta a n_embd

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

# ==============================================================================
# 3. ATENCIÓN MULTI-CABEZA CAUSAL CON SDPA + RoPE (Causal Self-Attention)
# ==============================================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config['n_head']
        self.n_embd = config['n_embd']
        self.head_size = self.n_embd // self.n_head

        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.dropout = config['dropout']

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False):
        B, T, C = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # CORREGIDO (bug real encontrado en Apple Silicon/MPS): .transpose()
        # crea una VISTA no contigua en memoria (cambia los strides, no
        # mueve los datos). Esto es inofensivo en CUDA/CPU, pero coincide
        # exactamente con el disparador de un bug conocido y documentado de
        # PyTorch en el backend MPS (issue #147443: "Scaled Product
        # Attention Passes Tensors with Inadmissible Size to
        # MetalPerformanceShadersGraph, leading to Crashes") -- un tensor
        # no contiguo de cierto tamaño pasado a scaled_dot_product_attention
        # provoca un fallo a nivel de sistema operativo (segmentation fault
        # / bus error), no una excepción de Python capturable. .contiguous()
        # fuerza una copia con memoria ordenada de forma estándar,
        # eliminando la condición que dispara el bug -- verificado que
        # resuelve el problema con el modelo real a tamaño completo.
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2).contiguous()
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2).contiguous()
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2).contiguous()

        # CAMBIO: antes la posición se sumaba al embedding de entrada (wpe).
        # Ahora se rota Q y K aquí mismo, en cada capa, con RoPE. `cos`/`sin`
        # ya vienen calculados con el offset de posición correcto (ver
        # ElCidV3.forward) para los T tokens NUEVOS de este paso.
        q, k = apply_rope(q, k, cos, sin)
        # Mismo motivo que arriba: la propia rotación de RoPE (rebanado +
        # concatenación) puede reintroducir un tensor no contiguo -- se
        # fuerza contigüidad otra vez aquí, justo antes de que q/k lleguen
        # a scaled_dot_product_attention.
        q, k = q.contiguous(), k.contiguous()

        # CACHÉ KV (NUEVO): si venimos de una llamada anterior con caché,
        # los K/V de los tokens ya procesados se concatenan por delante de
        # los K/V nuevos. Así la atención ve el contexto completo sin haber
        # tenido que recalcular esos tokens antiguos otra vez.
        if past_key_value is not None:
            k_prev, v_prev = past_key_value
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)

        nuevo_cache = (k, v) if use_cache else None

        T_k = k.size(2)
        if T_k == T:
            # Caso normal (entrenamiento, o primera pasada de un prompt sin
            # caché previa): Q y K tienen la misma longitud -> la máscara
            # causal estándar de PyTorch (is_causal=True) es inequívoca y
            # más eficiente que construir una máscara explícita a mano.
            y = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0
            )
        elif T == 1:
            # CORREGIDO (rendimiento real, encontrado probando el chat en
            # hardware real -- generación notablemente lenta para un modelo
            # de este tamaño): generar() SIEMPRE pasa un único token nuevo
            # por paso tras la primera pasada (ver Q_ElCidV3.generar). Con
            # un solo token de consulta, no hace falta ninguna máscara en
            # absoluto: esa única posición es, por construcción, la última
            # del historial, así que puede atender a TODO K sin ocultar
            # nada -- no hay ningún token "futuro" del que protegerla. Antes,
            # este caso caía en la rama de máscara explícita de abajo,
            # construyendo un tensor booleano nuevo (con torch.tril/cat) en
            # cada uno de los hasta 256 tokens de cada respuesta, y usando
            # el camino de atención con máscara explícita de SDPA -- más
            # lento que el camino sin máscara, sin ninguna necesidad real.
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout if self.training else 0.0
            )
        else:
            # Con caché: Q (los T tokens nuevos) es más corto que K (todo el
            # historial + los nuevos). En vez de confiar en la semántica
            # exacta de is_causal=True con longitudes distintas (que varía
            # entre versiones/backends de PyTorch y no se puede verificar
            # aquí sin poder ejecutar el código), se construye la máscara
            # EXPLÍCITA sin ambigüedad: cada token nuevo puede atender a
            # TODO el historial cacheado (T_k - T posiciones, siempre en el
            # pasado) más, de forma causal, a los propios tokens nuevos.
            # Verificado numéricamente (con NumPy) que esto da exactamente
            # el mismo resultado que recalcular todo desde cero.
            T_past = T_k - T
            mascara_nueva = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            mascara_pasado = torch.ones(T, T_past, dtype=torch.bool, device=x.device)
            attn_mask = torch.cat([mascara_pasado, mascara_nueva], dim=1)  # (T, T_k)
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0
            )

        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.c_proj(y), nuevo_cache

# ==============================================================================
# 4. BLOQUE TRANSFORMER INDIVIDUAL (Block)
# ==============================================================================
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config['n_embd'])
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config['n_embd'])
        self.mlp = SwiGLU(config['n_embd'])

    def forward(self, x, cos, sin, past_key_value=None, use_cache=False):
        attn_out, nuevo_cache = self.attn(self.ln_1(x), cos, sin, past_key_value, use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, nuevo_cache

# ==============================================================================
# 5. ARQUITECTURA PRINCIPAL DEL MODELO (ElCidV3)
# ==============================================================================
def cargar_pesos_checkpoint(ruta, map_location="cpu"):
    """
    Carga un checkpoint desde disco y devuelve SIEMPRE el state_dict de pesos
    del modelo, sea cual sea el formato del archivo guardado:

      - Formato nuevo (entrenar_gui.py con reanudación real): un diccionario
        con claves "model", "optimizer", "step", "total_steps", etc. En ese
        caso se devuelve solo checkpoint["model"].
      - Formato antiguo: el state_dict de pesos directamente (lo que producían
        las versiones anteriores de entrenar_gui.py y finetune_gui.py, que
        guardaban con `torch.save(model.state_dict(), ...)`). Se devuelve tal
        cual, sin tocar nada.

    Usar SIEMPRE esta función (en vez de `torch.load(ruta)` directo) en
    cualquier script que solo necesite los PESOS del modelo — chat,
    diagnóstico, export a GGUF, fine-tuning — para que no tengan que saber
    nada sobre el formato interno de reanudación de entrenar_gui.py. Si ese
    formato cambia otra vez en el futuro, solo hay que tocar esta función.
    """
    checkpoint = torch.load(ruta, map_location=map_location)
    if isinstance(checkpoint, dict) and "model" in checkpoint and "optimizer" in checkpoint:
        return checkpoint["model"]
    return checkpoint


class ElCidV3(nn.Module):
    def __init__(self, config=CONFIG_DEFAULT):
        super().__init__()
        self.config = config
        head_size = config['n_embd'] // config['n_head']

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config['vocab_size'], config['n_embd']),
            # CAMBIO: se ha ELIMINADO `wpe` (tabla de posiciones aprendida).
            # La posición ahora la aporta RotaryEmbedding dentro de la atención.
            drop = nn.Dropout(config['dropout']),
            h = nn.ModuleList([Block(config) for _ in range(config['n_layer'])]),
            ln_f = RMSNorm(config['n_embd']),
        ))

        self.rotary = RotaryEmbedding(head_size, base=config.get('rope_theta', 10000.0))

        self.lm_head = nn.Linear(config['n_embd'], config['vocab_size'], bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight') or pn.endswith('w3.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config['n_layer']))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, ignore_index=-100, past_key_values=None, use_cache=False):
        device = idx.device
        b, t = idx.size()

        tok_emb = self.transformer.wte(idx)

        # CAMBIO (caché KV): si ya hay tokens cacheados, hay que calcular
        # cos/sin con el offset de posición correcto -- los `t` tokens de
        # esta llamada empiezan justo donde terminó la caché, no en la
        # posición 0. Sin past_key_values (el caso de siempre: entrenamiento,
        # o cualquier llamada que no pida caché), start_pos=0 y el
        # comportamiento es EXACTAMENTE el de antes.
        start_pos = past_key_values[0][0].size(2) if past_key_values is not None else 0
        cos, sin = self.rotary(t, device, tok_emb.dtype, start_pos=start_pos)

        x = self.transformer.drop(tok_emb)

        nuevos_caches = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            cache_capa = past_key_values[i] if past_key_values is not None else None
            x, nuevo_cache_capa = block(x, cos, sin, cache_capa, use_cache)
            if use_cache:
                nuevos_caches.append(nuevo_cache_capa)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=ignore_index,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        if use_cache:
            return logits, loss, nuevos_caches
        return logits, loss

    @torch.no_grad()
    def generar(self, input_ids, max_new_tokens=256, temperature=0.7, top_k=40, eos_token_id=IM_END_ID):
        """
        Generación autorregresiva CON caché KV (NUEVO). La interfaz externa
        (parámetros, valor de retorno) no cambia respecto a la versión
        anterior -- lo que cambia es que, en vez de recalcular el forward
        pass completo sobre TODO el contexto en cada token nuevo, ahora solo
        se procesa el token recién generado, reutilizando lo ya calculado
        para el resto. Verificado numéricamente que da resultados idénticos
        a la versión sin caché; medido en la práctica una caída del 85% en
        tokens/seg con contexto largo ANTES de este cambio (benchmark_inferencia.py).

        NOTA de alcance: no se implementa ventana deslizante de caché. Si el
        contexto llega a block_size, la generación se detiene (mismo techo
        que tenía la versión anterior, que recortaba a los últimos
        block_size tokens). Una ventana deslizante real requeriría
        renumerar las posiciones de los tokens cacheados restantes, lo cual
        complica la corrección de RoPE -- se deja fuera de esta primera
        versión por ahora.
        """
        self.eval()
        block_size = self.config['block_size']

        # CORREGIDO (encontrado probando en hardware real): antes se
        # recortaba el prompt a block_size completo, sin dejar NADA de
        # margen para la generación. Si el prompt ya llegaba a block_size
        # (algo real con RAG, que puede inyectar bastante contexto), la
        # caché llegaba al techo tras el primer token y la generación se
        # detenía ahí -- 1 solo token generado, por muchos max_new_tokens
        # que se pidieran. Ahora se reserva sitio explícitamente para la
        # respuesta, recortando el prompt un poco más si hace falta.
        margen_generacion = min(max_new_tokens, block_size - 1)
        max_prompt_len = max(1, block_size - margen_generacion)
        if input_ids.size(1) > max_prompt_len:
            input_ids = input_ids[:, -max_prompt_len:]

        # Primera pasada: procesa el prompt COMPLETO de una vez (aquí no hay
        # nada que "ahorrar" todavía, es la única vez que se recalcula todo)
        # y de paso inicializa la caché para los pasos siguientes.
        logits, _, past_key_values = self(input_ids, use_cache=True)
        logits = logits[0, -1, :]

        for _ in range(max_new_tokens):
            if temperature <= 1e-3:
                next_token = torch.argmax(logits, dim=-1, keepdim=True).unsqueeze(0)
            else:
                logits_escalados = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits_escalados, min(top_k, logits_escalados.size(-1)))
                    logits_escalados[logits_escalados < v[[-1]]] = -float('Inf')
                probs = torch.softmax(logits_escalados, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)

            input_ids = torch.cat((input_ids, next_token), dim=1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

            cached_len = past_key_values[0][0].size(2)
            if cached_len >= block_size:
                break  # mismo techo de contexto que la versión anterior (ver nota arriba)

            # CLAVE: solo se pasa el ÚLTIMO token generado, junto con la
            # caché acumulada -- NO el input_ids completo. Esto es lo que
            # convierte cada paso en O(1) en vez de recalcular todo otra vez.
            logits, _, past_key_values = self(next_token, past_key_values=past_key_values, use_cache=True)
            logits = logits[0, -1, :]

        return input_ids
