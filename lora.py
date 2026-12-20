"""
lora.py

Implementación de LoRA (Low-Rank Adaptation, Hu et al. 2021) para El Cid v3.

Idea central: en vez de entrenar los 530M de parámetros del modelo (lo que
hemos hecho hasta ahora), se congelan TODOS los pesos originales y se añaden,
en paralelo a capas concretas, dos matrices pequeñas (A y B) que sí se
entrenan. La salida de una capa adaptada es:

    salida = capa_original_congelada(x) + (B @ A @ x) * (alpha / r)

Con r (el "rango") típicamente entre 8 y 16, el número de parámetros
entrenables cae a menos del 1% del modelo completo -- en la práctica,
unos pocos cientos de miles de parámetros en vez de 530 millones.

Por qué esto puede ayudar frente al ajuste fino completo que hemos usado
hasta ahora: al no poder tocar los pesos originales, LoRA no puede sufrir
"catastrophic forgetting" de la misma forma -- no hay manera de que un
bloque de datos muy concentrado (como nuestro lote 3 de identidad) sobrescriba
comportamiento aprendido en otra parte del modelo, porque ese comportamiento
vive en pesos que ni siquiera se tocan.

Detalle importante de inicialización: B se inicializa a CERO a propósito.
Esto hace que, al arrancar el entrenamiento (antes de dar ni un solo paso),
el adaptador no aporte nada (B @ A = 0 exactamente), así que el modelo con
LoRA recién añadido se comporta EXACTAMENTE igual que el modelo original sin
LoRA -- verificable con un test de humo antes de entrenar nada.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Envuelve una capa nn.Linear ya existente (y la congela) añadiendo un
    adaptador de bajo rango entrenable en paralelo.
    """
    def __init__(self, capa_original, r=8, alpha=16, dropout=0.0):
        super().__init__()
        if not isinstance(capa_original, nn.Linear):
            raise TypeError(f"LoRALinear solo envuelve nn.Linear, se recibió {type(capa_original)}")

        self.capa_original = capa_original
        for p in self.capa_original.parameters():
            p.requires_grad = False

        in_features = capa_original.in_features
        out_features = capa_original.out_features

        self.r = r
        self.alpha = alpha
        self.escala = alpha / r

        # A con inicialización estándar de Kaiming (igual que nn.Linear por
        # dentro), B a cero -- ver docstring del módulo sobre por qué importa.
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        salida_original = self.capa_original(x)
        salida_lora = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return salida_original + salida_lora * self.escala

    def extra_repr(self):
        return f"r={self.r}, alpha={self.alpha}, in={self.capa_original.in_features}, out={self.capa_original.out_features}"


def aplicar_lora(modelo, r=8, alpha=16, dropout=0.0, nombres_capas=("c_attn", "c_proj")):
    """
    Recorre el modelo y sustituye, IN-PLACE, cada nn.Linear cuyo nombre de
    atributo coincida con alguno de 'nombres_capas' por un LoRALinear que la
    envuelve. Por defecto actúa sobre las proyecciones de atención
    (c_attn, c_proj de CausalSelfAttention en modelo.py) -- el objetivo más
    habitual y el que mejor relación coste/beneficio suele dar en la
    práctica, según la literatura de LoRA.

    Devuelve el número de capas envueltas, para poder confirmar que de
    verdad se aplicó algo (0 envueltas sería casi con toda seguridad un
    error de nombres_capas mal escritos).
    """
    n_envueltas = 0
    for modulo in modelo.modules():
        for nombre_attr in nombres_capas:
            capa = getattr(modulo, nombre_attr, None)
            if isinstance(capa, nn.Linear):
                setattr(modulo, nombre_attr, LoRALinear(capa, r=r, alpha=alpha, dropout=dropout))
                n_envueltas += 1
    return n_envueltas


def congelar_todo_menos_lora(modelo):
    """
    Congela explícitamente cualquier parámetro que NO sea de un adaptador
    LoRA (lora_A / lora_B). aplicar_lora() ya congela la capa que envuelve
    en el momento de envolverla, pero esta función es una red de seguridad
    adicional -- por si el modelo tiene algún otro parámetro entrenable
    fuera de las capas envueltas (embeddings, normalizaciones, etc.) que
    también se quiera dejar fijo durante el ajuste fino LoRA.
    """
    n_entrenables = 0
    n_congelados = 0
    for nombre, p in modelo.named_parameters():
        if "lora_A" in nombre or "lora_B" in nombre:
            p.requires_grad = True
            n_entrenables += 1
        else:
            p.requires_grad = False
            n_congelados += 1
    return n_entrenables, n_congelados


def contar_parametros_entrenables(modelo):
    """ Devuelve (entrenables, total) -- útil para confirmar que LoRA de verdad redujo los parámetros a entrenar. """
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    total = sum(p.numel() for p in modelo.parameters())
    return entrenables, total


def guardar_adaptador_lora(modelo, ruta):
    """
    Guarda SOLO los pesos del adaptador LoRA (lora_A y lora_B de cada capa
    envuelta), no el modelo completo -- de ahí que el archivo resultante
    pese unos pocos MB en vez de los 5,7GB de un checkpoint completo.
    """
    estado_lora = {
        nombre: p.detach().cpu()
        for nombre, p in modelo.named_parameters()
        if "lora_A" in nombre or "lora_B" in nombre
    }
    torch.save(estado_lora, ruta)
    return len(estado_lora)


def cargar_adaptador_lora(modelo, ruta, device="cpu"):
    """
    Carga un adaptador LoRA guardado con guardar_adaptador_lora() en un
    modelo que YA tiene aplicar_lora() ejecutado (mismos r/alpha/capas con
    los que se guardó, o al menos formas compatibles). Usa strict=False
    porque el estado guardado no incluye los pesos base del modelo, solo
    los del adaptador.
    """
    estado_lora = torch.load(ruta, map_location=device)
    faltantes, inesperadas = modelo.load_state_dict(estado_lora, strict=False)
    # Con strict=False, 'faltantes' incluirá TODOS los pesos base del modelo
    # (esperado, ya que el adaptador no los contiene) -- lo relevante aquí es
    # que 'inesperadas' esté vacío, es decir, que no haya nada en el archivo
    # que el modelo actual no supiera dónde colocar.
    if inesperadas:
        raise RuntimeError(f"El adaptador contiene claves que el modelo actual no reconoce: {inesperadas}")
    return estado_lora
