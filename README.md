# El Cid v3

Un modelo de lenguaje en español (~530M parámetros) **entrenado desde cero** — no ajustado sobre un modelo ya existente — con arquitectura Transformer moderna (RoPE, SwiGLU, RMSNorm), un corpus bilingüe propio de +13.000 millones de tokens, y un pipeline completo de herramientas para preparar datos, entrenar, ajustar y usar el modelo.

Este repositorio es **la caja de herramientas, no un modelo listo para descargar**. La idea es que cualquiera pueda clonarlo y entrenar su propio modelo, con su propio corpus y su propio hardware — no distribuir aquí los pesos ya entrenados (los checkpoints `.pth` pesan varios GB y no viajan en este repo; los genera tu propia ejecución de las herramientas de entrenamiento).

## Por qué existe esto

Cada pieza del proyecto — tokenizador, arquitectura, entrenamiento, dataset, ajuste fino — está documentada y pensada para ser reproducible por alguien que parte de cero, con hardware de consumo (una Mac o una GPU alquilada), no con un clúster. Si quieres entender cómo funciona un LLM por dentro construyendo uno real, en vez de solo leyendo sobre ello, este proyecto es para ti.

## Arquitectura, en una tabla

| Componente | Elección | Por qué |
|---|---|---|
| Posiciones | RoPE (Rotary Position Embeddings) | Sin tabla de posiciones aprendida; compatible nativamente con GGUF/llama.cpp |
| Activación | SwiGLU | Estándar en LLaMA/Mistral; mejor rendimiento que ReLU/GELU a igual coste |
| Normalización | RMSNorm | Más barata computacionalmente que LayerNorm, mismo efecto estabilizador |
| Tokenizador | GPT-2 BPE + 2 tokens especiales | `<|im_start|>` y `<|im_end|>` para formato de conversación ChatML |
| Tamaño | ~530M parámetros, 36 capas, 1024 dim | Punto de equilibrio entre capacidad y coste de entrenamiento en hardware de consumo |

## Instalación

```bash
pip install torch numpy tiktoken pypdf gradio pandas requests matplotlib --break-system-packages

# Opcional, para generar datos con IA local:
# instala Ollama desde https://ollama.com, luego:
ollama pull deepcoder:14b
ollama pull qwen2.5-coder:14b
ollama pull deepseek-r1:14b
ollama pull phi4-reasoning:14b
ollama pull gemma4:12b
ollama pull qwen3:14b-q4_K_M
```

Lanza siempre los scripts desde la raíz del proyecto, con la ruta de su subcarpeta incluida — por ejemplo `python3 entrenamiento/entrenar_gui.py`, nunca entrando antes a esa carpeta. O, más simple, abre el panel de control y no pienses en rutas:

```bash
python3 panel_control_gui.py
```

Un único punto de entrada a las ~51 herramientas del proyecto, organizadas por etapa, con un botón de "⭐ Accesos rápidos" para lo que se usa a diario.

## El flujo de principio a fin

```
 1. Preparar corpus  →  2. Generar contenido    →  3. Entrenar (pre-entrenamiento)
    (descargas +          con IA local              (motor_entrenamiento.py)
     deduplicación)        (opcional)                        │
                                                               ▼
 6. Usar el modelo   ←   5. Ajuste fino (SFT)   ←   4. Ampliar datasets SFT
    (chat_interface)        (finetune_gui.py)         (generar + ampliar)
```

| Paso | Herramienta principal | Resultado |
|---|---|---|
| 1 | `limpieza_y_mantenimiento/preparar_corpus_bin.py` | Corpus tokenizado (`datos/cache_y_datasets/datos_entrenamiento.bin`) |
| 2 | `generacion_datos/generar_corpus_ollama_gui.py` | Contenido original adicional en `datos/carpetas_datos/corpus_open/` |
| 3 | `entrenamiento/entrenar_gui.py` / `entrenar_nube.py` | Checkpoint preentrenado (`cerebro_el_cid_500M.pth`) |
| 4 | `generacion_datos/generar_dataset_ollama_gui.py` + `ampliar_dataset_txt_gui.py` | Datasets de ajuste fino en `datos/datasets/` |
| 5 | `entrenamiento/finetune_gui.py` (o `finetune_lora_gui.py` para un adaptador LoRA) | Checkpoint ajustado, listo para conversar |
| 6 | `chat_y_pruebas/chat_interface.py` o `chat_cli.py` | Modelo usable de verdad |

**La palanca con más retorno por hora invertida, con el corpus de preentrenamiento ya cerrado, es el ajuste fino (paso 5) — no "más corpus".** El preentrenamiento enseña *qué sabe* el modelo; el ajuste fino enseña *cómo se comporta* (responder, pedir aclaraciones, admitir que no sabe algo). Ver `docs/GUIA_DE_USUARIO.md`, sección 7, para el porqué completo.

## Estructura del repositorio

```
├── modelo.py                 # La arquitectura -- todo lo demás importa de aquí
├── lora.py                   # Módulo LoRA, para adaptadores ligeros
├── panel_control_gui.py      # Panel de control unificado -- punto de entrada recomendado
│
├── entrenamiento/            # Pre-entrenamiento, ajuste fino, LoRA, benchmarks, tests de humo
├── generacion_datos/         # Generar corpus y ejemplos SFT con IA local (Ollama), incorporar fuentes externas
├── limpieza_y_mantenimiento/ # Preparar/verificar/reparar el corpus, limpiar y versionar datasets
├── chat_y_pruebas/           # Usar el modelo, comparar checkpoints y adaptadores
├── exportacion/              # Exportar a GGUF (llama.cpp / Ollama)
├── monitorizacion_nube/      # Vigilancia de un entrenamiento largo en una GPU alquilada
├── docs/                     # Toda la documentación (ver abajo)
└── datos/                    # Datasets, corpus, caches, logs -- nada de código aquí
```

Ver `docs/GUIA_DE_USUARIO.md`, sección 14, para el árbol completo con qué guarda cada subcarpeta.

## Documentación

Toda la documentación a fondo vive en `docs/`. Si es tu primera vez aquí, este es el orden recomendado:

| Guía | Para qué sirve |
|---|---|
| **[GUIA_DE_USUARIO.md](docs/GUIA_DE_USUARIO.md)** | La referencia completa del proyecto: qué hace cada herramienta, por qué se tomó cada decisión de diseño, y la guía completa de ajuste fino y LoRA. Empieza aquí. |
| [MINI_GUIA_CORPUS.md](docs/MINI_GUIA_CORPUS.md) | Guía corta: preparar y ampliar el corpus de preentrenamiento |
| [MINI_GUIA_CREACION_DATASET.md](docs/MINI_GUIA_CREACION_DATASET.md) | Guía corta: generar e importar ejemplos de ajuste fino |
| [MINI_GUIA_LANZAR_AJUSTE_FINO.md](docs/MINI_GUIA_LANZAR_AJUSTE_FINO.md) | Guía corta: lanzar una ronda de ajuste fino completo |
| [MINI_GUIA_LANZAR_LORA.md](docs/MINI_GUIA_LANZAR_LORA.md) | Guía corta: entrenar un adaptador LoRA (identidad, honestidad, un dominio concreto) |
| [GUIA_ENTRENAMIENTO_REENTRENAMIENTO.md](docs/GUIA_ENTRENAMIENTO_REENTRENAMIENTO.md) | Cuándo y cómo reentrenar a medida que crece el corpus |
| [GUIA_COMPLETA_DE_PRUEBAS.md](docs/GUIA_COMPLETA_DE_PRUEBAS.md) | Cómo evaluar un checkpoint o un adaptador antes de darlo por bueno |
| [como_leer_la_consola_del_ajuste_fino.md](docs/como_leer_la_consola_del_ajuste_fino.md) | Qué significa cada línea que imprime el entrenamiento en pantalla |
| [MINI_GUIA_REVISION_MATUTINA.md](docs/MINI_GUIA_REVISION_MATUTINA.md) | Chequeo rápido diario de un entrenamiento largo corriendo desatendido |

## Solución de problemas

Antes de abrir un issue, revisa la sección 15 ("Solución de problemas comunes") de [GUIA_DE_USUARIO.md](docs/GUIA_DE_USUARIO.md) — cubre los errores más repetidos del proyecto (bug de MPS en Mac, checkpoints cortados, Ollama sin responder, confusión entre memoria del host y del contenedor en GPUs alquiladas, etc.), cada uno con su causa real y su solución.

## Licencia

*(Pendiente — añade aquí la licencia que quieras usar antes de publicar el repositorio.)*
