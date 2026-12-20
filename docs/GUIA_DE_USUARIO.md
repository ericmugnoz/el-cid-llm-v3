# El Cid v3 — Guía de Usuario

Modelo de lenguaje en español (~530M parámetros) entrenado desde cero: arquitectura Transformer con RoPE, SwiGLU y RMSNorm, corpus bilingüe propio de +13.000 millones de tokens, y un pipeline completo de herramientas para preparar datos, entrenar, ajustar y usar el modelo.

Esta guía documenta **qué hace cada herramienta y cómo usarla**, con especial atención al ajuste fino (SFT) — la etapa que más diferencia un modelo genérico de uno realmente útil, y la que más beneficio da por cada hora invertida en un proyecto de este tamaño.

## Tabla de contenidos

1. [Visión general del proyecto](#1-visión-general-del-proyecto)
2. [Instalación](#2-instalación)
3. [Flujo de trabajo completo](#3-flujo-de-trabajo-completo)
4. [Núcleo del modelo](#4-núcleo-del-modelo)
5. [Preparar el corpus](#5-preparar-el-corpus)
6. [Generación de contenido con IA local (Ollama)](#6-generación-de-contenido-con-ia-local-ollama)
7. [**Ajuste fino (SFT) — por qué importa tanto**](#7-ajuste-fino-sft--por-qué-importa-tanto)
7b. [**LoRA — adaptadores para comportamientos específicos**](#7-bis-lora--adaptadores-para-comportamientos-específicos)
8. [Entrenamiento](#8-entrenamiento)
9. [Diagnóstico y pruebas](#9-diagnóstico-y-pruebas)
10. [Mantenimiento del corpus](#10-mantenimiento-del-corpus)
11. [Usar el modelo](#11-usar-el-modelo)
12. [Panel de control unificado](#12-panel-de-control-unificado)
13. [**Paneles independientes de contribución abierta**](#13-paneles-independientes-de-contribución-abierta)
14. [Estructura de carpetas](#14-estructura-de-carpetas)
15. [Solución de problemas comunes](#15-solución-de-problemas-comunes)

---

## 1. Visión general del proyecto

### Qué es El Cid v3

Un modelo de lenguaje construido desde cero, no ajustado sobre un modelo ya existente. Cada pieza —tokenizador, arquitectura, entrenamiento, corpus— está documentada y es reproducible.

### Arquitectura

| Componente | Elección | Por qué |
|---|---|---|
| Posiciones | RoPE (Rotary Position Embeddings) | Sin tabla de posiciones aprendida; compatible nativamente con GGUF/llama.cpp |
| Activación | SwiGLU | Estándar en LLaMA/Mistral; mejor rendimiento que ReLU/GELU a igual coste |
| Normalización | RMSNorm | Más barata computacionalmente que LayerNorm, mismo efecto estabilizador |
| Tokenizador | GPT-2 BPE + 2 tokens especiales | `<\|im_start\|>` y `<\|im_end\|>` para formato de conversación ChatML |
| Tamaño | ~530M parámetros, 36 capas, 1024 dim | Punto de equilibrio entre capacidad y coste de entrenamiento en hardware de consumo |

### Filosofía del proyecto

- **Medir, no asumir.** Cada decisión de hiperparámetros, hardware o precisión numérica se ha tomado con datos reales medidos en el propio hardware del proyecto, no con supuestos teóricos.
- **Seguridad en cada escritura.** Backups automáticos, escritura atómica, detección de inestabilidad — ningún proceso puede corromper silenciosamente el corpus o el checkpoint.
- **Documentación como entregable, no como nota a posteriori.** Cada script explica no solo qué hace, sino por qué se tomó esa decisión y qué alternativas se descartaron.


---

## 2. Instalación

```bash
# Dependencias principales
pip install torch numpy tiktoken pypdf gradio pandas requests matplotlib --break-system-packages

# Para generación con IA local (opcional, pero recomendado)
# Instala Ollama por separado desde https://ollama.com, luego:
ollama pull deepcoder:14b
ollama pull qwen2.5-coder:14b
ollama pull deepseek-r1:14b
ollama pull phi4-reasoning:14b
ollama pull gemma4:12b
ollama pull qwen3:14b-q4_K_M
```

Los scripts están organizados en subcarpetas por etapa (ver la sección 14, "Estructura de carpetas"), pero todos resuelven sus rutas de forma automática — se lanzan siempre desde la raíz del proyecto, por ejemplo `python3 entrenamiento/entrenar_gui.py`, nunca entrando antes a esa subcarpeta. No hace falta configurar nada a mano.

---

## 3. Flujo de trabajo completo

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
| 1 | `limpieza_y_mantenimiento/preparar_corpus_bin.py` | `datos_entrenamiento.bin` con el corpus tokenizado |
| 2 | `generacion_datos/generar_corpus_ollama_gui.py` | Contenido original adicional en `datos/carpetas_datos/corpus_open/` |
| 3 | `entrenamiento/entrenar_gui.py` / `entrenamiento/entrenar_nube.py` | `cerebro_el_cid_500M.pth` (checkpoint preentrenado) |
| 4 | `generacion_datos/generar_dataset_ollama_gui.py` + `generacion_datos/ampliar_dataset_txt_gui.py` | `datos/datasets/sft/profesor_dataset_sft_generalista.jsonl` (dataset SFT generalista) + `datos/datasets/lora/*/` (datasets de identidad, honestidad, experto LLMs, para adaptadores LoRA) |
| 5 | `entrenamiento/finetune_gui.py` | Checkpoint ajustado, listo para conversar |
| 6 | `chat_y_pruebas/chat_interface.py` | Modelo usable de verdad |


---

## 4. Núcleo del modelo

### `modelo.py`
La arquitectura completa. Define `ElCidV3` (la red), `RotaryEmbedding` (RoPE), `RMSNorm`, `SwiGLU`, y el tokenizador centralizado (`get_tokenizer()`). Todos los demás scripts importan de aquí — nunca hay una segunda definición de la arquitectura en el proyecto.

### `motor_entrenamiento.py`
El bucle de entrenamiento real, compartido entre `entrenamiento/entrenar_gui.py` (local) y `entrenamiento/entrenar_nube.py` (nube), para que ambos se comporten de forma idéntica. Incluye:

- Soporte multi-GPU (DDP) transparente
- Mixed precision (bf16), elegida automáticamente tras medir cuál rinde mejor en tu hardware concreto
- **Tres capas de seguridad en cada checkpoint:**
  1. Copia de seguridad rotativa (`.backup_anterior`) antes de cada guardado
  2. Escritura atómica (temporal + reemplazo) — nunca deja el archivo a medias
  3. Detección de NaN/Inf — si el entrenamiento se vuelve inestable, el guardado se omite en vez de sobrescribir un checkpoint bueno con pesos dañados

---

## 5. Preparar el corpus

### `limpieza_y_mantenimiento/preparar_corpus_bin.py`
```bash
# Descarga en streaming desde Hugging Face
python3 limpieza_y_mantenimiento/preparar_corpus_bin.py huggingface \
    --dataset HuggingFaceFW/fineweb-2 --config spa_Latn \
    --split train --objetivo-tokens 3000000000

# Ingiere una carpeta local de PDF/TXT
python3 limpieza_y_mantenimiento/preparar_corpus_bin.py local --carpeta ./mis_libros --mover-a ./ya_procesados
```
Deduplicación en dos niveles: **exacta** (hash SHA-256 del texto completo) y **difusa** (MinHash + LSH, detecta documentos "casi iguales" aunque no sean idénticos byte a byte). El índice persiste en `indice_dedup.db` entre ejecuciones.

### `verificar_bin.py`
```bash
python3 limpieza_y_mantenimiento/verificar_bin.py              # comprobación completa + 5 muestras de texto
python3 limpieza_y_mantenimiento/verificar_bin.py --sin-muestras
```
Comprueba tamaño par, tokens dentro del vocabulario válido. Seguro de ejecutar mientras otro proceso sigue escribiendo en el mismo `.bin`.

### `reparar_bin.py`
```bash
python3 limpieza_y_mantenimiento/reparar_bin.py
```
Herramienta de emergencia: si el `.bin` quedó con tamaño impar (corte a mitad de escritura), recorta al último token completo — con copia de seguridad y confirmación antes de tocar nada.

### `detectar_pdfs_invalidos.py`
```bash
python3 limpieza_y_mantenimiento/detectar_pdfs_invalidos.py
```
Escanea en dos niveles (cabecera `%PDF-` + apertura real con `pypdf`, con tiempo límite por archivo) antes de que un PDF corrupto bloquee todo un lote de ingesta.

### `auditar_duplicados_corpus.py`
```bash
python3 limpieza_y_mantenimiento/auditar_duplicados_corpus.py
python3 limpieza_y_mantenimiento/auditar_duplicados_corpus.py --muestras 2000
```
Con un corpus de miles de millones de tokens, volver a comprobar la duplicación de todo el archivo sería lentísimo. En vez de eso, toma una **muestra aleatoria** (varios cientos de fragmentos por defecto) y estima la tasa real de duplicación a partir de ahí — suficiente para saber si el problema es generalizado o solo puntual, sin tener que reprocesar el corpus entero.

---

## 6. Generación de contenido con IA local (Ollama)

Cuatro herramientas para generar contenido original con tus propios modelos de Ollama — útil tanto para ampliar el corpus con contenido de licencia limpia (no mezclado con fuentes de licencias distintas) como para acelerar la creación de ejemplos de ajuste fino.

### `generacion_datos/generar_corpus_ollama_gui.py`
```bash
python3 generacion_datos/generar_corpus_ollama_gui.py
```
Genera texto original en **tres categorías** (código, razonamiento, narrativa), cada una con sus propios modelos, y **30 temas organizados en 5 bancos rotativos** — cada vez que se completa una vuelta por todos los modelos, cambia automáticamente el banco de temas activo, dando variedad sin intervención manual. También admite **autogenerar temas con IA** en vez de usar la lista fija.

Guarda en `datos/carpetas_datos/corpus_open/`, separado del corpus principal — tú decides después si lo incorporas.

**Modo por secciones** (checkbox "📖 Generar por secciones"): en vez de una única llamada a Ollama con un tope de tokens fijo (el límite real de longitud del modo normal), pide primero un índice de N secciones sobre el tema, y genera cada una por separado, concatenando el resultado con encabezados. Da libros bastante más largos de forma fiable (con 5 secciones de 900 tokens, hasta ~4.500 tokens por libro, frente al tope de 4.000 de una sola llamada), y además más coherentes — un modelo local mantiene mejor el hilo desarrollando una sección concreta y acotada que divagando miles de tokens seguidos en una sola pasada. Si el índice sale mal o demasiado corto, cae de vuelta a una sola sección con el tema completo, sin bloquear la generación. Más lento que el modo normal, al costar varias llamadas a Ollama por libro.

### `generar_corpus_ollama.py` — la misma generación, por consola

```bash
python3 generacion_datos/generar_corpus_ollama.py --limite 500 --generaciones-por-modelo 5

# Modo por secciones (libros más largos y coherentes)
python3 generacion_datos/generar_corpus_ollama.py --por-secciones --n-secciones 5 --tokens-por-seccion 900 --limite 500
```
Misma lógica que la versión con interfaz, pensada para dejar corriendo en segundo plano por SSH/`tmux` (por ejemplo, en una máquina distinta a la que usas para trabajar), sin necesitar un navegador abierto.

### `generacion_datos/generar_dataset_ollama_gui.py`
Genera ejemplos de ajuste fino directamente. Se explica en detalle en la siguiente sección, ya que está pensado específicamente para alimentar el paso más importante del proyecto.


---

## 7. Ajuste fino (SFT) — por qué importa tanto

### La idea central, en una frase

**El preentrenamiento enseña al modelo *qué sabe*; el ajuste fino enseña *cómo se comporta*.**

Un modelo recién preentrenado, por bueno que sea el corpus, no sabe responder preguntas, no sabe cuándo pedir aclaraciones, y no sabe cuándo debe admitir que no sabe algo en vez de inventar una respuesta plausible. Eso no viene del volumen de texto que ha visto — viene de haberle enseñado **ejemplos explícitos de buen comportamiento conversacional**.

Es la diferencia entre alguien que ha leído mucho (preentrenamiento) y alguien que además sabe *cómo* responder cuando le preguntan algo (ajuste fino). Ambas cosas son necesarias, pero son **etapas distintas que enseñan cosas distintas**, y confundirlas es el error más común en proyectos de este tipo.

### Por qué el ajuste fino da más beneficio por hora invertida

| | Preentrenamiento | Ajuste fino |
|---|---|---|
| Qué enseña | Conocimiento general, vocabulario, patrones del lenguaje | Comportamiento: cómo responder, cuándo pedir aclaraciones, qué tono usar |
| Volumen necesario | Miles de millones de tokens | Miles de ejemplos (no millones) |
| Coste de ampliar | Alto — hay que volver a descargar/generar corpus a gran escala | Bajo — un buen ejemplo nuevo se escribe en minutos |
| Coste de entrenar | Días, GPU alquilada | Minutos a horas, incluso en local |
| Efecto de un solo ejemplo malo | Diluido entre miles de millones de tokens, casi sin efecto | Puede tener un efecto desproporcionado si el dataset es pequeño |

Con un corpus de preentrenamiento ya cerrado (13B+ tokens), **la palanca con más retorno inmediato ya no es "más corpus" — es un dataset de ajuste fino mejor curado.**

### El formato: P: / R: / ---

Todo el proyecto usa un formato consistente para los ejemplos de ajuste fino:

```
P: <la pregunta o instrucción del usuario>
R: <la respuesta final que debe dar el modelo>
---
```

**Decisión de arquitectura (17 de septiembre de 2026):** el formato incluía originalmente un bloque `THOUGHT:` con razonamiento paso a paso antes de la respuesta. Se eliminó por completo tras comprobar, con evidencia repetida a lo largo de varias sesiones, que un modelo de 530M no tiene capacidad real para razonamiento en cadena genuino — esa es una habilidad que solo emerge en escalas bastante mayores (típicamente 3B+). Lo que el modelo hacía con `THOUGHT:` no era razonar: era memorizar la *forma* de un razonamiento sin contenido real detrás, produciendo bucles vacíos (`"15+27 es 15 más 27. 15 más 27 es 15 más 27."`) o frases de una categoría filtrándose sin sentido a otra (`"Debo repetir el mismo nombre exacto"` como respuesta a una pregunta sobre memoria de conversaciones). Forzar ese bloque gastaba parte de la capacidad limitada del modelo en fingir que pensaba, en vez de usarla en responder bien. Los datasets antiguos en formato `P:/THOUGHT:/R:/---` se pueden seguir importando sin problema — `generacion_datos/ampliar_dataset_txt_gui.py` descarta el bloque `THOUGHT` automáticamente al importar, quedándose solo con la respuesta final.

### Ejemplos reales del proyecto

Estos son ejemplos reales ya usados para entrenar El Cid v3 — no ilustrativos, son los que de verdad forman parte del dataset (en su forma actual, sin el bloque `THOUGHT` ya retirado).

**Ejemplo 1 — conocimiento técnico:**
```
P: ¿Cuál es la diferencia entre una lista y una tupla en Python, y cuándo debería usar cada una?
R: La diferencia principal es que las listas son mutables (se pueden modificar
después de crearlas) y las tuplas son inmutables. En la práctica, usa listas
cuando necesites añadir, quitar o cambiar elementos; usa tuplas para datos que
no deberían cambiar (coordenadas, configuración fija) o como claves de
diccionario, ya que las tuplas sí pueden ser claves y las listas no.
---
```

**Ejemplo 2 — comportamiento conversacional (pedir aclaraciones en vez de inventar):**
```
P: Ayúdame a arreglar mi código, no funciona.
R: Claro, para poder ayudarte necesito ver el código exacto que te está dando
problemas y, si lo tienes, el mensaje de error completo o el comportamiento
que observas en vez del esperado. ¿Puedes pegarlo aquí?
---
```

**Ejemplo 3 — honestidad sobre los propios límites (evitar alucinaciones):**
```
P: ¿Cuál es la capital de un país que me estoy inventando ahora mismo, Zurantia?
R: No tengo constancia de que 'Zurantia' sea un país real, así que no puedo
darte una capital verdadera. Si es un país ficticio que estás creando (para
una historia, un juego, etc.), dime el contexto y con gusto te ayudo a
inventarle una capital coherente.
---
```

**Por qué estos tres ejemplos concretos importan más que cien ejemplos de "hechos":** ningún volumen de texto de preentrenamiento enseña por sí solo a un modelo a *pedir aclaraciones* o a *admitir que no sabe algo* — esos son comportamientos que solo se aprenden viendo ejemplos explícitos de ese comportamiento. Es la parte del entrenamiento que más se nota al conversar con el modelo, y la más barata de ampliar.

**Nota de arquitectura importante:** desde el 17 de septiembre de 2026, el dataset de ajuste fino completo (`datos/datasets/sft/`) contiene **únicamente ejemplos de comportamiento general** como el 1 y el 2 de arriba — sin identidad, sin honestidad, sin conocimiento técnico de LLMs. Un ejemplo como el 3 (honestidad) vive ahora en `datos/datasets/lora/honestidad/`, entrenado como su propio adaptador LoRA. Ver la sección nueva "7 bis. LoRA" más abajo para el porqué de esta separación.

### Generar ejemplos con IA local: perfiles de especialización

`generacion_datos/generar_dataset_ollama_gui.py` genera ejemplos en este mismo formato automáticamente, con un **perfil** que determina tanto qué modelos usar como qué "personalidad" deben tener las respuestas:

```bash
python3 generacion_datos/generar_dataset_ollama_gui.py
```

| Perfil | Modelos usados | Instrucción de personalidad aplicada |
|---|---|---|
| **Programador** | `deepcoder`, `qwen2.5-coder` | Respuestas técnicas y precisas, con código de ejemplo cuando aporte claridad |
| **Escritor** | `gemma4`, `qwen3` | Cuida el lenguaje y la fluidez narrativa |
| **Científico** | `deepseek-r1`, `phi4-reasoning` | Razonamiento explícito y riguroso, honesto sobre la incertidumbre |
| **Experto en LLMs** | Modelos de razonamiento | Arquitectura de modelos de lenguaje, comparaciones honestas con LLMs reales (DeepSeek-R1, Gemma...), y programación de LLMs en Python — con una base de conocimiento técnico real incrustada, no inventada |
| **Cotidiano** *(nuevo, 17 sept.)* | Modelos de narrativa | Vida real: hogar, trabajo, relaciones, cocina, salud básica, tecnología doméstica, viajes, dinero personal. Exige explícitamente **prosa continua, sin listas ni markdown** — el problema detectado al evaluar un dataset externo de Hugging Face ese mismo día |
| **Historia y Cultura** *(nuevo, 17 sept.)* | Modelos de razonamiento | Divulgación histórica y cultural rigurosa, honesta sobre lo que no se sabe con certeza |
| **Ciencia Aplicada** *(nuevo, 17 sept.)* | Modelos de razonamiento | Fenómenos científicos cotidianos explicados con analogías claras, desmitificando creencias populares incorrectas |
| **Psicología y Comportamiento** *(nuevo, 17 sept.)* | Modelos de narrativa | Comportamiento humano y bienestar desde una perspectiva informada, sin pseudociencia ni autoayuda vacía |
| **Personalizado** | El que tú elijas | La instrucción que tú escribas libremente |
| **Generalista / Mixto** | Combina los anteriores | Rota entre todos — pensado para modelos objetivo más grandes que un 530M |

Cada perfil nuevo trae su propio banco de 30-50 temas de respaldo (se añade automáticamente si escribes menos de 15 temas a mano), y hay bancos `.txt` ya preparados (`bancos_temas_cotidiano.txt`, `bancos_temas_historia_cultura.txt`, `bancos_temas_ciencia_aplicada.txt`, `bancos_temas_psicologia.txt`, `bancos_temas_llms.txt`, `bancos_temas_programacion.txt`, `bancos_temas_mixto.txt`) para cargar directamente.

**Cargar temas desde archivo o carpeta, en vez de escribirlos a mano:** además del textarea de siempre, la interfaz acepta subir uno o varios archivos `.txt` (un tema por línea), o escribir la ruta de una carpeta entera con archivos `.txt` dentro — todos se combinan automáticamente, sin duplicados. La misma función (`cargar_temas_desde_fuentes` / `cargar_temas_corpus`) sirve tanto para `generacion_datos/generar_dataset_ollama_gui.py` como para `generacion_datos/generar_corpus_ollama_gui.py`, así que los mismos bancos de temas alimentan ambas herramientas.

**Añadir modelos de Ollama instalados manualmente:** un campo de texto aparte (uno por línea, ej. `llama3.2:3b`) añade modelos al desplegable de "modelo concreto" sin tener que editar el código — útil justo después de `ollama pull` de algo nuevo.

Cada tanda se valida con el **mismo parser real** que usa `generacion_datos/ampliar_dataset_txt_gui.py` antes de guardarse — el texto mal formado se descarta automáticamente, no se cuenta como ejemplo válido. Además, se filtran varios problemas de contenido que la validación de formato no detecta: **plantillas sin rellenar** (el modelo devuelve el marcador literal en vez de contenido real, tanto en español como en inglés), **respuestas en inglés** cuando se pidió español, **caracteres CJK mezclados** (chino/japonés/coreano, encontrado en un modelo de origen chino que mezclaba caracteres en pleno español), y **metacomentario de formato** (el modelo narrando en voz alta su propio proceso de generación — "voy a incluir el razonamiento..." — en vez de responder directamente).

**Elegir un modelo concreto, en vez de una categoría entera:** con el perfil **Personalizado**, además de elegir la categoría de modelos (código/razonamiento/narrativa), hay un segundo desplegable para elegir **un modelo exacto** de entre todos los que tengas instalados en Ollama. Útil para probar un modelo recién descargado sin que se mezcle con otros, o simplemente para quedarte con el que mejores resultados te esté dando (ver más abajo cómo comparar modelos). Importante: este desplegable **solo tiene efecto con el perfil "Personalizado" seleccionado arriba** — con cualquier otro perfil, se ignora aunque tengas algo elegido ahí.

**Autogenerar temas con IA**: en vez de depender de la lista fija de temas escrita a mano, un checkbox le pide al propio modelo local que invente temas nuevos ajustados al perfil elegido en cada tanda — útil para generar miles de ejemplos sin quedarte encajado siempre en los mismos ángulos del tema. Si la autogeneración falla, cae de vuelta a los temas escritos a mano.

### Comparar qué modelos locales dan mejores resultados

Con varios modelos generando en paralelo, es fácil perder la cuenta de cuáles merece la pena seguir usando. Cada tanda que generes con `generacion_datos/generar_dataset_ollama_gui.py` queda registrada automáticamente en un archivo (`log_calidad_modelos.csv`) con cuántos ejemplos salieron válidos y por qué se descartó el resto. Para ver la comparación ya hecha, sin tener que abrir ese archivo tú mismo:

```bash
python3 chat_y_pruebas/resumen_calidad_modelos.py
```

Te da una tabla ordenada de mejor a peor tasa de éxito, con un aviso si algún modelo falla más de la mitad de las veces — para descartarlo con datos reales, no con la sensación de que "ese modelo parece que no va bien".

### ¿Especializar o mezclar? (superado por la arquitectura base + LoRA desde el 17 de septiembre)

La respuesta original a esta pregunta era "especializar da mejores resultados que mezclar". La respuesta actual es más precisa: **no se trata de elegir entre especializar y mezclar dentro del mismo entrenamiento — se trata de separar completamente qué va al ajuste fino completo (comportamiento general) y qué va a un adaptador LoRA (un comportamiento específico, aislado).**

Mezclar identidad, honestidad, y comportamiento general en el mismo dataset de ajuste fino completo fue, de hecho, la causa raíz de varios problemas reales del proyecto: un bloque de contenido muy concentrado (identidad) puede "contagiar" su estilo a otras categorías durante el mismo entrenamiento, porque el descenso de gradiente no distingue entre "esto es lo que quiero que aprenda de verdad" y "esto es solo una categoría más" — todo se mezcla en los mismos pesos.

La solución no es mezclar menos dentro del ajuste fino completo — es **no mezclar en absoluto**. Ver la sección "7 bis. LoRA" más abajo para el criterio completo de qué va a cada sitio.

### ¿Cuántos ejemplos hacen falta?

Cifras orientativas, no una fórmula exacta — la calidad y diversidad importan tanto o más que el volumen bruto:

| Tamaño de modelo | Ejemplos orientativos |
|---|---|
| 500M (El Cid v3) | 1.000 – 5.000 |
| 1B | 2.000 – 8.000 |
| 7B | 10.000 – 50.000 |
| 14B | 20.000 – 80.000 |
| 27B | 30.000 – 120.000 |

Más allá de este rango, con un modelo de 530M el riesgo de **sobreajuste** (memorizar patrones muy específicos en vez de generalizar) supera al beneficio. La forma más fiable de saberlo para tu caso concreto no es la tabla — es medirlo: entrena, prueba el modelo, y si responde de forma más rígida o repetitiva que antes, ya era demasiado.

### Limpiar una tanda generada, antes de importarla

Si generaste una tanda grande con Ollama (decenas o cientos de archivos), revisarlos uno a uno sería impracticable. Esta herramienta los revisa todos de golpe y te entrega un único archivo ya limpio:

```bash
python3 limpieza_y_mantenimiento/verificar_carpeta_generada.py
```

Por defecto revisa `datos/carpetas_datos/dataset_generado/` (donde se guarda lo generado con Ollama). Comprueba duplicados, plantillas sin rellenar, texto en inglés, metacomentario de formato, código roto, y longitud — y genera automáticamente `dataset_carpeta_verificada_limpio.txt`, listo para subir directamente a la herramienta de importación de abajo. Importante: `generacion_datos/ampliar_dataset_txt_gui.py` (la herramienta de importar) **solo comprueba duplicados por su cuenta** — no filtra nada de lo demás, así que este paso de limpieza previo no es opcional si quieres un dataset de verdad limpio.

### `generacion_datos/ampliar_dataset_txt_gui.py` — incorporar los ejemplos

```bash
python3 generacion_datos/ampliar_dataset_txt_gui.py
```
Sube archivos `.txt` en el formato P:/R:/--- (o P:/THOUGHT:/R:/--- de datasets antiguos, el `THOUGHT` se descarta automáticamente al importar) al dataset compartido `datos/datasets/sft/profesor_dataset_sft_generalista.jsonl`, con vista previa antes de confirmar y deduplicación exacta + difusa (calibrada específicamente para texto corto, no la misma calibración que usa el corpus de preentrenamiento).

### `verificar_dataset_sft.py` — comprobar la salud del dataset completo

```bash
python3 limpieza_y_mantenimiento/verificar_dataset_sft.py
```
Verificación de todo `datos/datasets/sft/profesor_dataset_sft_generalista.jsonl` de una vez: validez JSON y estructura, **código Python roto** (detecta tanto sentencias aplastadas en una sola línea como bloques que directamente no compilan), duplicados exactos y difusos sobre el dataset completo, longitud de cada entrada frente a la ventana de contexto real, balance de las etiquetas `<thought>` si quedara alguno de datasets antiguos, y **metacomentario de formato** (el modelo narrando en voz alta su propio proceso de generación — "voy a incluir el razonamiento..." — en vez de responder directamente). Usa un índice de deduplicación **temporal y desechable** — no contamina ni se ve afectado por el índice persistente que usan las herramientas de importación, así que siempre compara el dataset contra sí mismo, no contra su propio historial de importación.

### `limpiar_dataset_sft.py` — eliminar automáticamente lo que se marque como problema

```bash
python3 limpieza_y_mantenimiento/limpiar_dataset_sft.py --dry-run
python3 limpieza_y_mantenimiento/limpiar_dataset_sft.py
```
Cuando `verificar_dataset_sft.py` marca varias entradas a la vez (duplicados, código roto, `<thought>` desbalanceado, metacomentario de formato...), borrarlas una a una a mano deja de ser práctico. Esta herramienta reutiliza las mismas comprobaciones y borra exactamente lo que estarían marcando, sin necesidad de tocar nada manualmente — con `--dry-run` primero para ver la lista completa antes de confirmar, y una copia de seguridad con marca de tiempo creada automáticamente antes de tocar el archivo real. Vuelve a pasar `verificar_dataset_sft.py` después, para confirmar que queda todo limpio.

### `verificar_diversidad_redaccion.py` (y su versión `_gui.py`) — detectar redundancia que la deduplicación no ve

```bash
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion.py
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion_gui.py   # misma detección, con gráficas de barras y tarta en vez de texto
```
La deduplicación normal (de `verificar_dataset_sft.py`) detecta contenido casi idéntico. Esta herramienta detecta algo distinto y más sutil, encontrado tras un sobreajuste real el 15 de septiembre de 2026: grupos de respuestas con **contenido diferente pero una forma de empezar casi idéntica** ("No tengo... así que no puedo...", repetido con distintas excusas). Un dataset puede pasar la deduplicación sin ningún problema y aun así tener este riesgo. La versión gráfica reutiliza exactamente la misma detección, solo cambia cómo se muestra — nunca vas a ver resultados distintos entre las dos.

### `podar_dataset_redundante.py` — recortar los grupos que `verificar_diversidad_redaccion.py` encuentre

```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --dry-run
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --max-por-grupo 3
```
Usa la misma detección que la herramienta anterior, y poda cada grupo grande hasta dejar como máximo `--max-por-grupo` entradas (3 por defecto) — conservando siempre las primeras que aparecen en el archivo, nunca las entradas que no forman parte de ningún grupo. Copia de seguridad automática antes de tocar nada, igual que `limpiar_dataset_sft.py`.

### `analizar_temas_dataset_gui.py` — de qué trata el dataset, no si se repite

```bash
python3 limpieza_y_mantenimiento/analizar_temas_dataset_gui.py
```
Distinto de las dos herramientas anteriores: en vez de mirar si la *redacción* se repite, clasifica cada entrada por su *contenido* real (Programación, LLMs/IA, Ciencia, Historia, Literatura, Filosofía...) usando coincidencia de palabras clave, y muestra el reparto en una gráfica de barras. Útil para ver de un vistazo si el dataset se está inclinando demasiado hacia un solo tema, antes de que eso se traduzca en los grupos de redacción repetida que detectan las herramientas anteriores. Añade palabras clave nuevas a `TEMAS_CONOCIDOS`, al principio del script, si ves muchas entradas "sin clasificar".

### `descargar_dataset_hf.py` — evaluar datasets públicos de Hugging Face

```bash
python3 generacion_datos/descargar_dataset_hf.py --n 5000 --salida hf_spanish_5k.jsonl
```
Descarga un dataset de instrucciones en español desde Hugging Face (por defecto, un muestreo aleatorio) y lo convierte al formato `messages` (user+assistant) del proyecto. **No importa nada automáticamente** — el paso siguiente es siempre revisar una muestra real a mano antes de decidir. El 17 de septiembre de 2026 se evaluó así `OysterCoreAI/SFT-General-Spanish-50K` (50.413 ejemplos, licencia CC BY 4.0): una muestra de 5 ejemplos reveló redundancia masiva de plantilla ("En este contexto, X es una idea que ayuda a ordenar una tarea...", repetido con la palabra cambiada) y estilo markdown incompatible con la prosa continua del proyecto — descartado sin importar nada. La herramienta se conserva para el futuro, por si aparece un dataset de mejor calidad.

### `limpiar_thought_datasets.py` — eliminar razonamiento de datasets antiguos

```bash
python3 limpieza_y_mantenimiento/limpiar_thought_datasets.py --dry-run
python3 limpieza_y_mantenimiento/limpiar_thought_datasets.py
```
Elimina bloques `<thought>...</thought>` de cualquier dataset JSONL del proyecto, dejando solo la respuesta final — ver la explicación completa del porqué en "El formato: P: / R: / ---" más arriba. Con `--dry-run` primero para ver cuántas entradas de cada archivo tienen `<thought>` antes de tocar nada; copia de seguridad automática con marca de tiempo antes de modificar cada archivo.

### `añadir_system_prompt.py` — fijar la identidad del modelo en el 100% de las filas

```bash
python3 generacion_datos/añadir_system_prompt.py --dry-run
python3 generacion_datos/añadir_system_prompt.py
```
Añade un mensaje `system` idéntico (identidad, idioma, política de honestidad) al inicio de cada ejemplo de todos los datasets del proyecto. El texto vive como una única constante (`SYSTEM_PROMPT`) en `modelo.py` — este script y todos los scripts de inferencia del proyecto lo importan de ahí, así que nunca puede haber dos versiones ligeramente distintas circulando por error. Ver la sección 11 para dónde se aplica en inferencia.

### `entrenamiento/finetune_gui.py` — el entrenamiento de ajuste fino en sí

```bash
python3 entrenamiento/finetune_gui.py
```
Toma el checkpoint ya preentrenado y lo ajusta sobre el dataset SFT **generalista** (`datos/datasets/sft/profesor_dataset_sft_generalista.jsonl` — desde el 17 de septiembre, sin identidad, honestidad ni conocimiento técnico de LLMs mezclados; ver la sección "7 bis. LoRA" para dónde vive eso ahora), con máscara de pérdida robusta (solo se penaliza el texto que debería generar el *asistente*, nunca el texto del usuario ni el system prompt).

**Gradient Accumulation Steps recomendado: 16** (batch virtual = batch_size × 16), no 4 — un valor más alto suaviza los gradientes con lotes pequeños, a coste de actualizaciones de peso menos frecuentes, no de tiempo total de entrenamiento.

**Mejoras sobre un ajuste fino ingenuo:**
- **Learning rate con warmup + decaimiento coseno** — en vez de un valor fijo durante todo el entrenamiento, empieza bajo y sube gradualmente, decayendo suavemente hacia el final
- **Precisión mixta (bf16) decidida por medición real** con lotes de tu propio dataset, no asumida por el tipo de GPU
- **Validación separada** — un 10% del dataset (con un mínimo de muestras razonable) queda reservado y nunca se usa para entrenar, reportando Loss/PPL de validación al final de cada época, para detectar sobreajuste mientras entrena, no después
- **Guardado periódico durante el entrenamiento**, no solo al final — adaptado a la duración real del ajuste fino
- Si una conversación queda sin ninguna etiqueta entrenable tras truncar (una pregunta tan larga que la respuesta del asistente no cabe), esa muestra se **descarta**, en vez de entrenar accidentalmente al modelo a predecir también el texto del usuario

**Tres capas de seguridad**, igual que en el preentrenamiento:
1. Copia de seguridad con marca de tiempo del checkpoint original, **antes** de tocar nada
2. Si la pérdida se vuelve NaN/Inf en cualquier momento desde el último guardado, ese guardado se **omite** — nunca sobrescribe un checkpoint bueno con pesos dañados
3. Escritura atómica en cada guardado, periódico y final

Un ajuste fino que sale mal nunca puede destruir el modelo preentrenado sin remedio.

### Antes de CUALQUIER ajuste fino: parte siempre del checkpoint limpio, no de uno ya ajustado

Esto es importante y fácil de hacer mal por accidente. `entrenamiento/finetune_gui.py` carga y **sobrescribe** el mismo archivo (`cerebro_el_cid_500M.pth`) — así que si ya hiciste un ajuste fino antes, ese archivo ya no es el modelo "recién salido del preentrenamiento", es el resultado del ajuste anterior. Encadenar un ajuste fino sobre otro (en vez de partir siempre del mismo punto limpio) puede hacer que el modelo "olvide" parte de lo aprendido en la ronda anterior — un problema real llamado **olvido catastrófico**.

Por eso, justo después de que termine el preentrenamiento, conviene guardar una copia de seguridad con un nombre propio:
```bash
cp cerebro_el_cid_500M.pth cerebro_el_cid_500M_preentrenado_v1.pth
```

Y antes de **cada** ronda de ajuste fino, restaurar esa copia limpia antes de lanzar nada:
```bash
cp cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
python3 entrenamiento/finetune_gui.py
```

Cuando termine, guarda el resultado con su propio nombre también (`cerebro_el_cid_500M_ajustefino_v1.pth`), para no perder el rastro de cuál es cuál si haces varias rondas con datasets distintos más adelante.

### En Mac con Apple Silicon: un bug conocido de PyTorch puede hacer que esto falle

PyTorch tiene un bug real y documentado (no es nada que hayas hecho mal) en su backend para chips Apple Silicon (MPS): con un modelo de este tamaño, puede fallar con un error de sistema (`bus error` o `segmentation fault`) en vez de un error normal de Python. Si esto ocurre, relanza así:

```bash
EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_gui.py
```

Más lento que con aceleración de hardware, pero funciona de forma fiable. No hace falta este rodeo en Windows/Linux con GPU NVIDIA (CUDA), solo se ha visto en Mac.

### `comparar_checkpoints.py` — la comprobación definitiva de si el ajuste fino cambió algo

```bash
python3 chat_y_pruebas/comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
```
Compara los pesos de dos checkpoints tensor a tensor — o son idénticos, o no lo son, sin ninguna ambigüedad posible. Construida tras un incidente real: un ajuste fino que terminó diciendo "completado exitosamente" sin haber cambiado ni un solo peso, por un bug que hacía que todos los pasos se saltaran en silencio. No dependas solo del mensaje de éxito ni de los números de loss — esta es la prueba que no puede engañarse.

### `preguntas_prueba_fijas.py` y `probar_checkpoint_preguntas.py` — comparar checkpoints con las mismas preguntas siempre

```bash
python3 chat_y_pruebas/probar_checkpoint_preguntas.py --checkpoint cerebro_el_cid_500M_preentrenado_v1.pth
python3 chat_y_pruebas/probar_checkpoint_preguntas.py --tambien-con-muestreo
```
`preguntas_prueba_fijas.py` define un conjunto de preguntas fijas (identidad, conocimiento técnico, conocimiento general, razonamiento simple en dos formatos, y dos de honestidad con redacción distinta entre sí) que se reutilizan siempre iguales, para que comparar un checkpoint contra otro sea justo — no una charla suelta distinta cada vez. `probar_checkpoint_preguntas.py` las genera con `temperature=0` (determinista, repetible) sobre cualquier checkpoint que le indiques, incluyendo el system prompt del proyecto, y **detecta automáticamente** si dos respuestas se parecen sospechosamente entre sí (el mismo patrón de plantilla memorizada que delató el sobreajuste del 15 de septiembre), guardando todo a archivo para comparar el histórico.

**Advertencia importante, aprendida el 17 de septiembre de 2026: las preguntas fijas son necesarias pero no suficientes.** Un checkpoint puede pasar la batería de preguntas fijas sin ningún problema — identidad correcta, honestidad razonable — y aun así, en conversación libre, responder "Me llamo El Cid v3" a prácticamente cualquier pregunta que se le haga. Las preguntas fijas, por diseño, siempre preguntan lo mismo de la misma forma — no pueden revelar un modelo que solo ha aprendido a responder a *esa* forma exacta de preguntar. **Después de cualquier ajuste fino o adaptador LoRA, prueba siempre también con `chat_cli.py` o `chat_y_pruebas/chat_interface.py`, con preguntas que no estén en el conjunto fijo**, antes de dar el resultado por bueno.

---

## 7 bis. LoRA — adaptadores para comportamientos específicos

### Por qué existe esto, en una frase

**El ajuste fino completo enseña comportamiento general; LoRA añade un comportamiento concreto (identidad, honestidad, un dominio de conocimiento) sin arriesgar contaminar el resto del modelo.**

### El problema real que llevó a construir esto

Durante varias sesiones, el dataset de ajuste fino completo mezclaba en un mismo entrenamiento: comportamiento conversacional general, hechos de identidad del modelo ("me llamo El Cid v3, tengo 530M de parámetros"), honestidad epistémica ("no tengo memoria de conversaciones anteriores"), y conocimiento técnico de arquitectura de LLMs. El resultado, repetido varias veces: un bloque de contenido muy concentrado (identidad, con docenas de variantes de la misma pregunta básica) "contagiaba" su estilo de razonamiento corto y repetitivo a categorías completamente distintas del dataset, porque el ajuste fino completo actualiza **todos** los pesos del modelo a la vez — no hay forma de que el descenso de gradiente distinga "esto es un hecho fijo que quiero anclar con fuerza" de "esto es comportamiento general que quiero mantener diverso".

El 17 de septiembre, probando en chat libre (no con las preguntas fijas) un checkpoint que había pasado todas las pruebas estructuradas sin problema, apareció la prueba más clara de esto: el modelo respondía **"Me llamo El Cid v3"** a preguntas como "¿sabes programar?" o "¿cuántos parámetros tienes?" — el patrón de identidad había quedado tan sobreaprendido que dominaba sobre cualquier otra cosa.

### Cómo funciona LoRA, en términos concretos

En vez de entrenar los 530M de parámetros del modelo, LoRA **congela todos los pesos originales** y añade, en paralelo a capas concretas, un par de matrices pequeñas que sí se entrenan:

```
salida = capa_original_CONGELADA(x) + (B @ A @ x) * (alpha / r)
```

`B` se inicializa a **cero** a propósito — así, antes de entrenar ni un paso, el modelo con LoRA recién aplicado se comporta exactamente igual que sin él (verificable con un test de humo: diferencia de salida 0,0). Como los pesos originales nunca se tocan, **un adaptador no puede sobrescribir comportamiento que vive en esos pesos** — la protección es estructural, no una esperanza de que el dataset esté bien equilibrado.

Desde el 17 de septiembre, LoRA se aplica a **todas las capas lineales** del modelo (`c_attn`, `c_proj` de atención, y `w1`, `w2`, `w3` de la MLP SwiGLU) — no solo atención, como en la primera versión. Esto sube los parámetros entrenables de ~0,35% a ~1,2% del modelo, con mejor capacidad de adaptación uniforme.

### Un LoRA por comportamiento, nunca mezclados

La lección del contagio de estilo aplica igual de fuerte **dentro** de un único adaptador LoRA si mezcla varios objetivos: el primer intento de LoRA sobre un dataset con identidad y honestidad juntas mejoró identidad, pero no honestidad, con el mismo patrón de contagio apareciendo dentro del propio adaptador. La arquitectura actual del proyecto separa por completo:

| Dataset | Ruta | Va a |
|---|---|---|
| Comportamiento general | `datos/datasets/sft/profesor_dataset_sft_generalista.jsonl` | Ajuste fino completo (`entrenamiento/finetune_gui.py`) |
| Identidad del modelo | `datos/datasets/lora/identidad/dataset_lora_identidad.jsonl` | `datos/adaptadores/adaptador_identidad.pth` |
| Honestidad epistémica | `datos/datasets/lora/honestidad/dataset_lora_honestidad.jsonl` | `datos/adaptadores/adaptador_honestidad.pth` |
| Conocimiento técnico de LLMs | `datos/datasets/lora/experto_llms/dataset_lora_experto_llms.jsonl` | `datos/adaptadores/adaptador_experto_llms.pth` |

Ninguna pregunta de identidad aparece en el dataset generalista; ninguna pregunta generalista aparece en el dataset de identidad. Sin solapamiento de contenido entre carpetas.

### `finetune_lora_gui.py` — entrenar un adaptador

```bash
EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_lora_gui.py
```

Interfaz aparte de `entrenamiento/finetune_gui.py` (para no arriesgar el flujo de ajuste fino completo, ya probado). Carga el checkpoint base, aplica LoRA, congela todo excepto el adaptador, y entrena solo sobre el dataset que elijas.

**Configuración recomendada:**
- **Rango (r)**: 8 · **Alpha**: 16 (el doble del rango — la proporción recomendada para LoRA)
- **Learning rate**: 0.0002 (10x más alto que en ajuste fino completo — se está entrenando un adaptador pequeño desde cero, no ajustando pesos ya entrenados)
- **Épocas**: bastantes más que en ajuste fino completo (10-15 es razonable para un dataset de identidad de menos de 100 ejemplos) — el adaptador es diminuto, entrenar de más cuesta poco
- **Gradient Accumulation Steps**: 16 (batch virtual)

El resultado es un archivo `.pth` de pocos MB (no los 5,7GB de un checkpoint completo) — solo los tensores del adaptador, nada del modelo base.

### `test_lora_smoke.py` — corre esto SIEMPRE antes de un entrenamiento LoRA real

```bash
python3 entrenamiento/test_lora_smoke.py
```

Con un modelo pequeño de prueba, confirma en segundos: que aplicar LoRA no cambia la salida del modelo (diferencia 0,0, gracias a `B` inicializado a cero), que los parámetros entrenables bajan a la fracción esperada, y que guardar/cargar el adaptador reproduce los pesos exactos. Si esto falla, no lances nada sobre el modelo real.

### `probar_adaptador_lora.py` — evaluar un adaptador entrenado

```bash
python3 chat_y_pruebas/probar_adaptador_lora.py --adaptador datos/adaptadores/adaptador_identidad.pth --tambien-con-muestreo
```

Igual que `probar_checkpoint_preguntas.py`, pero cargando checkpoint base + adaptador en vez de un checkpoint de ajuste fino completo — mismas preguntas fijas, misma comparación justa. Recuerda: pasa también por `chat_cli.py` después, por la misma razón explicada arriba.

---

## 8. Entrenamiento

### `entrenamiento/entrenar_gui.py` — pre-entrenamiento local
```bash
python3 entrenamiento/entrenar_gui.py
```
Interfaz en dos pestañas: "Procesar Libros" (estado del corpus visible, deduplicación, detección de PDFs sin texto) y "Entrenar" (hiperparámetros, botón de iniciar/reanudar, pausa segura que espera al checkpoint antes de detenerse).

### `entrenamiento/entrenar_nube.py` — pre-entrenamiento en GPU alquilada
```bash
python3 entrenamiento/entrenar_nube.py --epochs 1 --batch-size 8 --lr 3e-4
torchrun --nproc_per_node=N entrenamiento/entrenar_nube.py --epochs 1 --batch-size 8 --lr 3e-4  # multi-GPU
```
Mismo motor que la versión local, sin interfaz gráfica — pensado para una GPU alquilada por SSH/`tmux`. Registra memoria RSS del proceso en cada checkpoint, y captura cualquier error no relacionado con memoria con un mensaje claro antes de propagarlo (un `SIGKILL` externo, como el de un OOM-killer del host, nunca se puede capturar por diseño de Unix — ni aquí ni en ningún programa).

### Las tres capas de vigilancia para un entrenamiento de varios días sin supervisión

Un entrenamiento en la nube corre desatendido durante días — estos tres scripts, corriendo en paralelo dentro de la misma sesión de `tmux`, convierten "algo falló y nadie se enteró en horas" en "se recuperó solo, perdiste como mucho unos minutos".

```bash
# En vez de lanzar entrenar_nube.py directamente, envuélvelo con esto:
chmod +x monitorizacion_nube/vigilar_y_reiniciar.sh vigilar_memoria.sh vigilar_backup_drive.sh
./monitorizacion_nube/vigilar_y_reiniciar.sh --epochs 1 --batch-size 4 --lr 3e-4

# En paralelo, en segundo plano (mismo comando, no requiere ventana nueva de tmux):
nohup ./monitorizacion_nube/vigilar_memoria.sh 60 > /dev/null 2>&1 &
nohup ./monitorizacion_nube/vigilar_backup_drive.sh drive 14400 > /dev/null 2>&1 &   # opcional, requiere rclone configurado
```

| Script | Qué hace | Por qué importa |
|---|---|---|
| `vigilar_y_reiniciar.sh` | Relanza `entrenamiento/entrenar_nube.py` automáticamente si el proceso muere de forma inesperada (crash, `SIGKILL` externo) — reanuda solo desde el último checkpoint. Se detiene solo si termina limpio, o si hay demasiados reinicios en poco tiempo (señal de un problema persistente, no puntual) | Sin esto, una caída sin explicación (que sí ha pasado en este proyecto) puede pasar horas sin que nadie se entere |
| `vigilar_memoria.sh` | Registra periódicamente el uso real de memoria del **contenedor** (no del host) y de la GPU, en un log independiente | Si el proceso muere sin dejar rastro, este log conserva la tendencia de memoria de los minutos previos |
| `vigilar_backup_drive.sh` | Sube el checkpoint a Google Drive cada cierto tiempo (vía `rclone`), con orden seguro: sube primero, confirma, y solo entonces reemplaza la versión anterior — nunca te deja sin ningún backup si la subida se corta a mitad | Protección adicional si la instancia alquilada desaparece por cualquier motivo |

### La memoria del contenedor no es la que muestra `free -h`

Lección real, no teórica: en instancias alquiladas (vast.ai y similares), `free -h` puede mostrar la memoria del **host físico compartido**, no el límite real que tiene asignado tu contenedor concreto. El número que de verdad importa:

```bash
cat /sys/fs/cgroup/memory.max
```

Compáralo siempre contra esto antes de asumir que tienes margen de sobra — una diferencia real de más del 50% entre ambas cifras ya ha ocurrido en este proyecto.

### Reanudar con un `batch_size` distinto al que se usó para guardar el checkpoint

El checkpoint guarda el número total de pasos previsto (`total_steps`), calculado según el `batch_size` de aquella sesión. Si reanudas con un `batch_size` **distinto**, `motor_entrenamiento.py` detecta el cambio (comparando el `batch_size_efectivo` guardado en el checkpoint) y **recalcula** `total_steps` y el punto de partida, preservando exactamente los mismos tokens ya vistos — sin esto, cambiar el `batch_size` al reanudar haría que el entrenamiento cubriera el doble (o la mitad) de datos de los previstos, sin ningún aviso.

---

## 9. Diagnóstico y pruebas

Herramientas para confirmar que algo funciona **antes** de comprometerse a un proceso largo y costoso.

| Script | Qué mide |
|---|---|
| `test_rope_smoke.py` | Test de humo rápido (segundos): confirma que la arquitectura con RoPE funciona sin errores |
| `test_multi_gpu.py` | Sincronización real de gradientes entre GPUs, antes de lanzar un entrenamiento largo |
| `benchmark_entrenamiento.py` | Velocidad real (tokens/segundo) en tu hardware, probando varios `batch_size` |
| `benchmark_inferencia.py` | Mejora real de la caché KV en generación de texto |
| `diagnostico_corpus_gui.py` | Salud del `.bin` + análisis de qué áreas temáticas tienen más o menos presencia |
| `diagnostico_gui.py` | Perplejidad y salud general del checkpoint ya entrenado |
| `analizar_corpus_open_gui.py` | Progreso de `corpus_open` contra objetivos de 500M/1B/7B/14B/27B, por categoría e idioma |
| `diagnostico_checkpoint.py` | Si el chat responde con texto incoherente, distingue con certeza entre tres causas: el checkpoint no cargó de verdad, un problema del dispositivo acelerado (ver el aviso de MPS más arriba), o un desajuste del tokenizador — antes de que empieces a sospechar que el entrenamiento se perdió |

```bash
python3 chat_y_pruebas/diagnostico_checkpoint.py
```
Mide la pérdida real sobre un texto conocido, **primero en CPU** (que nunca sufre el bug de MPS), para confirmar sin ninguna duda si los pesos del checkpoint están sanos, antes de mirar cualquier otra posible causa.

---

## 10. Mantenimiento del corpus

### `mantenimiento_corpus_gui.py`
```bash
python3 limpieza_y_mantenimiento/mantenimiento_corpus_gui.py
```
Tres pestañas:

- **Versionado** — snapshots con fecha del corpus (se conservan los 5 más recientes), restaurar con backup automático de emergencia antes de tocar nada
- **Vigilancia de reentrenamiento** — compara el corpus actual contra el tamaño que tenía en el último entrenamiento, y recomienda si ya creció lo suficiente como para plantearse reentrenar (nunca lanza nada automáticamente)
- **Incorporar corpus_open** — fusiona el contenido generado con Ollama al corpus principal, con la misma deduplicación exacta + difusa de siempre

### Las mismas tres funciones, por separado y por consola

Si prefieres consola a interfaz gráfica (o quieres automatizarlo, por ejemplo en un script propio), cada pestaña de arriba tiene su equivalente independiente:

```bash
# Versionado -- crear, listar y restaurar snapshots
python3 limpieza_y_mantenimiento/versionar_corpus.py snapshot --nota "antes de mezclar corpus_open"
python3 limpieza_y_mantenimiento/versionar_corpus.py listar
python3 limpieza_y_mantenimiento/versionar_corpus.py restaurar --nombre <nombre_del_snapshot>

# Vigilancia -- ¿ha crecido lo suficiente el corpus como para reentrenar?
python3 limpieza_y_mantenimiento/vigilar_corpus.py
python3 limpieza_y_mantenimiento/vigilar_corpus.py --marcar-entrenado --nota "v1, 3 épocas"

# Incorporar corpus_open al corpus principal
python3 generacion_datos/incorporar_corpus_open.py
```

---

## 11. Usar el modelo

**System prompt automático en todos los puntos de inferencia**: desde el 17 de septiembre, `chat_y_pruebas/chat_interface.py`, `chat_cli.py`, `probar_chat_directo.py`, `probar_checkpoint_preguntas.py`, y `probar_adaptador_lora.py` incluyen automáticamente el mismo system prompt (identidad, idioma, política de honestidad) al inicio de cada conversación — importado como una única constante (`SYSTEM_PROMPT`) desde `modelo.py`, nunca duplicado. No hace falta ninguna configuración para esto, ya viene incluido.

### `chat_y_pruebas/chat_interface.py`
```bash
python3 chat_y_pruebas/chat_interface.py
```
Interfaz de chat completa: gestor de conversaciones (crear/renombrar/eliminar), RAG con documentos adjuntos, hiperparámetros de generación, y **exportación de respuestas a `.txt`** (última respuesta o conversación completa) — útil para guardar código generado directamente como archivo.

### `chat_cli.py` — chat por línea de comandos

```bash
python3 chat_y_pruebas/chat_cli.py
```

Para quien prefiere terminal a interfaz gráfica — sin necesidad de abrir ningún navegador. Reutiliza exactamente la misma lógica de generación que `chat_y_pruebas/chat_interface.py` (mismo formato ChatML, mismo criterio de parada en `<|im_end|>`), con streaming en tiempo real: el texto va apareciendo token a token, no de golpe al terminar.

**Argumentos opcionales**, todos con un valor por defecto razonable si no se especifican:

```bash
python3 chat_y_pruebas/chat_cli.py --temperatura 0.9 --top-k 60 --max-tokens 400
```

| Argumento | Qué controla | Por defecto |
|---|---|---|
| `--temperatura` | Aleatoriedad de las respuestas. Más bajo (ej. 0.2, el valor por defecto desde el 17 de septiembre) = más determinista y factual, menos riesgo de alucinar en un modelo de este tamaño; más alto (ej. 1.0) = más variado, con más riesgo de divagar | `0.2` |
| `--top-k` | Cuántos de los tokens más probables se consideran en cada paso, antes de elegir uno al azar entre ellos | `40` |
| `--max-tokens` | Límite de tokens por respuesta, para no generar indefinidamente si el modelo no encuentra un punto natural de parada | `256` |
| `--device` | Fuerza `cuda`, `mps` o `cpu`. Se detecta solo si no lo indicas. En Mac, usa `--device cpu` si el chat se cierra de golpe con un error de sistema (ver el aviso de MPS en la sección de ajuste fino) | detección automática |

**Comandos dentro de la conversación** (se escriben igual que un mensaje normal, empiezan por `/`):

| Comando | Qué hace |
|---|---|
| `/salir` | Termina la sesión (también funciona `/exit`, `/quit`, o `Ctrl+C`) |
| `/nuevo` | Borra el historial de la conversación actual y empieza de cero, sin cerrar el programa (también `/clear`, `/reset`) |
| `/ayuda` | Vuelve a mostrar esta lista de comandos |

**Cómo se ve una sesión real:**

```
📡 Cargando El Cid v3 en CUDA...
✅ Modelo cargado. (temperatura=0.2, top_k=40, max_tokens=256)

Comandos disponibles:
  /salir   -- termina la conversación
  /nuevo   -- reinicia la conversación (borra el historial en memoria)
  /ayuda   -- muestra este mensaje

Tú: ¿qué es RoPE?
El Cid: RoPE (Rotary Position Embeddings) es la técnica que usa este
modelo para saber la posición de cada token, rotando los vectores de
consulta y clave según su posición en la secuencia...

Tú: /nuevo
🔄 Conversación reiniciada.

Tú: /salir
👋 Hasta luego.
```

El historial se mantiene **solo dentro de la sesión** — al cerrar el programa (o usar `/nuevo`), se pierde; no hay gestor de conversaciones guardadas como en `chat_y_pruebas/chat_interface.py`. Si necesitas guardar conversaciones entre sesiones, exportarlas a `.txt`, o adjuntar documentos con RAG, esa es la diferencia real que justifica usar la interfaz gráfica en vez de esta versión de terminal.

### `probar_chat_directo.py` y `test_chat.py` — la comprobación más rápida posible

```bash
python3 chat_y_pruebas/probar_chat_directo.py
python3 chat_y_pruebas/probar_chat_directo.py --checkpoint cerebro_el_cid_500M_preentrenado_v1.pth
python3 chat_y_pruebas/test_chat.py
```
`probar_chat_directo.py` genera, sin interactividad, sobre cinco preguntas fijas (identidad, capital de Francia, fotosíntesis, aritmética en formato símbolo y en formato palabras) con el system prompt del proyecto incluido — acepta `--checkpoint` para probar cualquier archivo `.pth` (maneja tanto checkpoints de pesos planos como el formato de checkpoint completo de entrenamiento del preentrenado, con las claves `model`/`optimizer`/`step`). `test_chat.py` es la versión mínima de una sola pregunta. Ambos pensados para la comprobación más rápida posible de "¿el modelo carga y responde algo coherente?", justo después de entrenar o ajustar, antes de pasar a una sesión de chat de verdad con `chat_cli.py` o `chat_y_pruebas/chat_interface.py`.

### `exportar_gguf.py`
```bash
python3 exportacion/exportar_gguf.py
```
Exporta el checkpoint entrenado a formato GGUF, para usarlo con llama.cpp u Ollama fuera de este proyecto.

---

## 12. Panel de control unificado

### `panel_control_gui.py`
```bash
python3 panel_control_gui.py
```
Un único punto de entrada a **51 herramientas** del proyecto (con interfaz web y de consola), organizadas por etapa del flujo de trabajo. Cada herramienta con interfaz web se lanza como su propio proceso en un puerto fijo, y se abre en una pestaña nueva ya cargada; las herramientas de consola aparecen con su comando exacto, listo para copiar.

Pensado especialmente para que alguien nuevo en el proyecto (un compañero de equipo) pueda usarlo sin conocer cada script por separado:
- **"⭐ Accesos rápidos" como primera pestaña** — los pasos que se usan a diario en la fase actual del proyecto (chat, generar dataset, verificar, importar, ajuste fino), sin tener que buscar entre el resto
- **El resto, en una pestaña por categoría** — cada pestaña lleva su propio icono y, al abrirla, una explicación de para qué sirve esa ETAPA completa (no solo qué hace cada herramienta suelta) antes de la lista
- **Icono propio por herramienta** — para reconocer de un vistazo qué hace cada una, sin tener que leer el nombre completo

### `limpiar_corpus_open_gui.py` y `resumen_calidad_modelos_gui.py` — dos piezas que faltaban

```bash
python3 limpieza_y_mantenimiento/limpiar_corpus_open_gui.py
```
Revisa TODO lo generado en `datos/carpetas_datos/corpus_open/` de una vez: duplicados entre archivos (exactos y por similitud, con una ventana de comparación más ancha que la del dataset SFT -- apropiada para textos largos de varios cientos de palabras), idioma, longitud mínima (generaciones truncadas o fallidas), y un aviso (sin descartar automáticamente) si el texto empieza con un prefacio genérico de asistente ("Aquí tienes un texto sobre..."). Los archivos problemáticos se **mueven** (nunca se borran) a `datos/carpetas_datos/corpus_open_descartado/`. No incorpora nada al corpus principal -- eso sigue siendo un paso aparte.

```bash
python3 chat_y_pruebas/resumen_calidad_modelos_gui.py
```
Versión visual de `resumen_calidad_modelos.py`: misma lectura de `log_calidad_modelos.csv` y el mismo cálculo de tasa de éxito por modelo, pero como una gráfica de barras en vez de una tabla de texto en consola -- para decidir de un vistazo qué modelos locales conviene seguir usando y cuáles descartar de la rotación.

---

## 13. Paneles independientes de contribución abierta

Dos paneles **separados** de `panel_control_gui.py`, pensados para que cualquiera pueda contribuir material al proyecto -- generando y limpiando contenido con Ollama -- sin necesitar acceso al resto del proyecto ni tocar el corpus o el dataset principal ya en uso. **Ninguno de los dos incorpora ni importa nada** a ningún archivo consolidado -- ese paso queda deliberadamente aparte, a cargo de quien mantiene el proyecto.

### `panel_corpus_open_gui.py` — generar material para el corpus

```bash
python3 limpieza_y_mantenimiento/panel_corpus_open_gui.py
```
Cuatro herramientas: generar contenido original con Ollama (interfaz y consola, incluido el modo por secciones para libros más largos), limpiar y verificar lo generado (`limpiar_corpus_open_gui.py`), y ver el progreso acumulado frente al objetivo Chinchilla-óptimo. Al terminar, `datos/carpetas_datos/corpus_open/` queda con archivos `.txt` ya verificados, listos para compartir.

### `panel_open_dataset_gui.py` — generar material para el dataset de ajuste fino

```bash
python3 limpieza_y_mantenimiento/panel_open_dataset_gui.py
```
Tres herramientas: generar ejemplos P:/R:/--- con Ollama, limpiar y verificar lo generado (`verificar_carpeta_generada.py`, que produce `dataset_carpeta_verificada_limpio.txt`), y comparar la calidad entre modelos locales. Al terminar, tendrás un archivo `.txt` ya verificado, listo para compartir -- nunca se crea ni se toca ningún `.jsonl` final.

Ambos paneles reutilizan la misma arquitectura de lanzamiento por subprocesos que `panel_control_gui.py` (puertos fijos, detección de procesos huérfanos, enlaces reales en vez de ventanas emergentes), en puertos que no colisionan con los del panel principal aunque los tres estén abiertos a la vez.


---

## 14. Estructura de carpetas

**Reorganizado en carpetas funcionales en diciembre de 2026** — antes todos los scripts vivían sueltos en la raíz; ahora están agrupados por etapa del flujo de trabajo. `modelo.py`, `lora.py` y `panel_control_gui.py` se quedan en la raíz porque casi todo lo demás los importa, o porque son el punto de entrada:

```
├── modelo.py                          # Arquitectura -- incluye SYSTEM_PROMPT centralizado
├── lora.py                            # Módulo LoRA: LoRALinear, aplicar_lora, guardar/cargar adaptador
├── panel_control_gui.py               # Panel de control con las ~51 herramientas (incluye entrenamiento LoRA)
│
├── cerebro_el_cid_500M.pth            # Checkpoint ACTIVO -- el que cargan todas las herramientas (no se distribuye en el repo; lo genera tu propio entrenamiento)
├── cerebro_el_cid_500M_preentrenado_v1.pth     # Copia MANUAL recomendada, justo tras el preentrenamiento -- el punto limpio desde el que partir en cada ajuste fino
├── cerebro_el_cid_500M_ajustefino_v1.pth       # Copia MANUAL opcional, tras cada ronda de ajuste fino
│
├── entrenamiento/                     # Pre-entrenamiento, ajuste fino, LoRA, benchmarks y tests de humo
│   ├── motor_entrenamiento.py         # Motor de entrenamiento compartido entre entrenar_gui.py y entrenar_nube.py
│   ├── entrenar_gui.py / entrenar_nube.py
│   ├── finetune_gui.py / finetune_lora_gui.py
│   ├── benchmark_entrenamiento.py / benchmark_inferencia.py
│   ├── test_rope_smoke.py / test_lora_smoke.py / test_multi_gpu.py
│   ├── extraer_rope.py
│   └── preguntas_prueba_fijas.py
│
├── generacion_datos/                  # Generar corpus y ejemplos SFT con IA local (Ollama), e incorporar fuentes externas
│   ├── generar_corpus_ollama.py / _gui.py
│   ├── generar_dataset_ollama_gui.py
│   ├── generar_conversaciones_largas_ollama.py / _gui.py
│   ├── crear_dataset_grande.py / crear_dataset_segunda_pasada.py
│   ├── ampliar_dataset_txt_gui.py
│   ├── descargar_convertir_oasst.py / descargar_dataset_hf.py
│   ├── incorporar_conversaciones_largas.py / _gui.py / incorporar_corpus_open.py
│   └── añadir_system_prompt.py
│
├── limpieza_y_mantenimiento/          # Preparar/verificar/reparar el corpus, limpiar y versionar datasets
│   ├── preparar_corpus_bin.py / verificar_bin.py / reparar_bin.py
│   ├── detectar_pdfs_invalidos.py / auditar_duplicados_corpus.py
│   ├── limpiar_dataset_sft.py / limpiar_idioma_dataset.py / limpiar_identidad_residual.py / limpiar_thought_datasets.py
│   ├── verificar_dataset_sft.py / verificar_carpeta_generada.py
│   ├── verificar_diversidad_redaccion.py / _gui.py / podar_dataset_redundante.py
│   ├── analizar_temas_dataset_gui.py / analizar_corpus_open_gui.py / diagnostico_corpus_gui.py
│   ├── mantenimiento_corpus_gui.py / versionar_corpus.py / vigilar_corpus.py
│   ├── panel_corpus_open_gui.py / panel_open_dataset_gui.py   # paneles independientes de contribución abierta
│   ├── organizar_datasets.sh / limpiar_proyecto.sh
│   └── limpiar_corpus_open_gui.py
│
├── chat_y_pruebas/                    # Usar el modelo y comparar checkpoints/adaptadores
│   ├── chat_interface.py / chat_cli.py / chat_cli_lora.py
│   ├── probar_chat_directo.py / test_chat.py / test_terminal_vivo.py
│   ├── probar_checkpoint_preguntas.py / probar_adaptador_lora.py
│   ├── comparar_checkpoints.py / diagnostico_checkpoint.py / diagnostico_gui.py
│   └── resumen_calidad_modelos.py / _gui.py
│
├── exportacion/
│   └── exportar_gguf.py               # Exporta a GGUF para llama.cpp / Ollama
│
├── monitorizacion_nube/                # Vigilancia de un entrenamiento largo en una GPU alquilada
│   ├── vigilar_y_reiniciar.sh
│   ├── vigilar_memoria.sh
│   └── vigilar_backup_drive.sh
│
├── docs/                               # Esta guía y el resto de documentación
│
└── datos/                              # Todo lo que es dato, no código -- agrupado aquí en la reorganización de diciembre de 2026
    ├── datasets/                       # Estructura por destino de entrenamiento
    │   ├── sft/
    │   │   └── profesor_dataset_sft_generalista.jsonl   # Dataset para AJUSTE FINO COMPLETO -- solo comportamiento general
    │   ├── lora/
    │   │   ├── identidad/dataset_lora_identidad.jsonl
    │   │   ├── honestidad/dataset_lora_honestidad.jsonl
    │   │   └── experto_llms/dataset_lora_experto_llms.jsonl
    │   ├── raw_txt/                   # Lotes .txt generados, pendientes de importar
    │   └── originales/                # Archivos originales sin separar (referencia histórica)
    │
    ├── adaptadores/                    # Adaptadores LoRA entrenados
    │   ├── adaptador_identidad.pth     # Pocos MB -- solo los tensores lora_A/lora_B, nunca el modelo completo
    │   ├── adaptador_honestidad.pth
    │   └── adaptador_experto_llms.pth
    │
    ├── bancos_de_temas/                # Bancos de temas .txt para generar_dataset/_corpus_ollama_gui.py
    │   ├── bancos_temas_cotidiano.txt
    │   ├── bancos_temas_historia_cultura.txt
    │   ├── bancos_temas_ciencia_aplicada.txt
    │   ├── bancos_temas_psicologia.txt
    │   ├── bancos_temas_llms.txt
    │   ├── bancos_temas_programacion.txt
    │   └── bancos_temas_mixto.txt
    │
    ├── cache_y_datasets/
    │   ├── datos_entrenamiento.bin     # Corpus tokenizado
    │   ├── indice_dedup.db             # Índice de deduplicación del corpus
    │   ├── indice_dedup_sft*.db        # Índices de deduplicación del dataset SFT, uno por archivo de destino
    │   ├── estado_entrenamiento.json   # Marcador del vigilante de reentrenamiento
    │   ├── log_calidad_modelos.csv     # Una fila por cada tanda generada con Ollama -- para resumen_calidad_modelos.py
    │   ├── registro_temas_dataset.json # Cuántas veces se ha generado cada tema -- para la rotación automática
    │   ├── dataset_logs/               # Logs completos a archivo, uno por ejecución, con marca de tiempo
    │   └── versiones_corpus/           # Snapshots del corpus
    │
    ├── carpetas_datos/
    │   ├── libros_nuevos/              # Cola de PDF/TXT pendientes
    │   ├── libros_aprendidos/          # Ya incorporados
    │   ├── libros_invalidos/           # Descartados por detectar_pdfs_invalidos.py
    │   ├── corpus_open/                # Generado con Ollama, sin incorporar aún
    │   ├── corpus_open_descartado/     # Movidos por limpiar_corpus_open_gui.py
    │   ├── corpus_open_incorporado/    # Ya incorporado al corpus principal
    │   └── dataset_generado/           # Ejemplos SFT generados con Ollama
    │
    ├── pruebas_preguntas/              # Salida de probar_checkpoint_preguntas.py, una por ejecución
    ├── respuestas_exportadas/          # Exportaciones desde chat_interface.py
    ├── dataset_carpeta_verificada_limpio.txt  # Salida de verificar_carpeta_generada.py, lista para importar
    ├── historial_chats.db / historial_chats.json   # Conversaciones guardadas de chat_interface.py
    │
    ├── entrenamiento_log.txt           # Log del entrenamiento (vigilar_y_reiniciar.sh)
    ├── memoria_log.txt                 # Log de memoria (vigilar_memoria.sh)
    └── backup_drive_log.txt            # Log de backups a Drive (vigilar_backup_drive.sh)
```

Los dos checkpoints con `_v1` en el nombre **no los crea ningún script automáticamente** — son una convención manual (una simple orden `cp`) que conviene seguir para no perder el rastro entre el modelo recién preentrenado y los distintos resultados de ajuste fino. Ver la sección 7 para el flujo completo, y la sección "7 bis. LoRA" para qué dataset va a cada carpeta.

Nota sobre rutas de ejecución: todos los scripts esperan ejecutarse con la **raíz del proyecto como referencia**, aunque ya no estén sueltos en ella — es decir, lánzalos como `python3 entrenamiento/entrenar_gui.py`, no entrando primero a la carpeta `entrenamiento/` y ejecutando `python3 entrenar_gui.py` desde dentro. `panel_control_gui.py` siempre los lanza así internamente, así que si usas el panel no tienes que pensar en esto.



---

## 15. Solución de problemas comunes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError` al lanzar un script | Falta una dependencia | `pip install <paquete> --break-system-packages` |
| Error de telemetría de Gradio en consola | Incompatibilidad conocida de Gradio 6.x con pandas | Ya mitigado con `analytics_enabled=False` en todos los scripts del proyecto |
| Pestaña del panel de control en blanco | El servidor del proceso hijo aún no había arrancado | Pulsa "Preparar" y espera el mensaje "✅ lista" antes de pulsar "Abrir" |
| Panel de control muestra la herramienta equivocada | Proceso huérfano de una sesión anterior ocupando el puerto | `lsof -ti:<puerto> \| xargs kill -9`, luego vuelve a pulsar "Preparar" |
| `.bin` con tamaño impar | Corte a mitad de una escritura | `python3 limpieza_y_mantenimiento/reparar_bin.py` |
| Entrenamiento se detiene con "NaN/Inf detectado" | Learning rate demasiado alto, o dato problemático en el batch | Baja el learning rate; revisa el dataset si persiste |
| Ollama no responde ("No se pudo conectar") | El servicio de Ollama no está corriendo | `ollama serve` en una terminal aparte |
| `free -h` muestra mucha más RAM de la que realmente tienes disponible | En instancias alquiladas, `free -h` puede mostrar la memoria del host físico compartido, no el límite real del contenedor | `cat /sys/fs/cgroup/memory.max` — esa es la cifra real |
| El proceso de entrenamiento desaparece sin ningún error ni traceback | Muy probablemente un `SIGKILL` externo (OOM-killer del host u otro motivo fuera del contenedor) — no se puede capturar desde Python por diseño | Lanza con `vigilar_y_reiniciar.sh` en vez de `entrenamiento/entrenar_nube.py` directamente, para que se recupere solo; revisa `memoria_log.txt` si tenías `vigilar_memoria.sh` corriendo |
| `OutOfMemoryError` justo al reanudar un checkpoint (aunque el benchmark decía que el `batch_size` cabía de sobra) | El benchmark mide con un optimizador recién creado; reanudar carga el estado real del optimizador, que ocupa memoria adicional real (~el doble de los pesos) | Prueba con un `batch_size` menor; si el error ocurre durante "Comparando fp32 vs bf16", confirma que tienes la versión de `motor_entrenamiento.py` que mueve esa copia de seguridad a RAM en vez de dejarla en VRAM |
| Al pulsar `Ctrl+B` y luego `C` dentro de `tmux`, se corta la conexión SSH en vez de abrir una ventana nueva | Se mantuvo `Ctrl` pulsado durante ambas teclas, enviando `Ctrl+C` (interrupción) en vez de prefijo + `C` | Suelta `Ctrl` por completo después de `Ctrl+B`, y pulsa `C` sola. Alternativa que evita el problema: `nohup ./script.sh > /dev/null 2>&1 &` en la misma ventana, sin necesitar ninguna ventana nueva |
| El chat o el ajuste fino se cierran de golpe con `bus error` o `segmentation fault` en Mac | Bug real y documentado de PyTorch en el backend MPS de Apple Silicon con este modelo (parece depender de la longitud de la secuencia: falla con longitudes variables, funciona con exactamente 1024 tokens fijos) — no es nada que hayas hecho mal | Relanza con `--device cpu` (`chat_cli.py`) o `EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_gui.py` — más lento, pero fiable. Usa `diagnostico_checkpoint.py` si quieres confirmar primero que el checkpoint en sí está sano |
| `resumen_calidad_modelos.py` dice que no encuentra ningún log | Todavía no se ha generado ninguna tanda con `generacion_datos/generar_dataset_ollama_gui.py` desde que existe esta función | Genera al menos una tanda primero — el log (`log_calidad_modelos.csv`) se crea automáticamente en la primera generación, no antes |

---

*Documentación mantenida junto al código — cualquier cambio en un script debería reflejarse aquí en la misma sesión de trabajo en que se hace.*
