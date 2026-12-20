# El Cid v3 — Guía de Entrenamiento, Ajuste Fino y Reentrenamiento

Esta guía se centra en **decisiones y peligros**, no en el manejo de cada herramienta (para eso está la Guía de Usuario). Cubre: qué diferencia real hay entre preentrenar, ajustar y reentrenar; cómo afecta cada uno al modelo; qué hacer cuando el corpus crece; los errores graves más comunes; y cómo decidir si conviene reentrenar con más corpus o si basta con ajuste fino.

## Tabla de contenidos

1. [Los tres procesos, sin confundirlos](#1-los-tres-procesos-sin-confundirlos)
1b. [LoRA — un cuarto proceso, distinto de los otros tres](#lora-adaptadores-de-bajo-rango--nuevo-17-de-septiembre-de-2026)
2. [Cómo afecta cada proceso al modelo por dentro](#2-cómo-afecta-cada-proceso-al-modelo-por-dentro)
3. [Qué hacer cuando el corpus (.bin) crece](#3-qué-hacer-cuando-el-corpus-bin-crece)
4. [Errores graves más comunes](#4-errores-graves-más-comunes)
5. [Cómo se corrompe un modelo (y cómo el proyecto ya te protege)](#5-cómo-se-corrompe-un-modelo-y-cómo-el-proyecto-ya-te-protege)
6. [Fiabilidad de un entrenamiento largo en la nube](#6-fiabilidad-de-un-entrenamiento-largo-en-la-nube)
7. [¿Reentrenar con más corpus, o solo ajuste fino?](#7-reentrenar-con-más-corpus-o-solo-ajuste-fino)
8. [Un obstáculo real en Mac: el bug de MPS](#8-un-obstáculo-real-en-mac-el-bug-de-mps)
9. [Checklist de seguridad antes de cualquier entrenamiento](#9-checklist-de-seguridad-antes-de-cualquier-entrenamiento)
10. [Resumen de decisión rápida](#10-resumen-de-decisión-rápida)

---

## 1. Los tres procesos, sin confundirlos

Es fácil mezclar estos tres términos porque técnicamente los tres "entrenan" el modelo — pero enseñan cosas distintas, con costes y riesgos distintos.

| Proceso | Qué hace | Punto de partida | Coste típico |
|---|---|---|---|
| **Preentrenamiento** | Construye el conocimiento base desde cero: vocabulario, gramática, hechos, patrones del lenguaje | Pesos aleatorios | Días, GPU alquilada |
| **Reentrenamiento (continuar preentrenamiento)** | Amplía el conocimiento base con corpus nuevo, sin empezar de cero | Checkpoint ya preentrenado | Horas a días, según cuánto corpus nuevo haya |
| **Ajuste fino completo (SFT)** | Enseña comportamiento GENERAL: cómo responder, cuándo preguntar, qué tono usar | Checkpoint ya preentrenado (o reentrenado) | Minutos a horas |
| **LoRA** *(nuevo, 17 sept. 2026)* | Añade un comportamiento ESPECÍFICO y aislado (identidad, honestidad, un dominio de conocimiento), sin tocar los pesos base | Checkpoint ya ajustado con SFT completo | Minutos — adaptador de pocos MB, no un checkpoint completo |

**La confusión más peligrosa**: tratar un reentrenamiento (más corpus, más conocimiento) como si fuera un ajuste fino (comportamiento), o viceversa. Usar el learning rate de un ajuste fino para reentrenar con mucho corpus nuevo apenas cambia nada; usar el learning rate de un preentrenamiento para un ajuste fino puede destruir de golpe el comportamiento ya aprendido.

**La confusión más peligrosa con LoRA específicamente**: mezclar varios comportamientos distintos (por ejemplo, identidad y honestidad) en el dataset de un mismo adaptador. LoRA protege el modelo base de contaminación cruzada entre entrenamientos distintos — pero no protege un único adaptador de contaminarse *internamente* si su propio dataset mezcla objetivos. Un adaptador, un comportamiento, siempre.

---

## 2. Cómo afecta cada proceso al modelo por dentro

### Preentrenamiento
Modifica **todos** los pesos del modelo de forma sustancial, empezando desde valores aleatorios. No hay "conocimiento previo" que proteger — no existe riesgo de destruir nada, porque no hay nada todavía que conservar.

### Reentrenamiento (continuar preentrenamiento con corpus nuevo)
Modifica los pesos **partiendo de un estado ya útil**. Aquí sí hay algo que proteger: el conocimiento y el comportamiento ya presentes en el checkpoint. Dos riesgos reales:

- **Learning rate demasiado alto para esta fase**: si se usa el mismo pico de LR que en el preentrenamiento original, el modelo puede "olvidar" de golpe una fracción notable de lo ya aprendido antes de que el nuevo corpus termine de compensarlo.
- **Composición del corpus nuevo muy distinta a la anterior**: si el corpus que ya tenías era, por ejemplo, 60% narrativa y 40% código, y el corpus nuevo que añades es 90% código, el modelo puede desplazar su comportamiento general hacia el código de forma más marcada de lo que esperarías, simplemente porque en esa sesión de entrenamiento el código domina el gradiente.

### Ajuste fino (SFT)
Modifica los pesos de forma **mucho más sutil y dirigida** — normalmente con un learning rate uno o dos órdenes de magnitud menor que el del preentrenamiento, y sobre muchísimos menos ejemplos. El objetivo no es añadir conocimiento nuevo, es *redirigir* comportamiento sobre el conocimiento que ya existe. Por eso un ajuste fino mal hecho (learning rate demasiado alto, demasiadas épocas) no "no aprende" — **sobreajusta**: el modelo memoriza los ejemplos concretos del dataset SFT en vez de generalizar el comportamiento que esos ejemplos pretendían enseñar.

### LoRA (adaptadores de bajo rango) — nuevo, 17 de septiembre de 2026

A diferencia de los tres procesos anteriores, LoRA **no modifica los pesos originales en absoluto**. Congela el modelo entero, y añade, en paralelo a capas concretas, un par de matrices pequeñas y nuevas que sí se entrenan:

```
salida = capa_original_CONGELADA(x) + (B @ A @ x) * (alpha / r)
```

Como los pesos base nunca se tocan, un adaptador LoRA **no puede sufrir catastrophic forgetting sobre el modelo base** — estructuralmente, no hay forma de que el entrenamiento de un adaptador borre nada de lo que el modelo ya sabía, porque esos pesos ni siquiera reciben gradiente. Esto lo hace especialmente adecuado para anclar un comportamiento concreto y aislado (identidad, un hecho fijo) sin el riesgo que tiene el ajuste fino completo de que ese comportamiento "contagie" su estilo a otras partes del modelo.

**Lo que LoRA no resuelve por sí solo**: si el dataset de un único adaptador mezcla varios comportamientos distintos, el contagio de estilo puede seguir ocurriendo *dentro* de ese adaptador, aunque el modelo base esté protegido. La protección es contra contaminación *entre* entrenamientos distintos, no contra mezclar mal el contenido de uno solo.

---

## 3. Qué hacer cuando el corpus (.bin) crece

Esta es la pregunta que más confusión genera en la práctica. El corpus (`datos_entrenamiento.bin`) no deja de crecer nunca del todo — sigues añadiendo libros, generando contenido con Ollama, incorporando `corpus_open`. La pregunta real es: **¿cuándo ese crecimiento justifica volver a entrenar, y de qué forma?**

### Las dos opciones reales

**Opción A — Reentrenar desde cero con el corpus completo actualizado.**
Más caro (pagas de nuevo por todos los tokens, no solo los nuevos), pero más "limpio": el modelo ve el corpus completo en un único proceso de entrenamiento coherente, sin artefactos de haber aprendido en dos sesiones separadas.

**Opción B — Continuar el checkpoint existente, entrenando solo (o principalmente) con los tokens nuevos.**
Mucho más barato (solo pagas por lo nuevo), pero con los riesgos ya descritos en la sección 2 (learning rate, desequilibrio de composición). Requiere más cuidado.

### Cuándo el crecimiento ya es suficiente para plantearse algo

El proyecto incluye `vigilar_corpus.py` (y su versión con interfaz, dentro de `mantenimiento_corpus_gui.py`) precisamente para esta pregunta: compara el tamaño actual del corpus contra el que tenía en el último entrenamiento registrado, y avisa cuando el crecimiento supera un umbral (500 millones de tokens nuevos por defecto, ajustable). **Nunca lanza nada automáticamente** — solo informa. La decisión de si merece la pena sigue siendo tuya.

```bash
python3 limpieza_y_mantenimiento/vigilar_corpus.py
python3 limpieza_y_mantenimiento/vigilar_corpus.py --umbral 1000000000   # umbral personalizado
```

### Qué comprobar ANTES de decidir

1. **¿Cuánto ha crecido en proporción, no solo en tokens absolutos?** 500M tokens nuevos sobre un corpus de 1.000M es un cambio enorme; sobre uno de 13.000M es un cambio marginal.
2. **¿La composición del corpus nuevo es parecida a la del corpus anterior?** Usa `diagnostico_corpus_gui.py` (análisis temático) y `analizar_corpus_open_gui.py` (por categoría e idioma) para comparar. Si el nuevo contenido está muy desequilibrado hacia un tema o idioma, considera reequilibrarlo antes de entrenar, no después.
3. **¿El corpus nuevo pasó por deduplicación de verdad?** Si añadiste contenido sin pasar por `limpieza_y_mantenimiento/preparar_corpus_bin.py` o `incorporar_corpus_open.py` (que sí deduplican), podrías estar a punto de entrenar con contenido duplicado, lo que sesga el aprendizaje hacia ese contenido repetido sin que lo notes.

### Recomendación práctica

- **Crecimiento menor al 10-15% del corpus total**: probablemente no compensa el coste de un reentrenamiento completo. Guarda el crecimiento para la próxima vez.
- **Crecimiento del 15-30%, composición similar**: continuar el checkpoint existente (Opción B) con un learning rate notablemente más bajo que el del entrenamiento original (una fracción del pico original, no el mismo valor) es razonable.
- **Crecimiento superior al 30%, o composición muy distinta**: mejor considerar un reentrenamiento desde cero (Opción A) con el corpus completo, para evitar artefactos de aprendizaje en dos fases muy desiguales.

Ninguno de estos umbrales es una ley física — son puntos de partida razonables. La única forma fiable de confirmarlo es medir: comparar la perplejidad del modelo (`diagnostico_gui.py`) antes y después, y no solo confiar en la intuición.

---

## 4. Errores graves más comunes

| Error | Qué provoca | Cómo evitarlo |
|---|---|---|
| Learning rate demasiado alto | Pérdida se dispara a NaN/Inf; el entrenamiento diverge en vez de converger | Empieza conservador; usa `benchmark_entrenamiento.py` y observa la curva de pérdida en los primeros pasos antes de comprometerte a un entrenamiento largo |
| Reentrenar sin bajar el learning rate respecto al preentrenamiento original | El modelo puede "olvidar" de golpe una fracción notable de lo ya aprendido | Usa un LR claramente menor al pico original cuando continúes un checkpoint existente |
| Ajuste fino con demasiados ejemplos o demasiadas épocas | Sobreajuste: el modelo memoriza el dataset SFT en vez de generalizar el comportamiento | Sigue las cifras orientativas por tamaño de modelo (ver Guía de Usuario); prueba el modelo tras cada tanda |
| Encadenar una ronda de ajuste fino sobre el resultado de otra, sin restaurar el checkpoint preentrenado limpio primero | Olvido catastrófico: cada ronda puede borrar parte de lo aprendido en la anterior, en vez de sumar | Guarda una copia con nombre propio nada más terminar el preentrenamiento (`cerebro_el_cid_500M_preentrenado_v1.pth`), y restáurala antes de **cada** ronda nueva de ajuste fino — ver sección 5 |
| No verificar el corpus antes de entrenar | El entrenamiento puede fallar a mitad, o aprender de datos corruptos sin ningún aviso | `verificar_bin.py` antes de cualquier entrenamiento largo |
| No hacer benchmark antes de comprometerse a un `batch_size` | Quedarse sin memoria a mitad de un entrenamiento de días | `benchmark_entrenamiento.py` primero, siempre |
| Sobrescribir el checkpoint sin copia de seguridad | Pérdida irrecuperable de días de cómputo real | Ya resuelto por diseño: `motor_entrenamiento.py` y `entrenamiento/finetune_gui.py` hacen backup automático antes de cualquier guardado que sobrescriba algo |
| Cambiar la arquitectura (por ejemplo, `vocab_size`) sin plan de migración | El checkpoint deja de ser compatible con el código actual | Cualquier cambio de arquitectura debe tratarse como un modelo nuevo, no como una continuación |
| Mezclar corpus de calidad muy dispar sin deduplicar | El modelo memoriza ruido o contenido de baja calidad de forma desproporcionada | Usa siempre las herramientas de ingesta del proyecto (con deduplicación exacta + difusa integrada), nunca copies texto directamente al `.bin` por fuera de ellas |

---

## 5. Cómo se corrompe un modelo (y cómo el proyecto ya te protege)

Un checkpoint se puede corromper de tres formas principales — y el proyecto tiene una defensa específica para cada una:

**1. Corte a mitad de un guardado.**
Si el proceso se interrumpe (corte de luz, cierre accidental, `Ctrl+C` mal ubicado) justo mientras se escribe el archivo del modelo, el resultado puede ser un archivo incompleto e inutilizable.
*Defensa*: escritura atómica en todos los guardados — el modelo se escribe primero en un archivo temporal, y solo se sustituye el archivo real si la escritura se completó entera. Un corte a mitad nunca deja el archivo bueno a medias.

**2. Guardar pesos dañados por un entrenamiento inestable.**
Si la pérdida se vuelve un valor no numérico o infinito y el proceso sigue guardando checkpoints como si nada, el modelo bueno anterior queda sobrescrito por pesos inservibles.
*Defensa*: detección activa de NaN/Inf en cada paso — si ocurre, el siguiente guardado se **omite por completo** en vez de sobrescribir el último checkpoint válido.

**3. Sobrescribir sin posibilidad de volver atrás.**
Incluso sin ningún error técnico, un entrenamiento o ajuste fino que simplemente "sale peor" (el modelo responde peor que antes) es un problema si no queda ninguna copia del estado anterior.
*Defensa*: copia de seguridad automática antes de cualquier operación que sobrescriba el checkpoint — tanto en el ajuste fino (backup con marca de tiempo antes de empezar) como en el preentrenamiento (backup rotativo antes de cada guardado periódico).

**4. Encadenar rondas de ajuste fino sin restaurar el punto limpio.**
`entrenamiento/finetune_gui.py` carga y **sobrescribe** el mismo archivo de checkpoint. Si ya hiciste una ronda de ajuste fino y lanzas otra directamente encima (con un dataset distinto, por ejemplo), no estás partiendo del modelo recién preentrenado — estás partiendo del resultado de la ronda anterior. Esto puede causar **olvido catastrófico**: el modelo pierde parte de lo aprendido en la primera ronda mientras se ajusta a la segunda, en vez de acumular ambas.
*Defensa*: no es automática, es una convención a seguir — guarda el checkpoint recién preentrenado con un nombre propio (`cp cerebro_el_cid_500M.pth cerebro_el_cid_500M_preentrenado_v1.pth`), y antes de **cada** ronda de ajuste fino nueva, restaura esa copia limpia (`cp cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth`) antes de lanzar `entrenamiento/finetune_gui.py`. Cada ronda debería ver el dataset SFT completo y acumulado de una sola vez, no ir apilándose sobre la ronda anterior.

Estas cuatro defensas ya están integradas en `motor_entrenamiento.py` y `entrenamiento/finetune_gui.py` — salvo la cuarta, que depende de que sigas la convención de restaurar antes de cada ronda, ya que ningún script puede saber por sí solo si "esto es una ronda nueva" o "esto es continuar la anterior a propósito".

---

## 6. Fiabilidad de un entrenamiento largo en la nube

Un preentrenamiento real corre durante días, sin supervisión constante. Esta sección recoge lecciones aprendidas de verdad, no anticipadas de antemano — incluida una caída sin explicación clara que costó una jornada completa de investigación.

### El límite de memoria real no es el que muestra `free -h`

En una instancia alquilada, `free -h` puede mostrar la memoria del **host físico compartido**, no el límite que tu contenedor concreto tiene asignado — pueden diferir en más del 50%. Antes de asumir que tienes margen de sobra:

```bash
cat /sys/fs/cgroup/memory.max
```

Esa es la cifra real. Compárala contra lo que necesita el corpus completo cargado en memoria (aproximadamente su tamaño en disco) más un margen razonable, no contra el total que muestra `free -h`.

### Un benchmark mide las condiciones que le diste, no necesariamente las reales

`benchmark_entrenamiento.py` mide velocidad y memoria con un optimizador **recién creado**. Reanudar un checkpoint real carga el **estado real** del optimizador (momento + varianza de AdamW), que ocupa memoria adicional real — aproximadamente el doble del tamaño de los pesos del modelo. Un `batch_size` que el benchmark confirma con margen de sobra puede quedarse sin memoria al reanudar, precisamente por esta diferencia. Dos capas de esto ya han causado fallos reales en este proyecto:

1. **El propio reanudado**: el optimizador cargado necesita memoria que el benchmark nunca midió.
2. **La medición de precisión (bf16 vs fp32) al arrancar**: por diseño, guarda una copia de seguridad del modelo y el optimizador antes de medir, para poder deshacer los pasos de prueba después. Si esa copia se queda en la GPU (en vez de moverse a RAM del sistema), duplica temporalmente la memoria de pesos + optimizador — con un optimizador real cargado, eso puede ser justo lo que agota la VRAM. Ya corregido en `motor_entrenamiento.py`, pero vale la pena entender el porqué si aparece de nuevo con un modelo más grande.

### Cambiar el `batch_size` al reanudar un checkpoint

El checkpoint guarda `total_steps`, calculado según el `batch_size` con el que se guardó. Reanudar con un `batch_size` **distinto** sin más recalcularía mal cuánto corpus cubre el entrenamiento restante — hasta el doble o la mitad de los datos previstos, sin ningún aviso. `motor_entrenamiento.py` detecta el cambio (comparando `batch_size_efectivo`) y recalcula el punto de partida preservando los mismos tokens ya vistos. Si reanudas un checkpoint **guardado antes de esta protección** (sin el campo `batch_size_efectivo`), la detección no puede activarse — en ese caso concreto, lo más seguro es mantener el mismo `batch_size` que se usó para crearlo.

### Cuando el proceso muere sin dejar ningún rastro

Un `SIGKILL` externo (el OOM-killer del host físico compartido, u otra intervención fuera del contenedor) **no se puede capturar desde ningún programa Python** — el proceso desaparece sin traceback, sin mensaje, sin excepción. Investigar la causa exacta desde dentro de un contenedor restringido puede no dar una respuesta definitiva (`dmesg` suele estar bloqueado; el contador de OOM del propio contenegor puede marcar cero si la causa fue externa a él). Ante esta incertidumbre, la protección real no es "encontrar la causa exacta" — es la recuperación automática:

```bash
./monitorizacion_nube/vigilar_y_reiniciar.sh --epochs 1 --batch-size 4 --lr 3e-4
```

Relanza `entrenamiento/entrenar_nube.py` solo si muere de forma inesperada (nunca si termina limpio o si se interrumpe a propósito con `Ctrl+C`), reanudando siempre desde el último checkpoint. Se detiene por sí mismo si hay demasiados reinicios en poco tiempo, para no seguir gastando cómputo de pago en un problema persistente sin que nadie se entere.

En paralelo, `vigilar_memoria.sh` deja un registro independiente del uso real de memoria (contenedor y GPU) — si el proceso vuelve a morir sin rastro, al menos queda la tendencia de los minutos previos, no un silencio total.

### Copia de seguridad fuera de la instancia

Si la instancia alquilada desapareciera por cualquier motivo, el checkpoint local (con sus propias protecciones) no sirve de nada. `vigilar_backup_drive.sh` sube el checkpoint a Google Drive cada cierto tiempo, con orden seguro (sube primero, confirma, y solo entonces reemplaza la versión anterior) — nunca te deja sin ningún backup válido si la subida se corta a mitad.

---

## 7. ¿Reentrenar con más corpus, o solo ajuste fino?

Esta pregunta se responde mirando **qué tipo de problema** se quiere resolver, no cuánto corpus nuevo hay disponible.

| Si el problema es... | La solución es... | Por qué |
|---|---|---|
| El modelo no conoce un tema o dominio concreto | Más corpus (reentrenamiento) | Es un problema de conocimiento, no de comportamiento |
| El modelo conoce el tema pero explica mal, no sigue instrucciones, o el tono no es el adecuado | Ajuste fino completo | Es un problema de comportamiento GENERAL sobre conocimiento que ya existe |
| El modelo inventa datos en vez de admitir que no sabe | LoRA de honestidad, dataset propio y aislado | Desde el 17 de septiembre: es un comportamiento específico y acotado, mejor aislado en su propio adaptador que mezclado en el ajuste fino completo — ver los ejemplos reales en la Guía de Usuario, sección 7 bis |
| El modelo no sabe (o inventa) su propia identidad, nombre, o parámetros | LoRA de identidad, dataset propio y aislado | Mismo motivo: un hecho fijo y concreto, aislado para que no contagie su estilo repetitivo al resto del comportamiento |
| El modelo responde bien en español pero mal en inglés (o viceversa) | Depende: si el idioma casi no aparece en el corpus, es conocimiento (reentrenar); si aparece pero el comportamiento en ese idioma es peor, es ajuste fino completo |
| El modelo se ha quedado "desactualizado" respecto a información nueva | Reentrenamiento con corpus que incluya esa información | El ajuste fino no puede enseñar hechos nuevos de forma fiable con pocos ejemplos |

**Regla general actualizada (17 de septiembre de 2026)**: el ajuste fino completo sigue siendo la herramienta por defecto para el comportamiento conversacional *general* — barato, rápido, bajo riesgo. Pero para un comportamiento *específico y acotado* (identidad, honestidad, un dominio de conocimiento concreto), LoRA es ahora la opción preferida sobre mezclarlo dentro del ajuste fino completo — más barato de entrenar, y estructuralmente protegido contra que ese comportamiento contagie su estilo al resto. Reserva el reentrenamiento con más corpus para cuando el diagnóstico apunte claramente a una laguna de *conocimiento*, no de comportamiento.

---

## 8. Un obstáculo real en Mac: el bug de MPS

Si vas a seguir la recomendación de la sección anterior (ajuste fino) en un Mac con Apple Silicon, hay un problema real que conviene conocer antes de sorprenderte con él.

### Qué pasa

PyTorch tiene un bug real y ya documentado (issue oficial #147443, catalogado de prioridad alta por su propio equipo) en su backend para chips Apple Silicon (MPS): con un modelo de este tamaño, `scaled_dot_product_attention` puede fallar con un error de **sistema operativo** (`bus error` o `segmentation fault`), no un error normal de Python — el proceso se cierra de golpe, sin traceback que explique nada.

No es nada que hayas hecho mal, y no significa que el checkpoint esté dañado.

### Cómo saber si es esto, y no otra cosa

```bash
python3 chat_y_pruebas/diagnostico_checkpoint.py
```

Mide la pérdida real del checkpoint **primero en CPU** (un backend maduro, que no puede sufrir este bug) — si la pérdida ahí es baja y coherente con tu entrenamiento, el checkpoint está sano, y el problema es específicamente este bug de MPS, no un modelo dañado.

### Qué parece disparar el bug, y qué no

Por lo observado en este proyecto, el bug parece depender de la **longitud de la secuencia**, no de cualquier uso del modelo:

- Con exactamente `block_size` (1024) tokens fijos, MPS lo maneja bien
- Con longitudes cortas o variables — un texto de prueba corto, la generación token a token de un chat, o un lote de ajuste fino relleno a la longitud de cada lote concreto (no a 1024 fijo) — es donde aparece el fallo

Esto es relevante porque significa que `entrenamiento/finetune_gui.py`, cuyos lotes se rellenan a la longitud máxima de cada lote (no a 1024 fijo), probablemente **sí** se vea afectado, aunque otras herramientas del proyecto que sí usan 1024 fijo puedan funcionar bien en el mismo Mac.

### La solución que funciona

```bash
EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_gui.py
```

Más lento que con aceleración de hardware, pero fiable — confirmado que funciona correctamente. No hace falta este rodeo en Windows/Linux con GPU NVIDIA (CUDA), solo se ha visto en Mac. Si en algún momento PyTorch corrige el bug (ya está reportado), este rodeo dejará de ser necesario sin que tengas que cambiar nada más en el proyecto.

---

## 9. Checklist de seguridad antes de cualquier entrenamiento

Antes de lanzar cualquier proceso largo (preentrenamiento, reentrenamiento, o ajuste fino con un dataset grande):

1. `verificar_bin.py` — confirma que el corpus está sano
2. `test_rope_smoke.py` — confirma que la arquitectura funciona sin errores, en segundos
3. `benchmark_entrenamiento.py` — confirma la velocidad real y el `batch_size` óptimo en tu hardware, antes de comprometerte a un entrenamiento largo
4. Si es una instancia alquilada: `cat /sys/fs/cgroup/memory.max` — confirma el límite real del contenedor, no el que muestra `free -h`
5. Si vas a reentrenar un checkpoint existente: `diagnostico_gui.py` para tener una perplejidad de referencia **antes**, con la que comparar después
6. Si el corpus ha cambiado de composición: `diagnostico_corpus_gui.py` / `analizar_corpus_open_gui.py` para confirmar que el reparto temático e idiomático sigue siendo razonable
7. Si vas a continuar un checkpoint existente (no empezar de cero): confirma que el learning rate elegido es notablemente menor que el pico del entrenamiento original
8. Crea un snapshot manual del corpus con `versionar_corpus.py snapshot` si vas a hacer cambios grandes de composición — es gratis y te da un punto de vuelta atrás
9. Si es un entrenamiento largo en la nube: lánzalo con `vigilar_y_reiniciar.sh`, no con `entrenamiento/entrenar_nube.py` directamente, y deja `vigilar_memoria.sh` corriendo en paralelo
10. Si vas a lanzar una ronda de **ajuste fino**: confirma que estás partiendo del checkpoint preentrenado limpio (`cerebro_el_cid_500M_preentrenado_v1.pth`), no del resultado de una ronda anterior — restaura la copia si hace falta, para no arriesgar olvido catastrófico
11. Si vas a ajustar en Mac con Apple Silicon: ten `EL_CID_FORCE_DEVICE=cpu` a mano por si el proceso se cierra con `bus error` — ver sección 8
12. Si vas a lanzar un **ajuste fino**, antes de nada: `verificar_diversidad_redaccion.py` sobre el dataset SFT, y `probar_checkpoint_preguntas.py` sobre el checkpoint de partida para tener una línea base real — ver `GUIA_COMPLETA_DE_PRUEBAS.md` para la lista completa de comprobaciones antes/durante/después de un ajuste fino, añadida tras un sobreajuste real que no se detectó hasta probar el chat a mano

---

## 10. Resumen de decisión rápida

```
¿El corpus creció mucho (>15-30% del total) Y quieres que el modelo
sepa ese contenido nuevo?
  │
  ├─ SÍ, composición similar al corpus anterior
  │     → Continuar el checkpoint existente, LR bajo, con backup antes
  │
  ├─ SÍ, composición muy distinta o crecimiento >30%
  │     → Reentrenar desde cero con el corpus completo
  │
  └─ NO (el corpus apenas creció, o el problema es de COMPORTAMIENTO,
       no de conocimiento)
        → Ajuste fino (SFT) -- más barato, más rápido, más seguro
```

*Esta guía se centra en decisiones y riesgos. Para el manejo detallado de cada herramienta mencionada, consulta la Guía de Usuario Completa.*
