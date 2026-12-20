# Guía completa de pruebas — qué comprobar, cuándo, y con qué herramienta

*Escrita el 15 de septiembre de 2026, después de que un ajuste fino sobreajustado pasara desapercibido hasta la prueba manual del chat, varias horas después de terminar. Esta guía existe para que eso no vuelva a pasar por falta de comprobación, no por falta de herramientas.*

---

## Cómo usar esta guía

Cuatro etapas, cada una con sus propias pruebas. Sáltate una etapa solo si genuinamente no aplica (por ejemplo, si no vas a reentrenar el corpus, la sección 1 no te afecta) — nunca por ahorrar tiempo. Cada prueba de esta guía existe porque, en algún momento de este proyecto, su ausencia causó un problema real que costó tiempo detectar.

---

## 1. Antes de tocar el corpus o el preentrenamiento

| Prueba | Herramienta | Por qué |
|---|---|---|
| El corpus tokenizado está sano | `verificar_bin.py` | Un corpus corrupto entrena un modelo sobre datos basura sin ningún aviso |
| La arquitectura funciona sin errores | `test_rope_smoke.py` | Segundos de comprobación antes de días de cómputo real |
| El `batch_size` óptimo para tu hardware | `benchmark_entrenamiento.py` | Evita quedarte sin memoria a mitad de un entrenamiento de días |
| Diversidad temática e idiomática del corpus | `diagnostico_corpus_gui.py` / `analizar_corpus_open_gui.py` | Un corpus desequilibrado enseña un sesgo sin que se note hasta después |

---

## 2. Antes de lanzar CUALQUIER ajuste fino (nuevo, añadido tras el sobreajuste de hoy)

Esta sección creció directamente del incidente de hoy. Ninguna de estas pruebas existía antes de esta sesión.

### 2.1 — Verificar la salud básica del dataset

```bash
python3 limpieza_y_mantenimiento/verificar_dataset_sft.py
```
JSON/estructura válidos, código roto, duplicados, longitud, `<thought>` balanceado, metacomentario de formato. Esto ya existía — sigue siendo el primer paso, pero **no es suficiente por sí solo**, como demostró hoy.

### 2.2 — Verificar diversidad de REDACCIÓN, no solo de contenido (nuevo)

```bash
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion.py
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion_gui.py   # misma detección, con gráficas en vez de texto
```
La deduplicación normal detecta contenido casi idéntico. Esta herramienta detecta algo distinto y más sutil: grupos de respuestas con **contenido diferente pero una forma de empezar casi idéntica** ("No tengo... así que no puedo...", repetido con distintas excusas). Un dataset puede pasar la verificación de la sección 2.1 sin ningún problema y aun así tener este riesgo — es exactamente lo que pasó hoy, aunque a una escala mucho mayor de lo que se pensó al principio (ver el historial al final de esta guía).

**Qué hacer si encuentra grupos grandes:**

```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --dry-run
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --max-por-grupo 3
```
Recorta automáticamente cada grupo hasta dejar como máximo 3 entradas (conservando las primeras), con copia de seguridad automática antes de tocar nada — no hace falta reescribir a mano, salvo que quieras conservar más de 3 ejemplos de un tema concreto con redacción variada de verdad, en cuyo caso reescribe la apertura de las que sobren en vez de dejar que se poden.

**Comprobación complementaria — de qué TRATA el dataset, no si se repite:**

```bash
python3 limpieza_y_mantenimiento/analizar_temas_dataset_gui.py
```
Clasifica por contenido real (Programación, LLMs/IA, Ciencia...) y muestra el reparto en una gráfica. Útil para detectar un dataset desequilibrado hacia un solo tema ANTES de que se traduzca en los grupos de redacción repetida que detecta la herramienta anterior — la causa raíz real de lo de hoy fue precisamente esto: un bloque de conocimiento fijo inyectado en cada prompt de generación, que hacía que el 47,4% del dataset (528 de 1.113 entradas) acabara concentrado en un puñado de temas.

### 2.3 — Probar el checkpoint de PARTIDA antes de ajustarlo (nuevo)

```bash
python3 chat_y_pruebas/probar_checkpoint_preguntas.py --checkpoint cerebro_el_cid_500M_preentrenado_v1.pth
```
Establece una línea base real: cómo responde el modelo *antes* del ajuste fino, a las mismas preguntas fijas que se usarán después para comparar. Sin esto, es imposible saber con certeza si un problema post-ajuste-fino viene del ajuste fino o ya estaba en el modelo base.

### 2.4 — Confirmar el punto de partida correcto

```bash
ls -lh cerebro_el_cid_500M*.pth
```
Confirma que `cerebro_el_cid_500M.pth` (el que va a cargar `entrenamiento/finetune_gui.py`) es una copia real y reciente de `cerebro_el_cid_500M_preentrenado_v1.pth` — no el resultado de una ronda anterior de ajuste fino. Este fue precisamente el primer tropiezo de la sesión de hoy (el archivo `_preentrenado_v1.pth` ni siquiera existía todavía la primera vez que se intentó).

---

## 3. Durante el ajuste fino (ahora automático)

Desde hoy, `entrenamiento/finetune_gui.py` hace esto por sí solo, sin que haga falta pedirlo:

- **Log completo a archivo**, no solo a la consola de Gradio (`finetune_log_AAAAMMDD_HHMMSS.txt`) — nada se pierde si se cierra la ventana o se corta el proceso.
- **Diagnóstico de pasos** al final: cuántos tuvieron gradiente real aplicado, cuántos se saltaron y por qué — si todos se saltan, el guardado final se cancela automáticamente en vez de completar en silencio.
- **Generación de muestras reales al final de CADA época** (no solo el número de loss): 3 preguntas fijas (identidad + dos de honestidad con redacción distinta), con detección automática de si las dos respuestas de honestidad se parecen sospechosamente entre sí — la señal exacta que delató el sobreajuste de hoy, ahora visible en el momento en que aparece, época por época, no reconstruida después con un solo número de validación.

**Qué mirar mientras corre, sin esperar al final:** si el aviso `⚠️ Las respuestas de honestidad_1 y honestidad_2 se parecen un X%...` aparece en una época concreta, esa es la señal de que la siguiente época probablemente empeorará el sobreajuste, no de que haya que esperar a que termine todo el entrenamiento para saberlo.

---

## 4. Después de que el ajuste fino diga "completado"

**Ningún paso de esta lista es opcional, y el orden importa.**

### 4.1 — ¿Cambió algo de verdad?

```bash
python3 chat_y_pruebas/comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
```
La comprobación más fiable de todas, sin ambigüedad posible: o los pesos son idénticos (algo salió mal, sin importar el mensaje de "éxito"), o no lo son. No dependas solo de leer los números de loss.

### 4.2 — Prueba sistemática con preguntas fijas, no una charla suelta

```bash
python3 chat_y_pruebas/probar_checkpoint_preguntas.py --tambien-con-muestreo
```
Genera con `temperature=0` (determinista, comparable contra la prueba de la sección 2.3 sobre el mismo checkpoint base) y opcionalmente con muestreo normal también. Compara contra los resultados guardados en el paso 2.3 — ¿mejoró la respuesta a cada pregunta, o empeoró? La comprobación automática de solapamiento entre respuestas hace el trabajo de detectar plantillas memorizadas por ti, sin que tengas que notarlo a ojo como pasó hoy.

### 4.3 — Conversación manual real

```bash
python3 chat_y_pruebas/chat_cli.py
```
Las preguntas fijas son necesarias pero no suficientes — son siempre las mismas, así que no revelan cómo se comporta el modelo ante algo nuevo. Prueba con 3-5 preguntas que no estén en el conjunto fijo, incluyendo alguna deliberadamente distinta a lo habitual.

**Esta advertencia se confirmó con un caso real el 17 de septiembre de 2026**: un checkpoint (y, por separado, un adaptador LoRA) pasaron la batería completa de preguntas fijas sin ningún problema, y en chat libre respondían *"Me llamo El Cid v3"* a preguntas como "¿sabes programar?" o "¿cuántos parámetros tienes?" — un patrón de dominancia de identidad que ninguna prueba estructurada había detectado en ningún intento anterior, precisamente porque las preguntas fijas, por diseño, siempre preguntan lo mismo de la misma forma. **No des nunca un resultado por bueno solo con las preguntas fijas, ni siquiera si salieron perfectas.**

### 4.4 — Solo si todo lo anterior fue bien: guardar con nombre propio

```bash
cp cerebro_el_cid_500M.pth cerebro_el_cid_500M_ajustefino_v1.pth
```
Este paso va AL FINAL, no nada más terminar el entrenamiento — no tiene sentido preservar con nombre propio un resultado que las pruebas anteriores todavía no confirmaron que sea bueno.

---

## 5. Pruebas específicas para adaptadores LoRA (nuevo, 17 de septiembre de 2026)

LoRA introduce una etapa de entrenamiento distinta al ajuste fino completo, con sus propias pruebas antes/durante/después.

### 5.1 — Antes de entrenar cualquier adaptador real

```bash
python3 entrenamiento/test_lora_smoke.py
```
Con un modelo pequeño de prueba: confirma que aplicar LoRA no cambia la salida (diferencia 0,0, gracias a que `B` se inicializa a cero), que los parámetros entrenables bajan a la fracción esperada, y que guardar/cargar el adaptador reproduce los pesos exactos. Nunca te saltes este paso, ni siquiera si ya lo corriste con una versión anterior del código.

### 5.2 — Confirmar que el dataset del adaptador no mezcla comportamientos

Revisa a mano (o con `grep`) que el archivo en `datos/datasets/lora/<comportamiento>/` contiene **solo** ejemplos de ese comportamiento concreto. Un único adaptador entrenado sobre identidad y honestidad mezcladas, probado el 17 de septiembre, mejoró identidad pero no honestidad, con el mismo contagio de estilo entre categorías que motivó separar todo esto de raíz — la separación por carpetas no protege nada por sí sola si el contenido de un archivo concreto ya viene mezclado.

### 5.3 — Después de entrenar: mismas preguntas fijas, checkpoint base + adaptador

```bash
python3 chat_y_pruebas/probar_adaptador_lora.py --adaptador datos/adaptadores/adaptador_identidad.pth --tambien-con-muestreo
```
Equivalente a `probar_checkpoint_preguntas.py` de la sección 4.2, pero cargando el checkpoint base junto con el adaptador. Compara contra el resultado del checkpoint base *sin* el adaptador — ¿mejoró específicamente lo que este adaptador debía enseñar?

### 5.4 — Chat libre, sin excepción (la lección de la sección 4.3 aplica igual aquí)

```bash
python3 chat_y_pruebas/chat_cli.py
```
El mismo caso real del 17 de septiembre que motivó reforzar la sección 4.3 fue, de hecho, descubierto probando un adaptador LoRA en chat libre, no un ajuste fino completo. La advertencia aplica con la misma fuerza a los adaptadores.

---

## Resumen de una línea, para pegar en la pared

**Antes:** dataset + diversidad de redacción + línea base del checkpoint. **Durante:** nada que hacer, ya es automático. **Después:** pesos distintos + preguntas fijas + conversación real — en ese orden, sin saltarse ninguna, y sin excepción también para adaptadores LoRA.

## Historial de por qué existe cada prueba nueva

| Prueba | Qué habría evitado, si hubiera existido antes |
|---|---|
| `comparar_checkpoints.py` | Habría revelado en segundos que el primer "ajuste fino completado" no cambió ni un peso, en vez de descubrirlo tras probar el chat manualmente |
| `verificar_diversidad_redaccion.py` | Habría marcado, antes de entrenar, que el 47,4% del dataset (528 de 1.113 entradas) estaba concentrado en redacción repetida sobre un puñado de temas de arquitectura de LLMs -- la causa real y principal del sobreajuste, no solo los 3 ejemplos de honestidad que se pensó al principio |
| `podar_dataset_redundante.py` | Habría corregido automáticamente esa concentración antes de entrenar, en vez de tener que descubrirla ya con el sobreajuste hecho |
| `probar_checkpoint_preguntas.py` | Habría dado una línea base real del modelo preentrenado, y detectado automáticamente (por solapamiento de palabras) el patrón de plantilla memorizada, en vez de necesitar que un humano lo notara comparando dos respuestas a ojo |
| Muestras automáticas por época en `entrenamiento/finetune_gui.py` | Habría mostrado el problema apareciendo en la época 3, en el momento, en vez de reconstruirlo después a partir de que la validación subiera un 4,8% |
| La advertencia reforzada de la sección 4.3 (chat libre siempre, sin excepción) | El 17 de septiembre de 2026, un checkpoint y un adaptador LoRA pasaron las preguntas fijas sin problema y en chat libre dominaban con "Me llamo El Cid v3" ante cualquier pregunta -- sin la disciplina de probar chat libre, ese resultado se habría dado por bueno |
| `test_lora_smoke.py` y la sección 5 completa (nuevo, 17 sept.) | Antes de tener esto, no existía ninguna comprobación de que aplicar LoRA no rompiera el modelo antes de entrenar nada real -- ahora se confirma en segundos, con un modelo de prueba, antes de tocar los 530M reales |
