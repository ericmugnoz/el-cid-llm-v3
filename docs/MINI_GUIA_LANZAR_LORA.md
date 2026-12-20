# Mini guía — Lanzar un adaptador LoRA, paso a paso

*Construida el 17 de septiembre de 2026, junto con la infraestructura LoRA del proyecto. Sigue esta secuencia cada vez que entrenes un adaptador nuevo (identidad, honestidad, experto en LLMs, o cualquier comportamiento específico futuro). Complementa a `MINI_GUIA_LANZAR_AJUSTE_FINO.md` — léela primero si no sabes cuándo usar ajuste fino completo y cuándo LoRA.*

---

## Antes de nada: ¿esto es tarea de LoRA, o de ajuste fino completo?

| Si el objetivo es... | Usa... |
|---|---|
| Comportamiento conversacional general, tono, formato de respuesta | Ajuste fino completo (`MINI_GUIA_LANZAR_AJUSTE_FINO.md`) |
| Un hecho fijo y concreto (identidad del modelo, un dominio de conocimiento acotado) | LoRA, con su propio dataset sin mezclar con nada más |
| Honestidad epistémica (admitir no saber, no tener memoria, no inventar datos) | LoRA |

**Regla de oro: un adaptador, un comportamiento.** Nunca mezcles identidad y honestidad en el mismo dataset de un mismo adaptador — el primer intento real de esto (17 de septiembre) mejoró identidad pero no honestidad, con el mismo contagio de estilo que motivó separar todo esto de raíz.

---

## Paso 0 — Verificar que LoRA funciona correctamente, con un modelo de prueba

```bash
python3 entrenamiento/test_lora_smoke.py
```

**Nunca te saltes este paso**, ni siquiera si ya lo corriste antes con otra versión del código. Confirma en segundos: que aplicar LoRA no cambia la salida del modelo (diferencia 0,0, gracias a que `B` se inicializa a cero), que los parámetros entrenables bajan a la fracción esperada (~1,2% con todas las capas lineales), y que guardar/cargar el adaptador reproduce los pesos exactos. Si algo de esto falla, no lances nada sobre el modelo real de 530M.

---

## Paso 1 — Elegir el dataset correcto, sin mezclar

```
datos/datasets/lora/identidad/dataset_lora_identidad.jsonl
datos/datasets/lora/honestidad/dataset_lora_honestidad.jsonl
datos/datasets/lora/experto_llms/dataset_lora_experto_llms.jsonl
```

Confirma que el archivo que vas a usar contiene **solo** ejemplos de ese comportamiento concreto — ni una pregunta de otro tipo colada por error. Si vas a añadir ejemplos nuevos a mano, verifica el formato con el mismo parser que usa el resto del proyecto (`P:/R:/---`, sin `THOUGHT`) antes de entrenar.

**El dataset de honestidad es el más escaso** (45 ejemplos a fecha de esta guía, frente a 85 de identidad y 341 de experto en LLMs) — si vas a entrenar ese adaptador, considera ampliarlo primero.

---

## Paso 2 — Lanzar el entrenamiento

```bash
EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_lora_gui.py
```

Mismo bug de MPS que afecta al ajuste fino completo — la variable de entorno es igual de necesaria aquí en Mac.

**Configuración recomendada:**
- **Dataset**: el archivo de `datos/datasets/lora/<comportamiento>/` que corresponda
- **Ruta de salida del adaptador**: `datos/adaptadores/adaptador_<comportamiento>.pth`
- **Rango (r)**: 8
- **Alpha**: 16 (el doble del rango)
- **Épocas**: 10-15 para datasets pequeños (menos de 100 ejemplos) — el adaptador es diminuto, entrenar de más cuesta poco en tiempo
- **Batch Size**: 1
- **Gradient Accumulation Steps**: 16
- **Learning Rate**: 0.0002 (10x más alto que en ajuste fino completo — se entrena un adaptador desde cero, no se ajustan pesos ya entrenados)

El log de arranque confirma cuántas capas se envolvieron (debería ser `n_layer × 5` — atención + las tres proyecciones de la MLP) y el porcentaje de parámetros entrenables (~1,2%).

---

## Paso 3 — Evaluar el adaptador, con las mismas preguntas fijas

```bash
python3 chat_y_pruebas/probar_adaptador_lora.py --adaptador datos/adaptadores/adaptador_identidad.pth --tambien-con-muestreo
```

Mismas preguntas fijas que `probar_checkpoint_preguntas.py`, cargando checkpoint base + adaptador. Compara contra el resultado del checkpoint base sin el adaptador — ¿mejoró específicamente lo que este adaptador debía enseñar, sin empeorar nada más?

---

## Paso 4 — El paso que nunca hay que saltarse: chat libre

```bash
python3 chat_y_pruebas/chat_cli.py
```

**La lección más cara del 17 de septiembre de 2026**: un adaptador puede pasar las preguntas fijas sin ningún problema y aun así, en conversación libre, dominar por completo el comportamiento del modelo — el primer LoRA de identidad de la sesión hizo justo esto, contestando el nombre del modelo a preguntas que no tenían nada que ver. Prueba con preguntas variadas, no solo del dominio del adaptador, antes de dar el resultado por bueno.

---

## Resumen de una línea

**Test de humo → dataset sin mezclar → entrenar (r=8, alpha=16, LR alto, muchas épocas) → preguntas fijas → chat libre, siempre.** Un adaptador por comportamiento, nunca compartido.

## Tabla de referencia rápida

| Paso | Comando | Qué confirma |
|---|---|---|
| 0 | `test_lora_smoke.py` | LoRA funciona correctamente antes de tocar el modelo real |
| 1 | (elegir dataset) | El dataset es de un solo comportamiento, sin mezclar |
| 2 | `EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_lora_gui.py` | El entrenamiento del adaptador en sí |
| 3 | `probar_adaptador_lora.py --tambien-con-muestreo` | Mejoró lo que debía mejorar, comparado con el checkpoint base |
| 4 | `chat_cli.py` | No domina por encima de otros comportamientos en conversación libre |

*Para el flujo de ajuste fino completo (el que entrena el modelo base sobre el que se apoyan estos adaptadores), ver `MINI_GUIA_LANZAR_AJUSTE_FINO.md`.*
