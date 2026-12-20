# Cómo leer la consola del ajuste fino — guía de referencia completa

*Escrita el 15 de septiembre de 2026, con datos reales del primer ajuste fino de El Cid v3 — incluidos los tres bugs que hicieron falta encontrar y corregir antes de que esta misma consola mostrara información real, en vez de un "éxito" vacío. Pensada para volver a consultarla cada vez que se lance un ajuste fino nuevo, sin tener que recordar de memoria qué significa cada número.*

---

## 1. El bloque de arranque — qué dice, y qué significa cada línea

Ejemplo real, de esta misma sesión:

```
🚀 Iniciando Fine-Tuning SFT en dispositivo: cpu
📊 Muestras: 1113 | Épocas: 3 | LR máximo: 2e-05 (warmup: 79 pasos)
⚙️ Batch Size: 1 | Gradient Accumulation Steps: 4
📊 División: 1063 para entrenar, 50 para validación.
Precisión mixta: no aplica en CPU, se entrena en fp32.
📦 Total de pasos a ejecutar: 798
```

| Línea | Qué significa |
|---|---|
| **Dispositivo** | Dónde corre el cálculo: `cuda` (GPU NVIDIA), `mps` (GPU de Apple Silicon), o `cpu`. Determina la velocidad, no la calidad del resultado. |
| **Muestras** | Cuántos ejemplos tiene el dataset SFT en total, antes de dividir en entrenamiento/validación. |
| **Épocas** | Cuántas veces el modelo verá el dataset completo. 3 épocas = cada ejemplo se usa 3 veces. |
| **LR máximo (warmup: N pasos)** | El learning rate al que se llega tras el "calentamiento" inicial de N pasos — no empieza directamente ahí, sube gradualmente. |
| **Batch Size / Gradient Accumulation Steps** | El "batch efectivo" real es el producto de ambos — `1 × 4 = 4` en este caso. Con poca memoria disponible (como en un Mac), es habitual usar batch_size pequeño y compensar con más acumulación. |
| **División train/validación** | Qué parte del dataset se usa para entrenar, y qué parte se reserva sin que el modelo la vea nunca durante el entrenamiento, para medir si generaliza bien. |
| **Precisión mixta** | Si se va a usar bf16 (más rápido, algo menos preciso) o fp32 (más lento, más preciso). En CPU no aplica; en MPS/CUDA se mide con datos reales antes de decidir. |
| **Total de pasos a ejecutar** | Cuántas veces se va a actualizar el modelo en total — no es lo mismo que "cuántas muestras", porque varias muestras se agrupan antes de cada actualización (ver Gradient Accumulation arriba). |

---

## 2. Las líneas de progreso — qué mirar en cada una

Ejemplo real:

```
Época 1/3 | Paso 6/798 | LR: 1.52e-06 | Loss SFT: 2.1724 | PPL: 8.78
```

| Campo | Qué es | Cómo leerlo |
|---|---|---|
| **Época X/Y** | En qué vuelta completa del dataset está | Sube de 1 en 1, sin sorpresas |
| **Paso A/B** | Cuántas actualizaciones del modelo se han hecho, de las previstas en total | El indicador de progreso real — B es el total calculado al principio |
| **LR** | El learning rate exacto en ESTE paso concreto | Sube durante el warmup, luego baja poco a poco (decaimiento coseno) — nunca debería quedarse fijo todo el entrenamiento |
| **Loss SFT** | La pérdida de este paso — qué tan "sorprendido" está el modelo por el texto real, comparado con su propia predicción | Cuanto más bajo, mejor — pero ver la sección 3 para cómo interpretarlo bien |
| **PPL** | Perplejidad — otra forma de expresar la pérdida, más intuitiva (ver sección 4) | Cuanto más bajo, mejor |

---

## 3. Cómo interpretar el Loss — con ejemplos reales de bueno y malo

### ✅ Bueno: ruido normal alrededor de una tendencia bajista

En esta misma sesión, los dos primeros pasos dieron:
```
Paso 1: Loss SFT: 2.1398
Paso 2: Loss SFT: 2.3266
```

Que el paso 2 sea *más alto* que el paso 1 **no es mala señal por sí solo** — cada paso ve ejemplos distintos, y algunos son más "difíciles" de predecir que otros. Lo que importa es la **tendencia general** a lo largo de decenas o cientos de pasos, no la comparación entre dos pasos consecutivos. Es exactamente el mismo principio que ya vimos durante el preentrenamiento: el loss por paso es ruidoso, hace falta una media móvil o una vista de conjunto para ver si baja de verdad.

### ✅ Bueno: valores en el rango que ya conocemos del preentrenamiento

El preentrenamiento terminó con un loss medio real de ~2,91 (medido sobre las 634.001 mediciones completas). Ver el ajuste fino arrancar en un rango similar (2,1-2,3) es una señal sana — el modelo no ha "olvidado" nada de golpe, y tiene margen para mejorar en el comportamiento conversacional específico sin partir de cero.

### ❌ Malo: el loss no baja NUNCA, se queda plano

Si tras decenas de pasos el loss sigue oscilando siempre en el mismo rango, sin ninguna tendencia a la baja ni siquiera con ruido incluido, es señal de que el modelo no está aprendiendo nada nuevo — posibles causas: learning rate demasiado bajo, o (el caso real que vivimos hoy) que en realidad **no se esté aplicando ningún gradiente en absoluto**, aunque la consola muestre números que parecen normales.

### ❌ Malo: el loss se dispara a valores absurdos, o se vuelve NaN/Inf

```
Loss SFT: nan
```
o un salto repentino a un número muy grande (decenas o cientos), es la señal clásica de **entrenamiento inestable** — casi siempre por un learning rate demasiado alto. El propio `entrenamiento/finetune_gui.py` detecta esto automáticamente y **cancela el guardado final** para no sobrescribir un checkpoint bueno con pesos dañados — no hace falta que lo detectes tú a mano, pero vale la pena saber qué significa si lo ves.

### ❌ Malo, y el más difícil de detectar: "completado con éxito" sin haber entrenado nada

Esto es justo lo que pasó en el primer intento de hoy: la consola no mostró **ninguna** línea de progreso, y terminó diciendo "completado exitosamente" en cuestión de segundos. Sin líneas de progreso que revisar, no hay loss que interpretar — y esa ausencia total es en sí misma la señal de alarma más importante de todas. Si alguna vez ves un ajuste fino "terminar" sin haber mostrado ni una sola línea de `Época X | Paso Y`, algo está mal, sin excepción.

---

## 4. La perplejidad (PPL) — qué es, y cómo se relaciona con el Loss

La perplejidad es, literalmente, `e^loss` (el número e elevado al loss) — una forma más intuitiva de expresar lo mismo. Se interpreta como "entre cuántas opciones está dudando el modelo, en promedio, en cada token".

| Loss | PPL | Cómo leerlo |
|---|---|---|
| 0 | 1,0 | El modelo predice con certeza absoluta — en la práctica, nunca se ve un valor así |
| 1,5 | ~4,5 | Muy bueno — el modelo tiene poca incertidumbre |
| 2,9 | ~18,2 | El rango real que vimos durante todo el preentrenamiento — saludable para un modelo de este tamaño |
| 8,78 | valor de PPL calculado, correspondiente a Loss SFT: 2.1724 en el primer paso de hoy | — |
| 10,8 | ~50.000 | El nivel de un modelo **sin entrenar en absoluto** (pesos aleatorios) — si ves algo cerca de esto en un ajuste fino que debería partir de un modelo ya entrenado, algo está gravemente mal |

---

## 5. Loss de entrenamiento vs Loss de validación — cómo detectar sobreajuste mientras entrena

Al final de cada época, si hay datos de validación reservados, aparece algo como:

```
📐 Validación (época 1): Loss = 2.35 | PPL = 10.5
```

### ✅ Bueno: ambos bajan juntos

Si el loss de entrenamiento baja de una época a la siguiente, y el de validación también baja (aunque sea un poco menos, o con algo de retraso), el modelo está generalizando bien — está aprendiendo el patrón real, no memorizando ejemplos concretos.

### ❌ Malo: el de entrenamiento sigue bajando, pero el de validación sube

Ejemplo de cómo se vería (no son datos reales de hoy, es el patrón de alarma a vigilar):
```
Época 1: Loss entrenamiento 2.3 | Loss validación 2.4
Época 2: Loss entrenamiento 1.8 | Loss validación 2.6
Época 3: Loss entrenamiento 1.2 | Loss validación 3.1
```
Esto es la señal clásica de **sobreajuste**: el modelo está memorizando los ejemplos concretos del dataset de entrenamiento (por eso su loss ahí sigue bajando), pero cada vez generaliza peor a ejemplos que nunca ha visto (por eso el de validación empeora). Si ves este patrón, la señal es parar antes, con menos épocas, o revisar si el dataset es demasiado pequeño para el número de épocas elegido.

---

## 6. Los contadores de diagnóstico (añadidos tras el bug de hoy) — el resumen que nunca debería faltar

Desde hoy, cada ajuste fino termina con un bloque como este:

```
📋 Diagnóstico de los 798 pasos vistos:
   - Con gradiente real aplicado: 798
   - Saltados por secuencia demasiado corta: 0
   - Saltados por lote totalmente enmascarado: 0
   - Saltados por pérdida no finita (NaN/Inf): 0
```

### ✅ Bueno
"Con gradiente real aplicado" debería ser un número **igual o muy cercano** al total de pasos. Los demás contadores deberían estar en 0, o muy cerca.

### ❌ Malo — exactamente lo que pasó en el primer intento de hoy
```
📋 Diagnóstico de los 798 pasos vistos:
   - Con gradiente real aplicado: 0
   - Saltados por secuencia demasiado corta: 798
   - Saltados por lote totalmente enmascarado: 0
   - Saltados por pérdida no finita (NaN/Inf): 0
```
Si "con gradiente real aplicado" es 0, ahora el propio programa **cancela el guardado automáticamente** con un mensaje de error claro, en vez de guardar en silencio una copia sin ningún cambio real — la protección que se añadió precisamente a partir de este bug de hoy.

---

## 7. `comparar_checkpoints.py` — la comprobación definitiva, sin ambigüedad

```bash
python3 chat_y_pruebas/comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
```

### ✅ Bueno — el resultado que se espera de un ajuste fino real
```
Tensores IDÉNTICOS (bit a bit): 0 de 255
Tensores DISTINTOS: 255 de 255
✅ CONCLUSIÓN: los pesos SÍ cambiaron entre ambos checkpoints.
   Diferencia máxima absoluta encontrada: (un número pequeño, ej. 0.01-0.5)
```
Que **todos** los tensores hayan cambiado tiene sentido — un ajuste fino real modifica el modelo entero, no solo una parte. La magnitud de la diferencia debería ser modesta (el ajuste fino usa un learning rate mucho más bajo que el preentrenamiento a propósito, para no desplazar demasiado los pesos de golpe) — no hay una cifra "correcta" universal, pero diferencias absurdamente grandes (cercanas a la magnitud de los propios pesos) apuntarían a un entrenamiento inestable.

### ❌ Malo — exactamente lo que se encontró hoy en el primer intento
```
Tensores IDÉNTICOS (bit a bit): 255 de 255
Tensores DISTINTOS: 0 de 255
❌ CONCLUSIÓN: los dos checkpoints tienen pesos EXACTAMENTE IDÉNTICOS.
```
Esta es la prueba más fiable de todas — no depende de interpretar un número de loss que, en teoría, podría coincidir por casualidad. O los pesos cambiaron, o no cambiaron; no hay término medio ni ambigüedad posible.

---

## 8. `diagnostico_checkpoint.py` — separar "el checkpoint está mal" de "el dispositivo falla"

Ya documentado en detalle en `notas_libro_final_entrenamiento_y_bug_mps.md`, pero el resumen de lectura rápida:

| Lo que dice | Qué significa |
|---|---|
| Pérdida en CPU baja (ej. 3,47) y coherente con el entrenamiento | El checkpoint está sano — cualquier problema del chat es de otra cosa (dispositivo, tokenizador) |
| Pérdida en CPU alta, cercana a ~10,8 (la de un modelo sin entrenar) | El checkpoint NO cargó de verdad — problema real, no de dispositivo |
| Se cae con `bus error` o `segmentation fault` en el Paso 4 (MPS) | Bug conocido de PyTorch en Apple Silicon con este modelo — no es el checkpoint ni el tokenizador, ya descartados en los pasos anteriores |

---

## 9. Leer la consola de un entrenamiento LoRA (distinta del ajuste fino completo)

`finetune_lora_gui.py` muestra un bloque de arranque parecido, con dos diferencias clave que vale la pena saber leer:

```
🔧 Aplicando LoRA (r=8, alpha=16) sobre todas las capas lineales...
🔧 LoRA: rango=8, alpha=16, 180 capas envueltas (atención + MLP completo)
📊 Parámetros entrenables: 6.220.800 de 530.000.000 totales (~1,2%) -- el resto permanece CONGELADO
```

| Línea | Qué confirmar |
|---|---|
| **Capas envueltas** | Debería ser `n_layer × 5` (una por cada proyección: `c_attn`, `c_proj`, `w1`, `w2`, `w3`). Con 36 capas, deberían ser 180. Un número menor sugiere que `nombres_capas` no incluye todas las proyecciones esperadas. |
| **Parámetros entrenables** | Debería rondar el 1-2% del total, nunca acercarse al 100% — si ves un porcentaje mucho más alto, algo no está congelando el modelo base correctamente. |
| **El resto permanece CONGELADO** | Confirmación explícita de que solo el adaptador recibe gradiente. |

El loss de un entrenamiento LoRA se lee igual que el de ajuste fino completo (sección 3 de esta guía) — la diferencia está en qué parámetros se actualizan, no en cómo interpretar la curva.

**Al terminar**, en vez de sobrescribir el checkpoint activo, se guarda un archivo de adaptador aparte:

```
✅ Ajuste fino con LoRA completado exitosamente.
💾 Adaptador guardado (20 tensores, 14.2 MB) en: datos/adaptadores/adaptador_identidad.pth
   El checkpoint base (cerebro_el_cid_500M.pth) NO se ha modificado -- este adaptador se carga por separado.
```

Un peso de pocos MB (no varios GB) confirma que solo se guardaron los tensores `lora_A`/`lora_B` del adaptador, no el modelo completo. Para evaluar el resultado, ver `probar_adaptador_lora.py` en `GUIA_COMPLETA_DE_PRUEBAS.md`, sección 5.

---

## En una frase, para recordar todo lo de arriba

**Un mensaje de "completado con éxito" no es, por sí solo, prueba de que algo se entrenó de verdad** — la única prueba real es ver las líneas de progreso aparecer con valores sensatos, el loss de validación comportándose bien, los contadores de diagnóstico mostrando gradiente real aplicado, y `comparar_checkpoints.py` confirmando que los pesos cambiaron. Cuatro señales independientes, no una sola — exactamente la misma disciplina de "medir, no asumir" que ha guiado todo este proyecto desde el primer día.
