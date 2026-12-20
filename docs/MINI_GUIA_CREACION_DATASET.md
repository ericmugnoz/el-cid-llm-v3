# Mini guía — Crear dataset SFT con Ollama, paso a paso

*El ciclo completo, en orden, cada vez que generes una tanda nueva. Sigue los pasos en este orden — saltarse alguno es exactamente como se coló la redundancia del 47% que tuvimos que limpiar el 15 de septiembre.*

---

## Paso 1 — Generar con Ollama

```bash
python3 generacion_datos/generar_dataset_ollama_gui.py
```

**Configuración recomendada:**
- **Perfil**: si generas para el dataset SFT generalista, usa `Cotidiano`, `Historia y Cultura`, `Ciencia Aplicada`, `Psicología y Comportamiento`, o `Generalista / Mixto` para variedad temática real — **no** `Experto en LLMs`, `Identidad` ni `Honestidad`, que desde el 17 de septiembre generan contenido para sus propios datasets de LoRA (`datos/datasets/lora/`), separados del dataset generalista sin ningún solapamiento.
- **Temas**: escribe a mano, sube archivos `.txt`, o apunta a una carpeta con varios `.txt` dentro (se combinan automáticamente) — hay bancos ya preparados (`bancos_temas_cotidiano.txt`, `bancos_temas_historia_cultura.txt`, etc.) listos para usar directamente.
- **Autogenerar temas con IA**: activado, salvo que quieras controlar tú los temas a mano.
- **Ejemplos por tanda**: 6.
- **Tokens por tanda**: 1500-3000.
- **Límite de tandas**: pon un número concreto, no "sin límite" — más fácil de revisar en trozos manejables (100-150 tandas por sesión, no 400 de golpe).

Mientras corre, la consola avisa sola si un tema se satura (`🔀 Rotando...`) o si hace falta refrescar la lista de temas (`⚠️ Todos los temas... pidiendo temas nuevos`) — no hace falta que intervengas, pero si ves avisos de rotación constantes, es buena señal de que conviene escribir más temas a mano para esa sesión.

Puedes pausar en cualquier momento con el botón de pausa — termina la tanda en curso y para limpio, sin perder nada.

---

## Paso 2 — Verificar la carpeta generada, ANTES de importar

```bash
python3 limpieza_y_mantenimiento/verificar_carpeta_generada.py
```

Revisa, en este orden:
1. **Duplicados** dentro de esta tanda
2. **Plantillas sin rellenar / inglés / metacomentario / longitud**
3. **Código Python roto o truncado**
4. **Longitud frente a la ventana de contexto**
5. **Diversidad de redacción** — comparado tanto contra sí misma como contra el dataset principal ya existente. Si ves grupos grandes aquí, apunta qué temas son antes de seguir — puede que quieras generar menos sobre eso en la próxima tanda.

Al final, genera `dataset_carpeta_verificada_limpio.txt` — listo para importar, ya sin lo anterior.

**No importes si el resumen final muestra muchos avisos del paso 5 sin revisarlos primero.**

---

## Paso 3 — Importar al dataset principal

```bash
python3 generacion_datos/ampliar_dataset_txt_gui.py
```

Sube `dataset_carpeta_verificada_limpio.txt`. Deduplica automáticamente contra todo lo que ya tenías (índice persistente), así que no duplicará nada del dataset acumulado hasta ahora. Importa a `datos/datasets/sft/profesor_dataset_sft_generalista.jsonl` — **solo** si el contenido que generaste era generalista; si generaste identidad, honestidad o experto en LLMs, esos van a sus propias carpetas en `datos/datasets/lora/`, no aquí.

*Nota: si ves un traceback de Gradio/pandas al cerrar con Ctrl+C (`NDFrame.infer_objects()...`), es ruido de la telemetría interna de Gradio, no de la importación — confírmalo comparando el número de líneas antes/después en el paso 4.*

---

## Paso 4 — Comprobar y podar redundancia acumulada

```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --dry-run
```

Revisa la lista de grupos que se podarían. Si se ve razonable:

```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --max-por-grupo 3
```

Copia de seguridad automática antes de tocar nada. Dejar como máximo 3 ejemplos por grupo de redacción parecida es el equilibrio que hemos usado hasta ahora — ni tan estricto que pierdas variedad real, ni tan laxo que un tema absorba la sesión.

Si el dry-run no muestra nada que podar, salta directo al paso 5.

---

## Paso 5 — Verificación final

```bash
python3 limpieza_y_mantenimiento/verificar_dataset_sft.py
```

Confirma: JSON/estructura válidos, sin código roto, sin duplicados, dentro de la ventana de contexto, sin metacomentario de formato (ni `<thought>` desbalanceado, si quedara alguno de datasets antiguos). Si sale "X de X limpio", el dataset queda listo para el siguiente ciclo o para el ajuste fino.

**Opcional, pero recomendable de vez en cuando** (no hace falta cada vez si el paso 4 ya salió limpio):

```bash
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion.py
```

Confirma que la redundancia sigue contenida al techo que decidiste en el paso 4.

**Versión visual, si prefieres ver gráficas en vez de leer una lista larga:**

```bash
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion_gui.py
```

Misma detección exacta (reutiliza el mismo código), pero con un resumen de un vistazo, una gráfica de barras de los grupos más grandes (verde = sano, rojo = por encima del límite), una gráfica de tarta con la proporción sana vs redundante, y una tabla con el detalle completo. Útil sobre todo cuando ya llevas cientos de grupos y la lista de texto se hace difícil de escanear.

**Otra comprobación opcional, distinta a la anterior: ¿de qué TRATA el dataset, no si se repite?**

```bash
python3 limpieza_y_mantenimiento/analizar_temas_dataset_gui.py
```

Mientras que `verificar_diversidad_redaccion.py` mira si la REDACCIÓN se repite, esta herramienta clasifica cada entrada por su CONTENIDO real (Programación, LLMs/IA, Ciencia, Historia, Literatura...) y muestra el reparto en una gráfica de barras — útil para ver de un vistazo si el dataset se está inclinando demasiado hacia un solo tema, antes de que eso se traduzca en los grupos de redacción repetida que detecta la otra herramienta.

---

## Si estás generando para un adaptador LoRA en vez de para el dataset generalista

Mismo ciclo exacto (pasos 1-2), pero con perfil `Identidad`, `Honestidad`, o `Experto en LLMs` en el paso 1, y en el paso 3 importando a la carpeta correspondiente en `datos/datasets/lora/<comportamiento>/` en vez de a `datos/datasets/sft/`. Ver `MINI_GUIA_LANZAR_LORA.md` para el resto del flujo, desde ahí hasta el adaptador entrenado.

## Atajo: un panel único para generar + limpiar (sin importar)

Si solo quieres generar y limpiar -- por ejemplo, para contribuir material a la idea de un dataset abierto sin tocar el dataset principal del proyecto --, hay un panel independiente con exactamente eso, y nada más:

```bash
python3 limpieza_y_mantenimiento/panel_open_dataset_gui.py
```

Generar, limpiar y verificar (paso 2 de esta guía), y comparar calidad entre modelos. Deliberadamente **no incluye** el paso 3 (importar al dataset principal) -- ese sigue siendo aparte.

## Resumen de una línea

**Generar → verificar carpeta → importar → podar si hace falta → verificar final.** Cinco pasos, siempre en este orden, cada vez que amplíes el dataset — nunca importar directamente sin pasar por el paso 2, y nunca dar por bueno un "completado" sin el paso 5.

## Tabla de referencia rápida

| Paso | Comando | Qué confirma |
|---|---|---|
| 1 | `generacion_datos/generar_dataset_ollama_gui.py` | Genera la tanda nueva |
| 2 | `verificar_carpeta_generada.py` | La tanda es válida y no repite demasiado |
| 3 | `generacion_datos/ampliar_dataset_txt_gui.py` | Se añade al dataset principal, sin duplicar |
| 4 | `podar_dataset_redundante.py` | El dataset acumulado no se concentra en pocos temas |
| 5 | `verificar_dataset_sft.py` | El dataset queda sano de principio a fin |
| (opcional) | `verificar_diversidad_redaccion_gui.py` | Lo mismo que el paso 4, pero con gráficas en vez de texto |
| (opcional) | `analizar_temas_dataset_gui.py` | De qué trata el dataset (Programación, LLMs, Ciencia...), no si se repite |
