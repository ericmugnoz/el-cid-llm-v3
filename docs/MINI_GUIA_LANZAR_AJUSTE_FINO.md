# Mini guía — Lanzar un ajuste fino, paso a paso

*La secuencia completa, en orden, cada vez que lances una ronda nueva de ajuste fino. Basada en `GUIA_COMPLETA_DE_PRUEBAS.md`, condensada aquí como checklist de lanzamiento rápido.*

---

## Paso 1 — Restaurar el punto de partida limpio

```bash
cp cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
python3 chat_y_pruebas/comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
```

Debe decir **"255 de 255 IDÉNTICOS"** — esto confirma que partes del preentrenado limpio, sin restos de una ronda anterior de ajuste fino. El mensaje "❌ CONCLUSIÓN" que muestra la herramienta es normal y esperado *aquí* (antes de entrenar) — solo sería alarmante *después*.

---

## Paso 2 — Verificar diversidad de redacción del dataset

```bash
python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion.py
```

Si todos los grupos están en el techo (normalmente 3, si ya podaste antes) y ninguno lo supera, no hace falta podar de nuevo. Si algo lo supera:

```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --dry-run
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --max-por-grupo 3
```

---

## Paso 3 — Línea base del checkpoint de partida

```bash
python3 chat_y_pruebas/probar_checkpoint_preguntas.py --checkpoint cerebro_el_cid_500M_preentrenado_v1.pth
```

Genera con `temperature=0` sobre las preguntas fijas y guarda el resultado a archivo. **Un checkpoint preentrenado sin ajuste fino no sabe responder en formato conversacional** — puede caer en bucles repitiendo su propia pregunta, o generar directamente texto sin sentido (fragmentos que parecen código, caracteres de relleno) — es el comportamiento esperado de un modelo que solo aprendió a continuar texto, no a conversar, no un fallo. Esta es la referencia contra la que se compara después, no algo que deba "salir bien" en sí mismo.

---

## Paso 4 — Lanzar el ajuste fino

```bash
EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_gui.py
```

La variable de entorno es obligatoria en Mac (bug conocido de PyTorch en MPS con este modelo) — lanzar sin ella arriesga un `bus error` a mitad del entrenamiento.

**Configuración en la interfaz:**
- **Archivo de Dataset SFT**: `datos/datasets/sft/profesor_dataset_sft_generalista.jsonl` (desde el 17 de septiembre: solo comportamiento general, sin identidad/honestidad/LLMs mezclados — eso va en LoRAs aparte, ver `MINI_GUIA_LANZAR_LORA.md`)
- **Épocas**: 2 (no más, salvo que una ronda anterior con 2 haya demostrado que hace falta más)
- **Batch Size**: 1
- **Gradient Accumulation Steps**: 16 (subido de 4 a 16 el 17 de septiembre, para gradientes más estables con lotes pequeños — no cambia el tiempo total, solo la frecuencia de actualización de pesos)
- **Learning Rate**: 0.00002

---

## Paso 5 — Mientras corre

No hace falta mirar constantemente. Al final de cada época aparecen solas 3 muestras (identidad + honestidad_1 + honestidad_2) con comprobación automática de solapamiento entre las dos de honestidad.

**Si aparece `⚠️ Las respuestas de honestidad_1 y honestidad_2 se parecen un X%...`**, esa es la señal temprana de sobreajuste — la época actual probablemente ya no conviene usarla como resultado final, aunque el entrenamiento siga.

---

## Paso 6 — Al terminar, verificar de verdad (nada de esto es opcional)

```bash
python3 chat_y_pruebas/comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth
```
Ahora sí debe decir **"DISTINTOS"** — si dice "IDÉNTICOS" aquí, algo impidió que el entrenamiento se guardara de verdad, sin importar el mensaje de "completado".

```bash
python3 chat_y_pruebas/probar_checkpoint_preguntas.py --tambien-con-muestreo
```
Compara contra los resultados guardados en el paso 3 — ¿las respuestas ahora tienen sentido? ¿la comprobación de solapamiento sigue saliendo limpia?

```bash
python3 chat_y_pruebas/chat_cli.py
```
3-5 preguntas que no estén en el conjunto fijo — la prueba real de cómo se comporta ante algo nuevo. **Este paso no es opcional, ni siquiera si el paso anterior salió perfecto**: el 17 de septiembre de 2026, un checkpoint pasó la batería de preguntas fijas sin ningún problema, y en chat libre respondía "Me llamo El Cid v3" a preguntas como "¿sabes programar?" — un patrón que las preguntas fijas, por repetir siempre lo mismo, nunca pudieron revelar. Prueba también alguna pregunta deliberadamente distinta a lo habitual, no solo variaciones de las preguntas fijas.

---

## Paso 7 — Solo si todo lo anterior fue bien

```bash
cp cerebro_el_cid_500M.pth cerebro_el_cid_500M_ajustefino_v1.pth
```

Al final, nunca nada más terminar el entrenamiento — no tiene sentido guardar con nombre propio un resultado que los pasos 6 todavía no confirmaron que sea bueno.

**Siguiente paso natural, desde el 17 de septiembre:** con la base generalista confirmada como sólida, el siguiente movimiento no es seguir ajustando el modelo completo — es entrenar los adaptadores LoRA (identidad, honestidad, experto en LLMs) encima de este checkpoint. Ver `MINI_GUIA_LANZAR_LORA.md`.

---

## Resumen de una línea

**Restaurar + verificar diversidad + línea base → lanzar con CPU forzado en Mac → vigilar los avisos por época → pesos distintos + preguntas fijas + conversación real → solo entonces, guardar con nombre propio.**

## Tabla de referencia rápida

| Paso | Comando | Qué confirma |
|---|---|---|
| 1 | `comparar_checkpoints.py` (antes) | Partes de un punto limpio, sin restos de rondas anteriores |
| 2 | `verificar_diversidad_redaccion.py` | El dataset no tiene redundancia de redacción sin controlar |
| 3 | `probar_checkpoint_preguntas.py --checkpoint ...preentrenado_v1.pth` | Línea base real, antes de tocar nada |
| 4 | `EL_CID_FORCE_DEVICE=cpu python3 entrenamiento/finetune_gui.py` | El entrenamiento en sí |
| 5 | (automático, dentro de finetune_gui.py) | Aviso temprano de sobreajuste, época por época |
| 6 | `comparar_checkpoints.py` (después) + `probar_checkpoint_preguntas.py` + `chat_cli.py` | Que cambió de verdad, que mejoró, y que funciona con preguntas nuevas |
| 7 | `cp ... _ajustefino_v1.pth` | Solo si el paso 6 confirmó que el resultado es bueno |
