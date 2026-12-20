# Mini guía — Revisar y retomar tras una sesión larga sin supervisión

*Para cuando dejas `generacion_datos/generar_dataset_ollama_gui.py` (o `generacion_datos/generar_corpus_ollama_gui.py`) corriendo toda la noche, o varias horas sin mirar, y vuelves a retomarlo. En orden, cada vez.*

---

## Paso 1 — Comprobar qué pasó realmente mientras no mirabas

```bash
ls -t datos/cache_y_datasets/dataset_logs/ | head -3
```

Abre el log más reciente y ve al final:

```bash
tail -30 datos/cache_y_datasets/dataset_logs/generar_dataset_log_<fecha>.txt
```

Tres cosas a buscar, en orden de importancia:
- **¿Terminó sola por el límite de tandas, o se cortó antes?** Si ves `❌ N fallos seguidos -- deteniendo`, algo falló de forma repetida (Ollama caído, modelo no descargado) — hay que arreglarlo antes de relanzar, no solo volver a pulsar Iniciar.
- **¿Cuántas tandas completó realmente?** El contador `[N]` de cada línea te lo dice sin tener que contar manualmente.
- **¿Hay avisos de rotación o saturación repetidos?** (`🔀 Rotando...`, `⚠️ Todos los temas...`) No son un error, pero muchos seguidos son señal de que convendría escribir más temas a mano la próxima vez.

---

## Paso 2 — El ciclo de limpieza de siempre

```bash
python3 limpieza_y_mantenimiento/verificar_carpeta_generada.py
```
Revisa toda la carpeta generada de una vez (duplicados, plantillas, inglés, metacomentario, código roto, diversidad de redacción) y produce `dataset_carpeta_verificada_limpio.txt`.

```bash
python3 generacion_datos/ampliar_dataset_txt_gui.py
```
Sube ese archivo. Confirma que el recuento de líneas después = antes + lo importado — si no cuadra exactamente, algo se perdió por el camino.

```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --dry-run
```
Si sale algo que podar:
```bash
python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --max-por-grupo 3
```

```bash
python3 limpieza_y_mantenimiento/verificar_dataset_sft.py
```
Confirmación final: "X de X limpio" antes de dar la tanda por buena.

---

## Paso 3 — Los dos vistazos visuales (opcionales, pero rápidos)

```bash
python3 limpieza_y_mantenimiento/analizar_temas_dataset_gui.py
```
De qué trató la sesión de anoche — si un tema se disparó por encima de los demás, es la señal para ajustar los temas de la próxima tanda.

```bash
python3 chat_y_pruebas/resumen_calidad_modelos_gui.py
```
Qué modelos locales rindieron mejor durante la noche — candidatos claros a quitar de la rotación si alguno tiene una tasa de éxito muy baja.

---

## Paso 4 — Decidir cómo sigues

| Si... | Entonces... |
|---|---|
| Ya llegaste al objetivo (3.000-4.000) | Pasa al relanzamiento del ajuste fino con `GUIA_COMPLETA_DE_PRUEBAS.md` |
| Falta bastante todavía | Vuelve a lanzar `generacion_datos/generar_dataset_ollama_gui.py` con un nuevo límite de tandas |
| La sesión se cortó por fallos repetidos | Comprueba que Ollama está corriendo (`ollama serve`) y que los modelos de la rotación siguen instalados (`ollama list`) antes de relanzar |
| Un modelo concreto rindió muy mal | Quítalo de la categoría correspondiente en `generacion_datos/generar_dataset_ollama_gui.py` antes de la próxima sesión larga |

---

## Resumen de una línea

**Revisar el log → limpiar → importar → podar si hace falta → verificar → (opcional) vistazo visual → decidir si sigues generando o pasas al ajuste fino.** Mismo ciclo de siempre, con un primer paso extra: mirar qué pasó de verdad mientras no estabas mirando.
