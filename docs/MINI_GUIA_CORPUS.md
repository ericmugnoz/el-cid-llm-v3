# Mini guía — Preparar y mantener el corpus, paso a paso

*El ciclo completo del corpus de preentrenamiento, desde la ingesta inicial hasta el mantenimiento continuo. A diferencia del dataset SFT (que se usa una vez para el ajuste fino), el corpus es algo que vas a seguir ampliando y vigilando durante toda la vida del proyecto — de ahí que esta guía tenga una parte de "una vez al principio" y otra de "de vez en cuando, siempre".*

---

## Parte A — Ingesta inicial (la primera vez, o cada vez que añadas fuentes nuevas)

### Paso 1 — Si vas a ingerir PDFs locales, detecta los inválidos ANTES

```bash
python3 limpieza_y_mantenimiento/detectar_pdfs_invalidos.py
```

Escanea en dos niveles (cabecera `%PDF-` + apertura real con `pypdf`, con tiempo límite por archivo). Un solo PDF corrupto puede bloquear todo un lote de ingesta si no se detecta antes — mejor descartarlo aquí que a mitad del paso 2.

*Si vas a descargar de Hugging Face en vez de usar PDFs locales, sáltate este paso.*

### Paso 2 — Ingerir el corpus

```bash
# Descarga en streaming desde Hugging Face (sin bajar el dataset completo)
python3 limpieza_y_mantenimiento/preparar_corpus_bin.py huggingface --dataset HuggingFaceFW/fineweb-2 --config spa_Latn --objetivo-tokens 3000000000

# O una carpeta local de PDF/TXT, moviendo lo procesado a otra carpeta
python3 limpieza_y_mantenimiento/preparar_corpus_bin.py local --carpeta ./mis_libros --mover-a ./ya_procesados
```

Procesa por bloques, sin cargar el corpus completo en memoria — puedes cortar con Ctrl+C en cualquier momento, lo ya escrito se conserva.

### Paso 3 — Verificar que el `.bin` resultante está sano

```bash
python3 limpieza_y_mantenimiento/verificar_bin.py
```

Confirma que el archivo binario tokenizado no está corrupto ni truncado.

### Paso 4 — Solo si algo salió mal: reparar en emergencia

```bash
python3 limpieza_y_mantenimiento/reparar_bin.py
```

Úsalo únicamente si el paso 3 encontró un problema real — no como paso rutinario.

---

## Parte B — Diagnóstico y calidad (después de ingerir, o de vez en cuando)

### Paso 5 — Qué temas e idiomas tiene el corpus

```bash
python3 limpieza_y_mantenimiento/diagnostico_corpus_gui.py
```

Interfaz visual: reparto por área temática y por idioma, para saber si el corpus está equilibrado o si se está inclinando demasiado hacia un solo tipo de contenido.

### Paso 6 — Estimar la duplicación (por muestreo, no exhaustivo)

```bash
python3 limpieza_y_mantenimiento/auditar_duplicados_corpus.py
python3 limpieza_y_mantenimiento/auditar_duplicados_corpus.py --muestras 2000   # más muestras, más preciso, más lento
```

Con un corpus de miles de millones de tokens, comprobar duplicación exhaustiva sería lentísimo — esto toma una muestra aleatoria y estima la tasa real, suficiente para saber si el problema es generalizado o puntual.

---

## Parte C — Ampliar con contenido generado (opcional, cuando quieras más volumen)

### Paso 7 — Generar contenido original con Ollama

```bash
python3 generacion_datos/generar_corpus_ollama_gui.py          # interfaz, con rotación de temas por bancos
python3 generacion_datos/generar_corpus_ollama.py --limite 500 --generaciones-por-modelo 5   # consola, para dejar corriendo por SSH/tmux
```

Genera texto en tres categorías (código, razonamiento, narrativa), guardando en `datos/carpetas_datos/corpus_open/` — **separado** del corpus principal, no se mezcla automáticamente. Desde el 17 de septiembre, los temas de cada categoría se pueden escribir a mano, subir como archivos `.txt`, o cargar desde una carpeta entera con varios `.txt` dentro — los tres métodos se combinan automáticamente, sin duplicados.

**Si los "libros" te salen demasiado cortos**, activa el modo por secciones (checkbox en la interfaz, o `--por-secciones` en consola):

```bash
python3 generacion_datos/generar_corpus_ollama.py --por-secciones --n-secciones 5 --tokens-por-seccion 900 --limite 500
```

En vez de una sola llamada a Ollama con un tope de tokens fijo (el límite real de longitud del modo normal), pide primero un índice de secciones y genera cada una por separado, concatenando el resultado — libros bastante más largos de forma fiable, y además más coherentes (un modelo local mantiene mejor el hilo en una sección acotada que divagando miles de tokens seguidos en una sola pasada). Más lento, porque cuesta varias llamadas a Ollama por libro en vez de una.

### Paso 8 — Ver cuánto se ha acumulado, y cuánto falta

```bash
python3 limpieza_y_mantenimiento/analizar_corpus_open_gui.py
```

Compara lo acumulado en `corpus_open` contra el objetivo Chinchilla-óptimo (20 tokens/parámetro) de varios tamaños de modelo, con reparto por categoría e idioma — usa el tokenizador real del proyecto, no una estimación.

### Paso 9 — Incorporar `corpus_open` al corpus principal

```bash
python3 limpieza_y_mantenimiento/mantenimiento_corpus_gui.py     # pestaña "Incorporar corpus_open" (interfaz, hace las 3 cosas de esta Parte D también)
python3 generacion_datos/incorporar_corpus_open.py       # o solo esto, por consola
```

Fusiona con la misma deduplicación exacta + difusa de siempre. A partir de aquí, ese contenido ya es parte del corpus principal — vuelve al paso 3 si quieres reverificar.

---

## Parte D — Mantenimiento continuo (de vez en cuando, durante toda la vida del proyecto)

**Las tres siguientes viven juntas en `mantenimiento_corpus_gui.py`** (tres pestañas), o por separado en consola si lo prefieres:

### Paso 10 — Versionado: snapshots con fecha

```bash
python3 limpieza_y_mantenimiento/versionar_corpus.py snapshot --nota "antes de mezclar corpus_open"
python3 limpieza_y_mantenimiento/versionar_corpus.py listar
python3 limpieza_y_mantenimiento/versionar_corpus.py restaurar --nombre <nombre_del_snapshot>
```

Se conservan los 5 snapshots más recientes. Restaurar hace backup automático de emergencia antes de tocar nada.

### Paso 11 — Vigilancia: ¿ha crecido lo suficiente para reentrenar?

```bash
python3 limpieza_y_mantenimiento/vigilar_corpus.py
python3 limpieza_y_mantenimiento/vigilar_corpus.py --marcar-entrenado --nota "v1, 3 épocas"
```

Compara el tamaño actual contra el que tenía en el último entrenamiento, y recomienda si ya merece la pena plantearse reentrenar — nunca lanza nada automáticamente, solo informa.

---

## Atajo: un panel único para generar + limpiar (sin incorporar)

Si solo quieres los pasos 7 (generar) y una limpieza real antes de compartir el material -- por ejemplo, para contribuir a la idea de un corpus abierto sin tocar el corpus principal del proyecto --, hay un panel independiente que junta exactamente eso:

```bash
python3 limpieza_y_mantenimiento/panel_corpus_open_gui.py
```

Generar (interfaz o consola, con el modo por secciones incluido), limpiar y verificar (`limpiar_corpus_open_gui.py` -- duplicados, idioma, longitud, prefacios genéricos), y ver el progreso acumulado. Deliberadamente **no incluye** el paso 9 (incorporar al corpus principal) -- ese sigue siendo aparte.

## Resumen de una línea

**Ingerir → verificar → diagnosticar → (opcional: generar y ampliar) → mantener.** Las Partes A y B son sobre todo "la primera vez" (o cada vez que añadas una fuente nueva grande); la Parte D es continua, revísala cada pocas semanas o antes de plantearte un reentrenamiento.

## Tabla de referencia rápida

| Paso | Comando | Qué hace |
|---|---|---|
| 1 | `detectar_pdfs_invalidos.py` | Descarta PDFs corruptos antes de ingerir |
| 2 | `limpieza_y_mantenimiento/preparar_corpus_bin.py` | Ingiere el corpus (descarga o local) |
| 3 | `verificar_bin.py` | Confirma que el `.bin` está sano |
| 4 | `reparar_bin.py` | Solo si el paso 3 encontró un problema |
| 5 | `diagnostico_corpus_gui.py` | Reparto temático e idiomático |
| 6 | `auditar_duplicados_corpus.py` | Estima duplicación por muestreo |
| 7 | `generacion_datos/generar_corpus_ollama_gui.py` / `_cli` | Genera contenido nuevo en `datos/carpetas_datos/corpus_open/` |
| 8 | `analizar_corpus_open_gui.py` | Cuánto hay acumulado vs objetivo Chinchilla |
| 9 | `incorporar_corpus_open.py` | Fusiona `corpus_open` al corpus principal |
| 10 | `versionar_corpus.py` | Snapshots con fecha, restaurar si hace falta |
| 11 | `vigilar_corpus.py` | ¿Conviene ya reentrenar? |

*Los pasos 9-11 también están disponibles juntos, con interfaz visual, en `mantenimiento_corpus_gui.py`.*
