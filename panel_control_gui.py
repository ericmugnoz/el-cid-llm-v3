"""
panel_control_gui.py

Panel de control unificado de El Cid v3: un único punto de entrada desde
el que descubrir, entender, y abrir TODAS las herramientas del proyecto,
organizadas por etapa del flujo de trabajo -- pensado para que alguien
que no conoce el proyecto (un compañero de equipo, otra persona de una
empresa/institución) pueda usarlo sin memorizar quince comandos.

DISEÑO: en vez de fusionar los ~10 GUIs existentes en un solo proceso de
Python (arriesgado -- varios cargan el modelo entrenado en memoria por
separado, y fusionarlos multiplicaría el uso de RAM/GPU sin necesidad,
además de arriesgar bugs nuevos en código ya probado), cada herramienta
se lanza como su PROPIO proceso independiente, en un puerto fijo y
predecible, y este panel la incrusta en la misma ventana mediante un
iframe -- misma experiencia unificada de "todo en un sitio", sin fusionar
nada por debajo.

Requiere: pip install gradio --break-system-packages

Uso:
    python3 panel_control_gui.py
"""
import os
import socket
import subprocess
import sys
import time

import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# REGISTRO DE HERRAMIENTAS -- añadir aquí cualquier herramienta nueva del
# proyecto es la única forma de que aparezca en el panel.
# ==============================================================================
# tipo "gui": tiene interfaz web, se puede abrir e incrustar en el panel.
# tipo "cli": solo consola, se muestra el comando exacto a ejecutar.
HERRAMIENTAS = [
    # --- 1. Preparar el corpus ---
    {"id": "preparar_corpus", "icono": "📥", "categoria": "1. Preparar el corpus", "nombre": "Preparar corpus (descarga/ingesta)",
     "descripcion": "Descarga texto masivo desde Hugging Face o ingiere una carpeta local de PDF/TXT, con deduplicación exacta y difusa.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/preparar_corpus_bin.py huggingface --dataset HuggingFaceFW/fineweb-2 --config spa_Latn --objetivo-tokens 3000000000\npython3 limpieza_y_mantenimiento/preparar_corpus_bin.py local --carpeta ./mis_libros --mover-a ./ya_procesados"},
    {"id": "verificar_bin", "icono": "🩺", "categoria": "1. Preparar el corpus", "nombre": "Verificar salud del corpus",
     "descripcion": "Comprueba que el .bin tiene tamaño correcto y tokens válidos, con muestras de texto decodificado.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/verificar_bin.py"},
    {"id": "reparar_bin", "icono": "🚑", "categoria": "1. Preparar el corpus", "nombre": "Reparar corpus (emergencia)",
     "descripcion": "Repara un .bin con tamaño impar tras un corte a mitad de escritura, con copia de seguridad automática.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/reparar_bin.py"},
    {"id": "detectar_pdfs", "icono": "📄", "categoria": "1. Preparar el corpus", "nombre": "Detectar PDFs inválidos",
     "descripcion": "Escanea en dos niveles (cabecera + apertura real) los PDFs pendientes de procesar, antes de ingerirlos.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/detectar_pdfs_invalidos.py"},
    {"id": "auditar_duplicados", "icono": "🔍", "categoria": "1. Preparar el corpus", "nombre": "Auditar duplicados del corpus (muestreo)",
     "descripcion": "Estima la tasa real de duplicación (exacta + difusa) tomando una muestra aleatoria, sin reprocesar los miles de millones de tokens completos.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/auditar_duplicados_corpus.py\npython3 limpieza_y_mantenimiento/auditar_duplicados_corpus.py --muestras 2000"},

    # --- 2. Generación de contenido con IA local ---
    {"id": "generar_corpus", "icono": "🤖", "categoria": "2. Generación con IA local (Ollama)", "nombre": "Generar corpus original (interfaz)",
     "descripcion": "Genera texto original con tus modelos locales de Ollama, por categorías, con rotación automática de temas. Modo opcional por secciones (índice + una llamada por sección) para libros más largos y coherentes.",
     "tipo": "gui", "script": "generacion_datos/generar_corpus_ollama_gui.py", "puerto": 7865},
    {"id": "generar_corpus_cli", "icono": "⌨️", "categoria": "2. Generación con IA local (Ollama)", "nombre": "Generar corpus original (consola)",
     "descripcion": "Misma generación que la interfaz, pero para dejar corriendo en segundo plano por SSH/tmux, sin necesidad de navegador. Añade --por-secciones para libros más largos y coherentes.",
     "tipo": "cli", "comando": "python3 generacion_datos/generar_corpus_ollama.py --limite 500 --generaciones-por-modelo 5\npython3 generacion_datos/generar_corpus_ollama.py --por-secciones --n-secciones 5 --tokens-por-seccion 900 --limite 500"},
    {"id": "limpiar_corpus_open", "icono": "🧹", "categoria": "2. Generación con IA local (Ollama)", "nombre": "Limpiar y verificar corpus_open",
     "descripcion": "Revisa TODO lo generado en carpetas_datos/corpus_open/ de una vez: duplicados entre archivos, idioma, longitud mínima, y aviso de prefacios genéricos. Los problemáticos se mueven (nunca se borran) a carpetas_datos/corpus_open_descartado/.",
     "tipo": "gui", "script": "limpieza_y_mantenimiento/limpiar_corpus_open_gui.py", "puerto": 7872},
    {"id": "generar_dataset", "icono": "🎓", "categoria": "2. Generación con IA local (Ollama)", "nombre": "Generar dataset de ajuste fino",
     "descripcion": "Genera ejemplos P:/R:/--- (respuesta directa, sin razonamiento intermedio) con un perfil elegido (Programador, Científico, Escritor, Experto en LLMs, Cotidiano, Historia y Cultura, Ciencia Aplicada, Psicología y Comportamiento...), con autogeneración de temas opcional, carga de temas desde archivos .txt o carpeta, y elección de modelo concreto en 'Personalizado' (incluidos modelos añadidos a mano).",
     "tipo": "gui", "script": "generacion_datos/generar_dataset_ollama_gui.py", "puerto": 7866},
    {"id": "resumen_calidad_modelos", "icono": "📊", "categoria": "2. Generación con IA local (Ollama)", "nombre": "Comparar calidad entre modelos locales (consola)",
     "descripcion": "Lee el log automático de cada tanda generada y muestra qué modelos locales dan mejores resultados y cuáles conviene descartar, ordenados por tasa de éxito.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/resumen_calidad_modelos.py"},
    {"id": "resumen_calidad_modelos_gui", "icono": "📈", "categoria": "2. Generación con IA local (Ollama)", "nombre": "Comparar calidad entre modelos locales (gráficas)",
     "descripcion": "Misma comparación que la versión de consola, con una gráfica de barras de la tasa de éxito por modelo en vez de una tabla de texto.",
     "tipo": "gui", "script": "chat_y_pruebas/resumen_calidad_modelos_gui.py", "puerto": 7873},

    # --- 3. Datasets de ajuste fino ---
    {"id": "crear_dataset_grande", "icono": "🌱", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Crear el primer dataset (plantillas base)",
     "descripcion": "Punto de partida: crea profesor_dataset_500M.jsonl si no existe, con ~55 ejemplos ya escritos y verificados (técnico, programación, comunicación, honestidad).",
     "tipo": "cli", "comando": "python3 generacion_datos/crear_dataset_grande.py"},
    {"id": "verificar_carpeta_generada", "icono": "✅", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Verificar carpeta generada (antes de importar)",
     "descripcion": "Revisa TODOS los .txt de una tanda generada de una vez (duplicados, plantillas sin rellenar, inglés, metacomentario de formato, código roto) y genera `dataset_carpeta_verificada_limpio.txt` en la raíz del proyecto, listo para importar sin pasos manuales.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/verificar_carpeta_generada.py"},
    {"id": "ampliar_dataset", "icono": "📤", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Importar TXT (a mano o generados)",
     "descripcion": "Sube archivos .txt en formato P:/R:/--- (o P:/THOUGHT:/R:/--- de datasets antiguos, el THOUGHT se descarta automáticamente al importar) al dataset SFT compartido, con vista previa y deduplicación exacta + difusa.",
     "tipo": "gui", "script": "generacion_datos/ampliar_dataset_txt_gui.py", "puerto": 7864},
    {"id": "verificar_dataset_sft", "icono": "🩺", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Verificar salud del dataset SFT",
     "descripcion": "JSON/estructura válidos, código Python roto, duplicados, longitud frente a la ventana de contexto, balance de <thought> si quedara alguno de datasets antiguos, y metacomentario de formato (el modelo narrando su propio proceso en vez de responder).",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/verificar_dataset_sft.py"},
    {"id": "limpiar_dataset_sft", "icono": "🧹", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Limpiar dataset SFT automáticamente",
     "descripcion": "Elimina del dataset consolidado cualquier entrada marcada por verificar_dataset_sft.py (duplicados, código roto, demasiado largas, <thought> desbalanceado si quedara alguno, metacomentario de formato), con copia de seguridad automática antes de tocar nada.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/limpiar_dataset_sft.py --dry-run\npython3 limpieza_y_mantenimiento/limpiar_dataset_sft.py"},
    {"id": "verificar_diversidad", "icono": "🔁", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Verificar diversidad de redacción (consola)",
     "descripcion": "Detecta grupos de respuestas con CONTENIDO distinto pero una forma de EMPEZAR casi idéntica -- la deduplicación normal no lo ve. Encontrada tras un sobreajuste real el 15 de septiembre de 2026.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/verificar_diversidad_redaccion.py"},
    {"id": "verificar_diversidad_gui", "icono": "📈", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Verificar diversidad de redacción (gráficas)",
     "descripcion": "Misma detección exacta que la versión de consola, con gráfica de barras (grupos más grandes) y de tarta (proporción sana vs redundante), más una tabla con el detalle.",
     "tipo": "gui", "script": "limpieza_y_mantenimiento/verificar_diversidad_redaccion_gui.py", "puerto": 7870},
    {"id": "podar_dataset", "icono": "✂️", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Podar redundancia de redacción",
     "descripcion": "Recorta cada grupo detectado por verificar_diversidad_redaccion.py hasta dejar como máximo N entradas (3 por defecto), conservando las primeras. Copia de seguridad automática.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/podar_dataset_redundante.py --dry-run\npython3 limpieza_y_mantenimiento/podar_dataset_redundante.py --max-por-grupo 3"},
    {"id": "analizar_temas_dataset", "icono": "🏷️", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Analizar temas del dataset",
     "descripcion": "Clasifica cada entrada por su contenido real (Programación, LLMs/IA, Ciencia, Historia, Literatura...) y muestra el reparto en una gráfica de barras -- para ver si el dataset se inclina demasiado hacia un solo tema.",
     "tipo": "gui", "script": "limpieza_y_mantenimiento/analizar_temas_dataset_gui.py", "puerto": 7871},
    {"id": "descargar_dataset_hf", "icono": "⬇️", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Descargar dataset de Hugging Face",
     "descripcion": "Descarga un dataset de instrucciones en español desde Hugging Face y lo convierte al formato del proyecto (user+assistant). Revisa siempre una muestra antes de importar -- algunos datasets públicos tienen plantillas muy repetitivas o estilo markdown que no encaja con el dataset propio.",
     "tipo": "cli", "comando": "python3 generacion_datos/descargar_dataset_hf.py --n 5000 --salida hf_spanish_5k.jsonl"},
    {"id": "limpiar_thought", "icono": "🪶", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Eliminar razonamiento <thought> de datasets antiguos",
     "descripcion": "Elimina bloques <thought>...</thought> de datasets JSONL, dejando solo la respuesta final. Un modelo de 530M no tiene capacidad real para chain-of-thought genuino -- el razonamiento memorizaba patrones formales sin contenido real y contaminaba el estilo entre categorías.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/limpiar_thought_datasets.py --dry-run\npython3 limpieza_y_mantenimiento/limpiar_thought_datasets.py"},
    {"id": "añadir_system_prompt", "icono": "🪪", "categoria": "3. Datasets de ajuste fino (SFT)", "nombre": "Añadir system prompt a los datasets",
     "descripcion": "Añade un system prompt idéntico (identidad, idioma, política de honestidad) al inicio de cada ejemplo de todos los datasets del proyecto -- fija el comportamiento base del modelo de forma consistente en el 100% de las filas.",
     "tipo": "cli", "comando": "python3 generacion_datos/añadir_system_prompt.py --dry-run\npython3 generacion_datos/añadir_system_prompt.py"},

    # --- 4. Entrenamiento ---
    {"id": "entrenar", "icono": "🏋️", "categoria": "4. Entrenamiento", "nombre": "Pre-entrenamiento (local, interfaz)",
     "descripcion": "Procesa libros nuevos y entrena el modelo base, con pausa segura y checkpoints protegidos.",
     "tipo": "gui", "script": "entrenamiento/entrenar_gui.py", "puerto": 7861},
    {"id": "entrenar_nube", "icono": "☁️", "categoria": "4. Entrenamiento", "nombre": "Pre-entrenamiento (GPU alquilada)",
     "descripcion": "Sin interfaz gráfica, pensado para correr por SSH/tmux en una GPU alquilada (vast.ai, RunPod...). Detecta multi-GPU automáticamente con torchrun.",
     "tipo": "cli", "comando": "python3 entrenamiento/entrenar_nube.py --epochs 1 --batch-size 8 --lr 3e-4\ntorchrun --nproc_per_node=N entrenamiento/entrenar_nube.py --epochs 1 --batch-size 8 --lr 3e-4"},
    {"id": "vigilar_reiniciar", "icono": "🔄", "categoria": "4. Entrenamiento", "nombre": "Auto-reinicio ante caídas (nube)",
     "descripcion": "Envuelve entrenar_nube.py y lo relanza solo si muere de forma inesperada, reanudando desde el último checkpoint. Se detiene solo si hay demasiados reinicios seguidos.",
     "tipo": "cli", "comando": "chmod +x monitorizacion_nube/vigilar_y_reiniciar.sh\n./monitorizacion_nube/vigilar_y_reiniciar.sh --epochs 1 --batch-size 4 --lr 3e-4"},
    {"id": "vigilar_memoria", "icono": "📟", "categoria": "4. Entrenamiento", "nombre": "Vigilancia de memoria (nube)",
     "descripcion": "Registra periódicamente el uso real de memoria del contenedor (no la del host, engañosa) y de la GPU, en un log independiente -- para tener rastro si el proceso muere sin dejar ningún error.",
     "tipo": "cli", "comando": "chmod +x monitorizacion_nube/vigilar_memoria.sh\nnohup ./monitorizacion_nube/vigilar_memoria.sh 60 > /dev/null 2>&1 &"},
    {"id": "vigilar_backup_drive", "icono": "💾", "categoria": "4. Entrenamiento", "nombre": "Backup automático a Google Drive (nube)",
     "descripcion": "Sube el checkpoint a Drive cada cierto tiempo vía rclone, con orden seguro (sube primero, confirma, y solo entonces reemplaza la versión anterior) -- nunca te deja sin ningún backup válido.",
     "tipo": "cli", "comando": "chmod +x monitorizacion_nube/vigilar_backup_drive.sh\nnohup ./monitorizacion_nube/vigilar_backup_drive.sh drive 14400 > /dev/null 2>&1 &"},
    {"id": "finetune", "icono": "🎯", "categoria": "4. Entrenamiento", "nombre": "Ajuste fino completo (SFT)",
     "descripcion": "Ajusta los 530M de parámetros sobre el dataset SFT generalista (comportamiento conversacional general, sin identidad ni honestidad ni conocimiento técnico de LLMs mezclados -- eso va en LoRAs aparte). Con backup automático y protección ante inestabilidad. En Mac con Apple Silicon, lánzalo con EL_CID_FORCE_DEVICE=cpu por delante si sufres el bug conocido de MPS.",
     "tipo": "gui", "script": "entrenamiento/finetune_gui.py", "puerto": 7867},
    {"id": "finetune_lora", "icono": "🧩", "categoria": "4. Entrenamiento", "nombre": "Ajuste fino con LoRA (comportamientos específicos)",
     "descripcion": "Congela el modelo base por completo y entrena solo un adaptador pequeño (~1,2% de los parámetros, cubriendo atención + MLP) sobre un dataset específico -- identidad, honestidad, o experto en LLMs, cada uno en su propio adaptador .pth de pocos MB, sin arriesgar contaminar el resto del comportamiento del modelo. En Mac, lánzalo también con EL_CID_FORCE_DEVICE=cpu por delante.",
     "tipo": "gui", "script": "entrenamiento/finetune_lora_gui.py", "puerto": 7874},
    {"id": "test_lora_smoke", "icono": "🧪", "categoria": "4. Entrenamiento", "nombre": "Test de humo (LoRA)",
     "descripcion": "Confirma en segundos, con un modelo pequeño de prueba, que aplicar LoRA no cambia la salida del modelo antes de entrenar nada (B inicializado a cero), que los parámetros entrenables bajan como se espera, y que guardar/cargar el adaptador reproduce los pesos exactos -- corre esto SIEMPRE antes de un entrenamiento LoRA real.",
     "tipo": "cli", "comando": "python3 entrenamiento/test_lora_smoke.py"},

    # --- 5. Diagnóstico y pruebas ---
    {"id": "test_rope", "icono": "🧪", "categoria": "5. Diagnóstico y pruebas", "nombre": "Test de humo (arquitectura)",
     "descripcion": "Confirma en segundos que el modelo con RoPE funciona sin errores, antes de comprometerse a un entrenamiento largo.",
     "tipo": "cli", "comando": "python3 entrenamiento/test_rope_smoke.py"},
    {"id": "test_multi_gpu", "icono": "🧪", "categoria": "5. Diagnóstico y pruebas", "nombre": "Test multi-GPU",
     "descripcion": "Confirma sincronización real de gradientes entre GPUs, antes de lanzar un entrenamiento distribuido largo.",
     "tipo": "cli", "comando": "torchrun --nproc_per_node=N entrenamiento/test_multi_gpu.py"},
    {"id": "benchmark_entrenamiento", "icono": "⏱️", "categoria": "5. Diagnóstico y pruebas", "nombre": "Benchmark de entrenamiento",
     "descripcion": "Mide la velocidad real (tokens/segundo) en tu hardware con distintos batch_size, antes de lanzar nada largo.",
     "tipo": "cli", "comando": "python3 entrenamiento/benchmark_entrenamiento.py"},
    {"id": "benchmark_inferencia", "icono": "⏱️", "categoria": "5. Diagnóstico y pruebas", "nombre": "Benchmark de inferencia (caché KV)",
     "descripcion": "Mide la mejora real de la caché KV en generación de texto, con prompts cortos y largos.",
     "tipo": "cli", "comando": "python3 entrenamiento/benchmark_inferencia.py"},
    {"id": "diagnostico_corpus", "icono": "🔬", "categoria": "5. Diagnóstico y pruebas", "nombre": "Diagnóstico del corpus",
     "descripcion": "Salud del .bin y análisis de qué áreas temáticas tienen más o menos presencia.",
     "tipo": "gui", "script": "limpieza_y_mantenimiento/diagnostico_corpus_gui.py", "puerto": 7863},
    {"id": "diagnostico_modelo", "icono": "🔬", "categoria": "5. Diagnóstico y pruebas", "nombre": "Diagnóstico del modelo entrenado",
     "descripcion": "Perplejidad y salud general del checkpoint ya entrenado.",
     "tipo": "gui", "script": "chat_y_pruebas/diagnostico_gui.py", "puerto": 7888},
    {"id": "diagnostico_checkpoint", "icono": "🔬", "categoria": "5. Diagnóstico y pruebas", "nombre": "Diagnóstico de carga del checkpoint",
     "descripcion": "Distingue con certeza entre tres causas de un chat que responde mal: el checkpoint no cargó de verdad, un problema del backend acelerado (ej. el bug de MPS en Apple Silicon), o un desajuste del tokenizador -- mide la pérdida real en CPU antes que nada.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/diagnostico_checkpoint.py"},
    {"id": "comparar_checkpoints", "icono": "⚖️", "categoria": "5. Diagnóstico y pruebas", "nombre": "Comparar dos checkpoints (pesos)",
     "descripcion": "Compara los pesos de dos checkpoints tensor a tensor -- o son idénticos, o no, sin ambigüedad. La comprobación que reveló que un ajuste fino \"completado exitosamente\" no había cambiado ni un peso.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/comparar_checkpoints.py cerebro_el_cid_500M_preentrenado_v1.pth cerebro_el_cid_500M.pth"},
    {"id": "probar_checkpoint_preguntas", "icono": "❓", "categoria": "5. Diagnóstico y pruebas", "nombre": "Probar checkpoint con preguntas fijas",
     "descripcion": "Genera con temperature=0 sobre el conjunto fijo de preguntas (identidad, conocimiento, honestidad...), con el system prompt del proyecto, para comparar checkpoints de forma justa -- y avisa solo si dos respuestas se parecen demasiado entre sí (plantilla memorizada).",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/probar_checkpoint_preguntas.py --tambien-con-muestreo"},
    {"id": "probar_adaptador_lora", "icono": "🧩", "categoria": "5. Diagnóstico y pruebas", "nombre": "Probar checkpoint base + adaptador LoRA",
     "descripcion": "Igual que 'Probar checkpoint con preguntas fijas', pero cargando un checkpoint base junto con un adaptador LoRA en vez de un checkpoint de ajuste fino completo -- permite comparar el efecto real de un adaptador en igualdad de condiciones.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/probar_adaptador_lora.py --adaptador datos/adaptadores/adaptador_identidad.pth --tambien-con-muestreo"},
    {"id": "analizar_corpus_open", "icono": "📈", "categoria": "5. Diagnóstico y pruebas", "nombre": "Progreso de corpus_open",
     "descripcion": "Mide el contenido generado con Ollama y lo compara contra el objetivo de 500M/1B/7B/14B/27B, por categoría e idioma.",
     "tipo": "gui", "script": "limpieza_y_mantenimiento/analizar_corpus_open_gui.py", "puerto": 7869},

    # --- 6. Mantenimiento del corpus ---
    {"id": "mantenimiento", "icono": "🔧", "categoria": "6. Mantenimiento del corpus", "nombre": "Versionado, vigilancia e incorporación (interfaz)",
     "descripcion": "Snapshots del corpus, aviso de cuándo merece la pena reentrenar, e incorporación de corpus_open -- las tres en una sola interfaz.",
     "tipo": "gui", "script": "limpieza_y_mantenimiento/mantenimiento_corpus_gui.py", "puerto": 7868},
    {"id": "versionar_corpus_cli", "icono": "🗂️", "categoria": "6. Mantenimiento del corpus", "nombre": "Snapshots del corpus (consola)",
     "descripcion": "Crear, listar y restaurar snapshots del corpus, con backup automático de emergencia antes de restaurar.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/versionar_corpus.py snapshot --nota \"antes de mezclar corpus_open\"\npython3 limpieza_y_mantenimiento/versionar_corpus.py listar\npython3 limpieza_y_mantenimiento/versionar_corpus.py restaurar --nombre <nombre_del_snapshot>"},
    {"id": "vigilar_corpus_cli", "icono": "👁️", "categoria": "6. Mantenimiento del corpus", "nombre": "Vigilar crecimiento (consola)",
     "descripcion": "Compara el corpus actual contra el último entrenamiento registrado y recomienda si merece la pena reentrenar. Nunca lanza nada automáticamente.",
     "tipo": "cli", "comando": "python3 limpieza_y_mantenimiento/vigilar_corpus.py\npython3 limpieza_y_mantenimiento/vigilar_corpus.py --marcar-entrenado --nota \"v1, 3 épocas\""},
    {"id": "incorporar_corpus_open_cli", "icono": "➕", "categoria": "6. Mantenimiento del corpus", "nombre": "Incorporar corpus_open (consola)",
     "descripcion": "Fusiona el contenido generado con Ollama al corpus principal, con deduplicación exacta + difusa.",
     "tipo": "cli", "comando": "python3 generacion_datos/incorporar_corpus_open.py"},

    # --- 7. Usar el modelo ---
    {"id": "chat", "icono": "💬", "categoria": "7. Usar el modelo", "nombre": "Chat con El Cid v3 (interfaz)",
     "descripcion": "Interfaz de chat completa: gestor de conversaciones, RAG con documentos, exportación a .txt.",
     "tipo": "gui", "script": "chat_y_pruebas/chat_interface.py", "puerto": 7862},
    {"id": "chat_cli", "icono": "⌨️", "categoria": "7. Usar el modelo", "nombre": "Chat con El Cid v3 (consola)",
     "descripcion": "Mismo chat, sin interfaz gráfica -- streaming en tiempo real, historial dentro de la sesión, comandos /salir /nuevo /ayuda. Usa --device cpu si tu Mac sufre el bug conocido de MPS con este modelo a tamaño completo.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/chat_cli.py\npython3 chat_y_pruebas/chat_cli.py --device cpu --temperatura 0.9 --top-k 60"},
    {"id": "probar_chat_directo", "icono": "⚡", "categoria": "7. Usar el modelo", "nombre": "Probar chat (consola, rápido)",
     "descripcion": "Genera una respuesta de prueba directamente en la terminal, sin necesidad de abrir ninguna interfaz -- útil para una comprobación rápida tras entrenar.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/probar_chat_directo.py"},
    {"id": "test_chat", "icono": "🧪", "categoria": "7. Usar el modelo", "nombre": "Test de chat automatizado",
     "descripcion": "Prueba automatizada de generación con formato ChatML, pensada para detectar regresiones tras cambios en el modelo o el tokenizador.",
     "tipo": "cli", "comando": "python3 chat_y_pruebas/test_chat.py"},
    {"id": "exportar_gguf", "icono": "📦", "categoria": "7. Usar el modelo", "nombre": "Exportar a GGUF",
     "descripcion": "Exporta el checkpoint entrenado a formato GGUF, para usarlo con llama.cpp u Ollama fuera de este proyecto.",
     "tipo": "cli", "comando": "python3 exportacion/exportar_gguf.py"},
]

# Procesos lanzados en esta sesión del panel: id_herramienta -> Popen
_procesos = {}


def _esta_corriendo(id_herramienta):
    p = _procesos.get(id_herramienta)
    return p is not None and p.poll() is None  # poll() None = sigue vivo


def _puerto_respondiendo(puerto, timeout=0.5):
    """ True si algo (lo que sea) ya acepta conexiones en ese puerto. """
    try:
        with socket.create_connection(("127.0.0.1", puerto), timeout=timeout):
            return True
    except OSError:
        return False


def _esperar_puerto_listo(puerto, timeout_maximo=45, intervalo=0.5):
    """
    Sondea 127.0.0.1:puerto hasta que acepta conexiones (el servidor
    Gradio del proceso hijo ya está listo) o se agota timeout_maximo.
    Mucho más fiable que una espera fija: herramientas que cargan el
    modelo en memoria (chat, diagnóstico, ajuste fino) tardan bastante
    más en arrancar que las que no, así que un `time.sleep()` fijo
    siempre acaba siendo insuficiente para unas y excesivo para otras.

    Devuelve True si el puerto respondió a tiempo, False si se agotó el
    timeout (en cuyo caso quien llame decide cómo avisar).
    """
    tiempo_transcurrido = 0.0
    while tiempo_transcurrido < timeout_maximo:
        try:
            with socket.create_connection(("127.0.0.1", puerto), timeout=1):
                return True
        except OSError:
            time.sleep(intervalo)
            tiempo_transcurrido += intervalo
    return False


def lanzar_herramienta(id_herramienta):
    """
    Lanza (si no está ya corriendo) el proceso de una herramienta GUI en
    su puerto fijo. Cada herramienta es un proceso de Python COMPLETAMENTE
    independiente -- ver el docstring del módulo para el porqué.

    Devuelve un mensaje de estado; la apertura de la pestaña nueva la
    dispara el JavaScript del botón (ver la interfaz más abajo), DESPUÉS
    de que esta función termine -- así dejamos tiempo a que el servidor
    del proceso hijo arranque antes de intentar cargarlo.
    """
    herramienta = next((h for h in HERRAMIENTAS if h["id"] == id_herramienta), None)
    if herramienta is None or herramienta["tipo"] != "gui":
        return "❌ Herramienta no encontrada o no tiene interfaz web."

    puerto = herramienta["puerto"]

    if _esta_corriendo(id_herramienta):
        return f"ℹ️ '{herramienta['nombre']}' ya estaba abierta (puerto {puerto}) -- usa el enlace de abajo."

    # NUEVO: si el puerto YA responde pero esta sesión del panel no lanzó
    # ningún proceso ahí, es casi seguro un proceso HUÉRFANO de una prueba
    # anterior del panel (el registro _procesos vive en memoria y se
    # resetea cada vez que se reinicia panel_control_gui.py, pero los
    # procesos ya lanzados siguen corriendo de fondo). Lanzar uno nuevo
    # encima fallaría al enlazar el puerto, y el sondeo vería el proceso
    # VIEJO como si fuera el nuevo -- justo la confusión de "las dos
    # herramientas abren lo mismo". Mejor avisar claro que asumir en silencio.
    if _puerto_respondiendo(puerto):
        return (
            f"⚠️ El puerto {puerto} ya tiene algo respondiendo, pero no lo lanzó esta sesión del "
            f"panel -- probablemente un proceso huérfano de una prueba anterior. "
            f"En una terminal: `lsof -ti:{puerto} | xargs kill -9`, y vuelve a pulsar 'Preparar'."
        )

    script_path = os.path.join(BASE_DIR, herramienta["script"])
    env = {**os.environ, "GRADIO_SERVER_PORT": str(puerto), "GRADIO_SERVER_NAME": "127.0.0.1"}
    proceso = subprocess.Popen(
        [sys.executable, script_path],
        cwd=BASE_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _procesos[id_herramienta] = proceso

    listo = _esperar_puerto_listo(puerto)
    if listo:
        return f"✅ '{herramienta['nombre']}' lista en el puerto {puerto} -- abriendo pestaña nueva..."
    else:
        return (f"⚠️ '{herramienta['nombre']}' está tardando más de lo normal en arrancar "
                f"(puerto {puerto}). Se abre igualmente la pestaña -- si sale en blanco, "
                f"recárgala en unos segundos.")


def detener_herramienta(id_herramienta):
    """
    Devuelve (mensaje_estado, "") -- el segundo valor vacío limpia el
    enlace "Abrir en pestaña nueva" que pudiera estar visible, para que no
    quede ahí sugiriendo que la herramienta sigue disponible cuando ya se
    acaba de detener (clicarlo llevaría a un puerto muerto).
    """
    herramienta = next((h for h in HERRAMIENTAS if h["id"] == id_herramienta), None)
    nombre = herramienta["nombre"] if herramienta else id_herramienta

    if not _esta_corriendo(id_herramienta):
        return f"ℹ️ '{nombre}' no estaba corriendo.", ""

    _procesos[id_herramienta].terminate()
    return f"⏹️ '{nombre}' detenida.", ""


def detener_todas(n_componentes_a_limpiar):
    """
    n_componentes_a_limpiar: cuántos pares (estado, enlace) hay que limpiar
    en la interfaz -- se pasa desde fuera porque esta función no conoce los
    componentes de Gradio, solo cuántos hay.

    Devuelve (mensaje_general, "", "", "", ...) -- una cadena vacía por
    cada campo de estado/enlace, para que ninguna herramienta se quede con
    un botón "Abrir en pestaña nueva" apuntando a un proceso ya muerto.
    """
    detenidas = []
    for id_herramienta, proceso in list(_procesos.items()):
        if proceso.poll() is None:
            proceso.terminate()
            detenidas.append(id_herramienta)
    mensaje = f"⏹️ Detenidas: {', '.join(detenidas) if detenidas else '(ninguna estaba corriendo)'}"
    return (mensaje, *([""] * n_componentes_a_limpiar))


# ==============================================================================
# INTERFAZ GRÁFICA
# ==============================================================================

# Los 6 pasos que se usan a diario durante la fase actual del proyecto
# (iterar el dataset SFT + probar el modelo) -- se muestran primero, sin
# tener que desplegar ninguna categoría, para no tener que buscarlos entre
# las ~35 herramientas cada vez. El resto sigue disponible más abajo,
# organizado por categoría, para cuando haga falta algo menos frecuente.
IDS_ACCESO_RAPIDO = [
    "chat", "generar_dataset", "verificar_carpeta_generada",
    "ampliar_dataset", "verificar_dataset_sft", "limpiar_dataset_sft",
    "finetune", "finetune_lora",
]

# NUEVO: icono y descripción de PROPÓSITO por categoría -- no qué hace cada
# herramienta suelta (eso ya lo explica su propia tarjeta), sino para qué
# sirve la ETAPA completa, para alguien que no conoce el proyecto y llega
# directamente a una pestaña sin haber leído nada más.
CATEGORIAS_INFO = {
    "1. Preparar el corpus": (
        "📚",
        "El corpus es el texto masivo (miles de millones de tokens) sobre el que se "
        "preentrena el modelo desde cero. Aquí se descarga o ingiere, se verifica que "
        "el archivo resultante esté sano, y se repara si algo sale mal a mitad."
    ),
    "2. Generación con IA local (Ollama)": (
        "🤖",
        "Usa tus propios modelos locales (vía Ollama) para generar contenido original "
        "-- tanto para ampliar el corpus de preentrenamiento como para crear ejemplos "
        "del dataset de ajuste fino, sin depender de ninguna API externa de pago."
    ),
    "3. Datasets de ajuste fino (SFT)": (
        "🎯",
        "El dataset de ajuste fino enseña COMPORTAMIENTO conversacional al modelo ya "
        "preentrenado -- cómo responder, no qué sabe. Aquí se crea, se verifica, se "
        "limpia de duplicados y redundancia, y se analiza de qué trata realmente."
    ),
    "4. Entrenamiento": (
        "🏋️",
        "Tres fases de entrenamiento: el preentrenamiento (días, sobre el corpus "
        "completo, da el conocimiento de base), el ajuste fino completo (más rápido, "
        "sobre el dataset SFT generalista, da el comportamiento conversacional base), "
        "y LoRA (adaptadores pequeños y aislados para comportamientos específicos -- "
        "identidad, honestidad, experto en LLMs -- sin arriesgar el resto del modelo)."
    ),
    "5. Diagnóstico y pruebas": (
        "🔬",
        "Comprobaciones rápidas ANTES de comprometerse a algo largo (un entrenamiento "
        "de días, por ejemplo), y herramientas para diagnosticar con certeza cuando "
        "algo no va bien, en vez de suponer la causa."
    ),
    "6. Mantenimiento del corpus": (
        "🗄️",
        "El corpus crece con el tiempo, no es un archivo estático. Estas herramientas "
        "llevan el control de versiones (snapshots), avisan cuándo merece la pena "
        "reentrenar, e incorporan contenido nuevo generado con Ollama."
    ),
    "7. Usar el modelo": (
        "💬",
        "Una vez entrenado (preentrenamiento + ajuste fino), aquí se prueba y se usa "
        "de verdad: chat interactivo, pruebas rápidas de humo, y exportación a otros "
        "formatos (GGUF) para usarlo fuera de este proyecto."
    ),
}

CSS_PANEL = """
.tarjeta-herramienta {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
    background: var(--background-fill-secondary);
}
.tarjeta-herramienta:hover {
    border-color: var(--color-accent);
}
.cabecera-categoria {
    padding: 12px 16px;
    margin-bottom: 12px;
    border-radius: 10px;
    background: var(--background-fill-secondary);
    border-left: 4px solid var(--color-accent);
}
"""

with gr.Blocks(title="El Cid v3 - Panel de Control", analytics_enabled=False) as demo:
    gr.Markdown("# 🎛️ Panel de Control — El Cid v3")
    gr.Markdown(
        "Todas las herramientas del proyecto, organizadas por etapa del flujo de trabajo, en pestañas. "
        "🖥️ = interfaz web (se abre en pestaña nueva) · ⌨️ = solo consola (te muestra el comando exacto)."
    )

    # Se recolectan aquí TODOS los componentes de estado/enlace de cada
    # herramienta a medida que se crean, para poder limpiarlos todos de
    # golpe con "Detener TODAS" -- si no, ese botón solo paraba los
    # procesos pero dejaba los botones azules "Abrir..." colgando.
    componentes_a_limpiar = []

    def _renderizar_herramienta(h):
        """
        Dibuja una tarjeta para UNA herramienta -- extraído a una función
        propia para poder reutilizar exactamente el mismo renderizado
        tanto en "Accesos rápidos" como en su categoría normal, sin
        duplicar la lógica de lanzar/detener en dos sitios distintos.
        """
        icono_tipo = "🖥️" if h["tipo"] == "gui" else "⌨️"
        icono_herramienta = h.get("icono", "🔹")
        with gr.Group(elem_classes="tarjeta-herramienta"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.Markdown(f"### {icono_herramienta} {h['nombre']} <sub>{icono_tipo}</sub>")
                    gr.Markdown(h["descripcion"])
                    if h["tipo"] == "cli":
                        gr.Code(h["comando"], language="shell")
                with gr.Column(scale=2):
                    if h["tipo"] == "gui":
                        url = f"http://127.0.0.1:{h['puerto']}"
                        with gr.Row():
                            btn_preparar = gr.Button(f"▶️ Preparar (puerto {h['puerto']})")
                            btn_detener = gr.Button("⏹️ Terminar", size="sm")
                        estado = gr.Textbox(label=None, show_label=False, container=False)
                        enlace = gr.HTML(value="")
                        componentes_a_limpiar.extend([estado, enlace])

                        # NUEVO: en vez de abrir la pestaña con window.open()
                        # desde JavaScript (que el bloqueador de ventanas
                        # emergentes del navegador puede bloquear en SILENCIO,
                        # sin ningún aviso -- justo lo que estaba pasando), se
                        # muestra un ENLACE REAL (<a href target="_blank">) tras
                        # confirmar que el puerto ya responde. Los navegadores
                        # nunca bloquean un clic genuino en un enlace, solo
                        # ventanas abiertas "artificialmente" por código.
                        def _preparar_y_enlazar(id_h=h["id"], url=url, nombre=h["nombre"]):
                            mensaje = lanzar_herramienta(id_h)
                            if mensaje.startswith("⚠️"):
                                # Puerto ocupado por un proceso ajeno a esta sesión --
                                # no mostrar el enlace, para no animar a entrar en
                                # contenido que probablemente no es el correcto.
                                return mensaje, ""
                            html_enlace = (
                                f'<a href="{url}" target="_blank" '
                                f'style="display:inline-block; padding:8px 16px; '
                                f'background:#2563eb; color:white; border-radius:6px; '
                                f'text-decoration:none; font-weight:600;">'
                                f'🔗 Abrir {nombre} en pestaña nueva</a>'
                            )
                            return mensaje, html_enlace

                        btn_preparar.click(_preparar_y_enlazar, outputs=[estado, enlace])
                        btn_detener.click(
                            lambda id_h=h["id"]: detener_herramienta(id_h),
                            outputs=[estado, enlace],
                        )

    herramientas_por_id = {h["id"]: h for h in HERRAMIENTAS}
    categorias_vistas = []
    for h in HERRAMIENTAS:
        if h["categoria"] not in categorias_vistas:
            categorias_vistas.append(h["categoria"])

    # NUEVO: pestañas en vez de acordeón -- con 43 herramientas, tenerlas
    # todas en la misma página larguísima (aunque colapsadas) seguía
    # obligando a recorrerla entera para saber qué categorías había. Con
    # pestañas, cada categoría es su propio espacio, con su icono y una
    # explicación de para qué sirve esa ETAPA (no solo qué hace cada
    # herramienta suelta) antes de la lista.
    with gr.Tabs():
        with gr.Tab("⭐ Accesos rápidos"):
            gr.Markdown(
                "Los pasos que se usan a diario en la fase actual del proyecto (iterar el "
                "dataset SFT + probar el modelo), sin tener que buscarlos en su categoría."
            )
            for id_h in IDS_ACCESO_RAPIDO:
                if id_h in herramientas_por_id:
                    _renderizar_herramienta(herramientas_por_id[id_h])

        for categoria in categorias_vistas:
            herramientas_categoria = [x for x in HERRAMIENTAS if x["categoria"] == categoria]
            icono_cat, descripcion_cat = CATEGORIAS_INFO.get(categoria, ("📁", ""))
            with gr.Tab(f"{icono_cat} {categoria} ({len(herramientas_categoria)})"):
                with gr.Group(elem_classes="cabecera-categoria"):
                    gr.Markdown(descripcion_cat)
                for h in herramientas_categoria:
                    _renderizar_herramienta(h)

    gr.Markdown("---")
    with gr.Row():
        btn_detener_todas = gr.Button("⏹️ Detener TODAS las herramientas abiertas", variant="stop")
        out_detener_todas = gr.Textbox(label="Estado general")
    btn_detener_todas.click(
        lambda: detener_todas(len(componentes_a_limpiar)),
        outputs=[out_detener_todas, *componentes_a_limpiar],
    )

if __name__ == "__main__":
    demo.queue().launch(css=CSS_PANEL)
