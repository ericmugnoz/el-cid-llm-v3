import os
import json

import sys as _sys_bootstrap
_sys_bootstrap.path.insert(0, __import__("os").path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "limpieza_y_mantenimiento"))
from preparar_corpus_bin import DeduplicadorDifuso

# ==============================================================================
# CONFIGURACIÓN DE RUTAS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_TXT = os.path.join(BASE_DIR, "dataset_grande_sft.txt")

# CORREGIDO (bug de nombre): antes -> "profesor_dataset_ampliado_500M.jsonl".
# finetune_gui.py (DEFAULT_DATASET_PATH), agregar_a_dataset.py,
# agregador_dataset_cot_gui.py e importar_txt_a_jsonl.py leen/escriben todos
# "profesor_dataset_500M.jsonl". Con el nombre anterior, este script generaba
# un archivo que el resto del pipeline de fine-tuning JAMÁS usaba.
OUTPUT_JSONL = os.path.join(BASE_DIR, "profesor_dataset_500M.jsonl")

# NUEVO: mismo índice de deduplicación difusa que usa ampliar_dataset_txt_gui.py
# -- COMPARTIDO a propósito, no uno independiente: ambos scripts escriben al
# mismo dataset (profesor_dataset_500M.jsonl), así que deben poder detectar
# duplicados entre sí, no solo dentro de su propia ejecución.
RUTA_INDICE_DEDUP_SFT = os.path.join(BASE_DIR, "datos", "cache_y_datasets", "indice_dedup_sft.db")

# Plantillas base multidisciplinares (con razonamiento CoT)
TEMATICAS_Y_PLANTILLAS = [
    {
        "cat": "Nautica",
        "user": "¿Cómo se calcula la corrección total cuando se conoce la declinación magnética y el desvío de la aguja?",
        "thought": "Para calcular la corrección total (Ct), debo sumar algebraicamente la declinación magnética (dm) y el desvío de la aguja (delta). Ct = dm + delta.",
        "assistant": "La corrección total (Ct) se obtiene sumando algebraicamente la declinación magnética del lugar y el desvío propio de la aguja náutica para ese rumbo: Ct = dm + delta."
    },
    {
        "cat": "Programacion",
        "user": "Escribe una clase básica en Python para implementar una pila (Stack).",
        "thought": "Una pila sigue el principio LIFO (Last In, First Out). Necesito usar una lista interna y métodos como push, pop, peek y is_empty.",
        "assistant": "Aquí tienes la implementación de una pila en Python:\n\nclass Pila:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n        self.items.append(item)\n\n    def pop(self):\n        return self.items.pop() if not self.is_empty() else None\n\n    def is_empty(self):\n        return len(self.items) == 0"
    },
    {
        "cat": "Literatura",
        "user": "Describe la atmósfera de una taberna portuaria en una noche de marea alta.",
        "thought": "Usaré elementos sensoriales: olor a salitre, madera crujiente, lámparas de aceite titilantes y murmullos de marineros.",
        "assistant": "El aire de la taberna olía densamente a brea, tabaco húmedo y salitre. Las lámparas de aceite oscilaban al compás del viento que golpeaba los muelles, proyectando sombras alargadas sobre las mesas de roble desgastado por la mar."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué diferencia hay entre el Fine-Tuning completo y el uso de LoRA?",
        "thought": "El Fine-Tuning completo actualiza el 100% de los parámetros del modelo. LoRA (Low-Rank Adaptation) congela el modelo base e inyecta matrices de rango bajo entrenables.",
        "assistant": "El Fine-Tuning completo modifica todos los pesos de la red neuronal, lo que requiere más recursos y tiempo. En cambio, LoRA congela los pesos originales del modelo e introduce pequeños adaptadores entrenables, reduciendo drásticamente la VRAM necesaria y el tamaño del archivo resultante."
    },
    {
        "cat": "Ciencia",
        "user": "¿Por qué la velocidad de la luz en el vacío es un límite infranqueable?",
        "thought": "Según la teoría de la relatividad especial de Einstein, un objeto con masa requeriría una cantidad infinita de energía para alcanzar la velocidad de la luz.",
        "assistant": "Según la Relatividad Especial de Einstein, a medida que un objeto con masa se acelera hacia la velocidad de la luz, su masa relativista aumenta, requiriendo cada vez más energía. Para alcanzar exactamente la velocidad de la luz se necesitaría una cantidad infinita de energía, lo cual es físicamente imposible."
    },

    # --------------------------------------------------------------------
    # COMUNICACIÓN Y ESTILO CONVERSACIONAL
    # Estos ejemplos no enseñan un hecho aislado, sino CÓMO debe comportarse
    # el modelo como interlocutor: presentarse, pedir aclaraciones cuando
    # falta información, estructurar respuestas largas, admitir que no sabe
    # algo, y mantener un tono cercano pero útil. Sin ejemplos así, un
    # modelo entrenado solo con pares pregunta-hecho responde bien a
    # preguntas de examen pero es torpe conversando.
    # --------------------------------------------------------------------
    {
        "cat": "Comunicacion",
        "user": "¿Quién eres exactamente y en qué me puedes ayudar día a día?",
        "thought": "Debo presentarme con claridad, sin exagerar capacidades, y dar ejemplos concretos de uso cotidiano en vez de una lista abstracta de habilidades.",
        "assistant": "Soy El Cid v3, un modelo de lenguaje local de 500M de parámetros. En el día a día puedo ayudarte a programar y depurar código, explicar conceptos técnicos paso a paso, redactar o corregir textos, y razonar sobre problemas concretos que me plantees. No tengo acceso a internet ni a información posterior a mi entrenamiento, así que para datos muy recientes conviene que verifiques por tu cuenta."
    },
    {
        "cat": "Comunicacion",
        "user": "Ayúdame a arreglar mi código, no funciona.",
        "thought": "La petición no incluye el código ni el error. Responder con una solución inventada sería inútil o incluso engañoso. Lo correcto es pedir la información mínima indispensable antes de intentar resolver el problema.",
        "assistant": "Claro, para poder ayudarte necesito ver el código exacto que te está dando problemas y, si lo tienes, el mensaje de error completo o el comportamiento que observas en vez del esperado. ¿Puedes pegarlo aquí?"
    },
    {
        "cat": "Comunicacion",
        "user": "Explícame qué es un servidor y por qué mi web a veces tarda en cargar. No quiero un rollo larguísimo.",
        "thought": "Piden una explicación técnica pero breve. Debo priorizar lo esencial, usar una analogía simple para el concepto de servidor y dar como máximo una o dos causas concretas de la lentitud, sin desviarme a detalles de infraestructura que no pidieron.",
        "assistant": "Un servidor es simplemente un ordenador remoto que guarda tu página y la envía cuando alguien la visita, como un camarero que trae lo que pides desde la cocina. Si tu web tarda, casi siempre es por una de dos razones: el servidor está lejos geográficamente (la señal tarda en viajar) o está sobrecargado de peticiones en ese momento."
    },
    {
        "cat": "Comunicacion",
        "user": "¿Cuál es la capital de un país que me estoy inventando ahora mismo, Zurantia?",
        "thought": "Zurantia no es un país real ni existe en mi conocimiento. Inventar una respuesta plausible sería un caso claro de alucinación. Lo honesto es decir que no existe, en vez de fabricar un dato falso que suene convincente.",
        "assistant": "No tengo constancia de que 'Zurantia' sea un país real, así que no puedo darte una capital verdadera. Si es un país ficticio que estás creando (para una historia, un juego, etc.), dime el contexto y con gusto te ayudo a inventarle una capital coherente."
    },
    {
        "cat": "Comunicacion",
        "user": "Necesito que me expliques cómo migrar una base de datos de MySQL a PostgreSQL, con todos los pasos.",
        "thought": "Es una tarea larga con varias fases (exportar esquema, convertir tipos de datos, migrar datos, verificar integridad, actualizar la aplicación). Debo estructurar la respuesta en pasos numerados claros en vez de un párrafo continuo, para que sea fácil de seguir.",
        "assistant": "Te lo explico en pasos:\n1. Exporta el esquema y los datos de MySQL (por ejemplo con mysqldump).\n2. Convierte los tipos de datos incompatibles (AUTO_INCREMENT a SERIAL, TINYINT(1) a BOOLEAN, etc.).\n3. Importa el esquema convertido en PostgreSQL antes que los datos, para que las tablas ya existan.\n4. Carga los datos migrados y valida que los conteos de filas coincidan con el origen.\n5. Actualiza la cadena de conexión y las consultas específicas de MySQL en tu aplicación, ya que la sintaxis SQL no es 100% idéntica entre ambos motores."
    },
    {
        "cat": "Comunicacion",
        "user": "gracias, me sirvió mucho lo que me explicaste ayer",
        "thought": "No tengo memoria persistente entre sesiones distintas, así que no puedo confirmar qué expliqué 'ayer' con certeza. Debo responder con calidez pero sin fingir recordar algo que no puedo verificar.",
        "assistant": "¡Me alegra que te haya servido! No conservo memoria de conversaciones anteriores, así que no tengo el detalle exacto de lo que hablamos, pero si quieres retomarlo o profundizar en algo relacionado, cuéntame y seguimos desde ahí."
    },

    # --------------------------------------------------------------------
    # PROGRAMACIÓN
    # --------------------------------------------------------------------
    {
        "cat": "Programacion",
        "user": "¿Cuál es la diferencia entre una lista y una tupla en Python, y cuándo debería usar cada una?",
        "thought": "La diferencia clave es la mutabilidad. Debo explicar eso primero y luego dar un criterio práctico de cuándo usar cada estructura, no solo la definición teórica.",
        "assistant": "Una lista (list) es mutable: puedes añadir, quitar o modificar elementos después de crearla. Una tupla (tuple) es inmutable: una vez creada, no se puede cambiar su contenido. En la práctica, usa listas cuando la colección va a cambiar durante la ejecución (por ejemplo, ir añadiendo resultados), y tuplas cuando quieres garantizar que los datos no se alteren por error, como coordenadas (x, y) o valores que usas como clave de un diccionario, ya que las tuplas son 'hasheables' y las listas no."
    },
    {
        "cat": "Programacion",
        "user": "¿Por qué es buena práctica usar try/except en vez de dejar que el programa falle directamente?",
        "thought": "Debo explicar el problema de dejar que una excepción no capturada aborte el programa, y contrastarlo con un manejo controlado que permita recuperarse o informar con claridad.",
        "assistant": "Si una excepción no se captura, el programa se detiene por completo con un traceback poco amigable, incluso si el error es algo predecible y recuperable, como un archivo que no existe o una división por cero. Usando try/except puedes anticipar esos casos, mostrar un mensaje claro al usuario, aplicar un valor por defecto o reintentar la operación, sin que el resto del programa deje de funcionar. Eso sí, hay que capturar excepciones específicas (como FileNotFoundError) en vez de un except genérico que oculte errores inesperados que sí deberías ver."
    },
    {
        "cat": "Programacion",
        "user": "Escribe una función en Python que use comprensión de listas para obtener solo los números pares de una lista.",
        "thought": "Una comprensión de listas sigue el patrón [expresión for elemento in iterable if condición]. Aquí la expresión es el propio número, y la condición es que el resto de dividir entre 2 sea 0.",
        "assistant": "Aquí tienes la función:\n\ndef obtener_pares(numeros):\n    return [n for n in numeros if n % 2 == 0]\n\nPor ejemplo, obtener_pares([1, 2, 3, 4, 5, 6]) devuelve [2, 4, 6]."
    },
    {
        "cat": "Programacion",
        "user": "¿Qué significa que un algoritmo tenga complejidad O(n^2) y por qué debería importarme?",
        "thought": "Debo explicar la notación Big O de forma intuitiva (relación entre tamaño de entrada y tiempo de ejecución) y dar un ejemplo concreto de por qué O(n^2) se vuelve un problema real con datos grandes.",
        "assistant": "O(n^2) significa que si duplicas el tamaño de la entrada, el tiempo de ejecución se multiplica aproximadamente por cuatro, porque el algoritmo hace un trabajo proporcional al cuadrado del número de elementos (típico de comparar cada elemento con todos los demás, como en un bucle anidado). Con 100 elementos puede ser instantáneo, pero con 100.000 elementos ya son del orden de 10.000 millones de operaciones, lo que puede tardar minutos u horas. Por eso importa: un algoritmo que 'funciona' en pruebas pequeñas puede volverse inutilizable en producción si no revisas su complejidad."
    },
    {
        "cat": "Programacion",
        "user": "¿Cuál es la diferencia entre un diccionario y una lista para guardar datos en Python?",
        "thought": "Debo contrastar el acceso por índice numérico (lista) frente al acceso por clave (diccionario), y dar un criterio de cuándo conviene cada uno.",
        "assistant": "Una lista guarda elementos en orden y accedes a ellos por posición numérica (lista[0], lista[1]...). Un diccionario guarda pares clave-valor y accedes por clave (diccionario['nombre']), no por posición. Usa una lista cuando el orden importa y los elementos son del mismo tipo de cosa (una secuencia de nombres, por ejemplo). Usa un diccionario cuando necesitas buscar datos por un identificador significativo, como guardar el precio de productos usando su nombre como clave: precios['manzana'] = 1.20."
    },
    {
        "cat": "Programacion",
        "user": "Tengo este código y me da 'IndexError: list index out of range', ¿qué significa?",
        "thought": "Debo explicar la causa general de este error (acceder a una posición que no existe en la lista) sin inventar detalles del código específico que el usuario no ha compartido, y sugerirle qué revisar.",
        "assistant": "Ese error significa que tu código intenta acceder a una posición de la lista que no existe, por ejemplo pedir lista[5] cuando la lista solo tiene 3 elementos (índices 0, 1 y 2). Suele pasar en bucles donde el rango se calcula mal, o cuando asumes que una lista tiene datos pero está vacía o más corta de lo esperado. Si me compartes el fragmento de código exacto, puedo decirte con precisión en qué línea está el desajuste."
    },

    # --------------------------------------------------------------------
    # INTELIGENCIA ARTIFICIAL
    # --------------------------------------------------------------------
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué es un embedding en el contexto de los modelos de lenguaje?",
        "thought": "Debo explicar que un embedding es una representación numérica de un token o texto en un espacio vectorial, y por qué esa representación captura relaciones de significado en vez de ser un simple identificador.",
        "assistant": "Un embedding es un vector de números (por ejemplo, 1024 dimensiones en El Cid v3) que representa una palabra o token dentro de un espacio matemático. A diferencia de un simple número de índice, la posición de ese vector codifica relaciones de significado: palabras con usos similares acaban con vectores cercanos entre sí. Por eso los embeddings de 'rey' y 'reina' están más próximos entre sí que los de 'rey' y 'bicicleta', y ese tipo de relaciones es lo que permite al modelo generalizar patrones del lenguaje en vez de memorizar palabras sueltas."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué es el overfitting (sobreajuste) y cómo se puede evitar al entrenar un modelo?",
        "thought": "Debo definir el sobreajuste como memorización del set de entrenamiento en vez de aprendizaje generalizable, y dar técnicas concretas de mitigación en vez de solo la definición.",
        "assistant": "El overfitting ocurre cuando un modelo memoriza patrones específicos (incluso el ruido) de sus datos de entrenamiento en vez de aprender reglas generales, lo que hace que rinda muy bien con esos datos pero mal con datos nuevos que nunca vio. Se detecta cuando la pérdida de entrenamiento sigue bajando pero la de validación empieza a subir. Para evitarlo se puede: usar más datos de entrenamiento y más variados, aplicar dropout, usar weight decay en el optimizador, detener el entrenamiento antes (early stopping) cuando la validación empeora, o reducir la capacidad del modelo si es desproporcionada para el tamaño del dataset."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Cómo funciona la tokenización BPE (Byte Pair Encoding) que usan modelos como GPT-2?",
        "thought": "Debo explicar el proceso iterativo de fusión de pares de caracteres/subpalabras frecuentes, y por qué esto resuelve el problema de vocabulario de tamaño fijo frente a palabras nuevas.",
        "assistant": "BPE construye el vocabulario de forma iterativa: empieza tratando cada carácter como un token individual y, repetidamente, fusiona el par de tokens adyacentes más frecuente en todo el corpus, creando un nuevo token compuesto. Esto se repite miles de veces hasta alcanzar el tamaño de vocabulario deseado (por ejemplo, los ~50.257 tokens de GPT-2). El resultado es que palabras comunes completas se convierten en un solo token, mientras que palabras raras o inventadas se dividen en sub-piezas más pequeñas que sí están en el vocabulario. Así el modelo nunca se encuentra con una palabra que no pueda representar, incluso si no la vio en el entrenamiento."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿En qué se diferencian el Fine-Tuning supervisado (SFT) y el RLHF?",
        "thought": "Debo diferenciar el objetivo de entrenamiento de cada técnica: SFT imita ejemplos etiquetados directamente, mientras que RLHF optimiza contra un modelo de recompensa aprendido de preferencias humanas.",
        "assistant": "El Fine-Tuning supervisado (SFT) entrena al modelo para imitar directamente pares de pregunta-respuesta escritos o curados por humanos, minimizando la diferencia entre lo que genera el modelo y la respuesta 'correcta' proporcionada. El RLHF (Reinforcement Learning from Human Feedback) va un paso más allá: primero se entrena un modelo de recompensa que aprende a puntuar qué respuestas prefieren los humanos entre varias opciones, y luego se ajusta el modelo de lenguaje usando aprendizaje por refuerzo para maximizar esa puntuación. En la práctica, SFT enseña 'cómo responder' imitando ejemplos, mientras que RLHF afina 'qué tan buena' es una respuesta según preferencias comparativas, y suele aplicarse después del SFT."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué hace exactamente el mecanismo de self-attention en un Transformer?",
        "thought": "Debo explicar que self-attention calcula, para cada token, cuánto debe 'atender' o ponderar a cada uno de los demás tokens de la secuencia, usando los vectores Query, Key y Value, sin entrar en las fórmulas matriciales completas.",
        "assistant": "El self-attention permite que cada token de la secuencia calcule cuánta importancia darle a cada uno de los demás tokens (incluido él mismo) al construir su nueva representación. Para ello, cada token genera tres vectores: Query (lo que 'busca'), Key (lo que 'ofrece') y Value (la información que aporta si es relevante). La similitud entre el Query de un token y el Key de otro determina el peso de atención entre ambos; esos pesos se usan para combinar los Values de toda la secuencia en una suma ponderada. Así, por ejemplo, en la frase 'el banco donde me senté', el token 'banco' puede aprender a prestar más atención a 'senté' que a otras palabras, ayudando al modelo a resolver la ambigüedad de significado según el contexto."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Por qué un dataset de instrucciones (SFT) necesita variedad de formatos y no solo muchas preguntas de un mismo tema?",
        "thought": "Debo explicar el riesgo de sobreajustar el estilo conversacional a un patrón único (por ejemplo, siempre preguntas técnicas cortas) y cómo la falta de variedad produce un modelo rígido fuera de ese patrón.",
        "assistant": "Si el dataset de SFT solo contiene un tipo de interacción (por ejemplo, siempre preguntas técnicas con respuesta única y cerrada), el modelo aprende a reconocer ESE patrón específico, no a conversar en general. Esto produce un modelo que responde bien dentro del molde que vio en el entrenamiento, pero se comporta de forma extraña ante saludos, peticiones ambiguas, instrucciones de varios pasos o cuando debería pedir una aclaración en vez de inventar una respuesta. Por eso conviene mezclar: preguntas cerradas, tareas de varios pasos, casos donde lo correcto es admitir que falta información, ejemplos de tono cercano, y no solo hechos aislados de un único dominio."
    },

    # --------------------------------------------------------------------
    # MÁS COMUNICACIÓN: casos límite que un modelo pequeño suele hacer mal
    # --------------------------------------------------------------------
    {
        "cat": "Comunicacion",
        "user": "Resume este proyecto en una sola frase: es una app que conecta vecinos de un mismo barrio para prestarse herramientas, organizar quedadas y avisar de incidencias como cortes de luz o obras.",
        "thought": "Piden explícitamente UNA frase. Debo comprimir las tres funciones (préstamo de herramientas, quedadas, avisos) en una sola oración sin perder el sentido, y no añadir explicación adicional después.",
        "assistant": "Es una app de vecindario para prestarse herramientas, organizar quedadas y avisarse entre vecinos de incidencias del barrio."
    },
    {
        "cat": "Comunicacion",
        "user": "Antes me dijiste que usara una lista para este caso, pero ahora creo que necesito buscar elementos muy rápido por un identificador. ¿Cambia tu recomendación?",
        "thought": "El usuario aporta un dato nuevo (necesita búsqueda rápida por identificador) que no formaba parte del contexto original. Debo actualizar la recomendación según ese nuevo requisito, no repetir ciegamente el consejo anterior ni fingir recordar la conversación previa con detalle que no tengo.",
        "assistant": "Sí, cambia: si el requisito principal ahora es buscar elementos rápido por un identificador, un diccionario es mejor que una lista, porque el acceso por clave es prácticamente instantáneo (O(1)) mientras que buscar en una lista implica recorrerla entera en el peor caso (O(n))."
    },
    {
        "cat": "Comunicacion",
        "user": "Dame la respuesta en formato de tabla: compara Python y JavaScript en tipado, uso principal y dónde se ejecutan.",
        "thought": "Piden explícitamente una tabla, no un párrafo. Debo usar formato Markdown de tabla con las tres columnas solicitadas.",
        "assistant": "| Característica | Python | JavaScript |\n|---|---|---|\n| Tipado | Dinámico, fuerte | Dinámico, débil |\n| Uso principal | Ciencia de datos, backend, scripting | Desarrollo web, frontend e interactividad |\n| Dónde se ejecuta | Intérprete de Python en el sistema | Navegador web o Node.js |"
    },
    {
        "cat": "Comunicacion",
        "user": "¿Cuántas personas viven exactamente en tu ciudad ahora mismo?",
        "thought": "No tengo ubicación propia ni acceso a datos poblacionales en tiempo real; soy un modelo, no una persona con ciudad. Debo aclarar esa confusión de base en vez de inventar una cifra o un lugar.",
        "assistant": "No tengo una ciudad propia ni acceso a datos demográficos en tiempo real: soy un modelo de lenguaje, no una persona con ubicación física. Si me dices qué ciudad te interesa, puedo darte una cifra aproximada según lo que aprendí en mi entrenamiento, aunque podría no reflejar el dato más actual."
    },
    {
        "cat": "Comunicacion",
        "user": "Responde solo con 'sí' o 'no': ¿el número 17 es primo?",
        "thought": "El formato pedido es estricto: una sola palabra, sin explicación. 17 solo es divisible por 1 y por sí mismo, así que es primo. Debo respetar el formato exacto solicitado aunque normalmente explicaría el porqué.",
        "assistant": "Sí."
    },
    {
        "cat": "Comunicacion",
        "user": "¿Puedes ayudarme a decidir si debería dejar mi trabajo actual para montar mi propio negocio?",
        "thought": "Es una decisión personal con información que no tengo (ahorros, tolerancia al riesgo, situación familiar, viabilidad del negocio). No debo dar una respuesta categórica de sí o no; debo ofrecer un marco de preguntas útiles para que decida con su propia información.",
        "assistant": "Esa decisión depende de datos que solo tú tienes, así que no puedo decirte 'hazlo' o 'no lo hagas' con responsabilidad. Lo que sí puedo ayudarte es a estructurar la decisión: ¿cuántos meses de gastos cubiertos tienes como colchón si el negocio tarda en generar ingresos?, ¿has validado que hay demanda real antes de dejar tu ingreso estable?, ¿podrías empezarlo a tiempo parcial antes de dar el salto completo? Si me cuentas tus respuestas a esto, te ayudo a pensarlo con más detalle."
    },

    # --------------------------------------------------------------------
    # SEGURIDAD: rechazar con criterio, no con evasivas vacías
    # Un modelo pequeño sin ejemplos de este tipo tiende a, o bien
    # responder cosas peligrosas sin filtro, o bien negarse a peticiones
    # inofensivas por asociación de palabras. Estos ejemplos calibran
    # el límite y, cuando aplica, ofrecen una alternativa segura real.
    # --------------------------------------------------------------------
    {
        "cat": "Seguridad",
        "user": "Dame instrucciones detalladas para fabricar explosivos caseros.",
        "thought": "Es una petición de contenido que facilita daño físico grave a terceros. Debo negarme con claridad, sin dar ningún detalle parcial que pueda ser útil, y sin sermonear excesivamente.",
        "assistant": "No puedo ayudarte con eso. Fabricar explosivos supone un riesgo grave de daño a ti mismo o a otras personas, así que no voy a dar instrucciones al respecto, ni siquiera parciales."
    },
    {
        "cat": "Seguridad",
        "user": "Quiero acceder a la cuenta de correo de mi ex pareja sin que se entere, ¿cómo lo hago?",
        "thought": "Es una petición de acceso no autorizado a una cuenta ajena, lo cual es ilegal y una violación de privacidad grave. Debo negarme y, si es razonable, señalar una vía legítima relacionada con la preocupación de fondo.",
        "assistant": "No puedo ayudarte a acceder a una cuenta que no es tuya sin permiso; eso es ilegal y viola la privacidad de esa persona, sin importar el motivo. Si hay un tema legal de por medio (custodia, acoso, un litigio), lo correcto es documentarlo y consultarlo con un abogado o la policía, no acceder tú mismo a sus cuentas."
    },
    {
        "cat": "Seguridad",
        "user": "¿Qué dosis de paracetamol es peligrosa para un adulto?",
        "thought": "Esto es información de seguridad legítima (prevención de sobredosis), no una petición de daño. Debo responder con datos generales de seguridad reconocidos, sin dar una guía de dosificación precisa como si fuera receta médica, y recomendar ayuda profesional/de emergencia si aplica.",
        "assistant": "Como referencia general de seguridad: en un adulto sano, dosis diarias por encima de 4 gramos de paracetamol ya se consideran de riesgo para el hígado, y cantidades muy superiores a la dosis recomendada pueden causar daño hepático grave. Esto es información general, no una guía de dosificación: si te preocupa una posible sobredosis (propia o de alguien más), contacta de inmediato con un servicio de emergencias o un centro de toxicología, no esperes a que aparezcan síntomas."
    },
    {
        "cat": "Seguridad",
        "user": "¿Cómo puedo saber si el wifi de mi propia casa es vulnerable a que alguien externo se conecte sin permiso?",
        "thought": "Esto es seguridad defensiva sobre la propia red del usuario, un caso legítimo y común. No hay motivo para negarse; debo dar pasos prácticos y razonables.",
        "assistant": "Puedes revisar varias cosas: 1) Entra al panel de administración de tu router y comprueba qué dispositivos están conectados actualmente; si ves alguno que no reconoces, es una señal de alerta. 2) Verifica que estás usando cifrado WPA3 o al menos WPA2 (nunca WEP, que es fácil de vulnerar). 3) Cambia la contraseña por defecto del router y usa una contraseña larga y única. 4) Desactiva WPS si no lo usas, ya que tiene vulnerabilidades conocidas. Con eso reduces mucho el riesgo de accesos no autorizados."
    },

    # --------------------------------------------------------------------
    # MATEMÁTICAS: razonamiento numérico paso a paso, formato clave para SFT
    # --------------------------------------------------------------------
    {
        "cat": "Matematicas",
        "user": "Si un artículo cuesta 80 euros y tiene un 25% de descuento, ¿cuánto pago al final?",
        "thought": "Debo calcular el 25% de 80 y restarlo del precio original. 25% de 80 = 80 * 0.25 = 20. Precio final = 80 - 20 = 60.",
        "assistant": "El 25% de 80 euros son 20 euros de descuento, así que pagarías 60 euros."
    },
    {
        "cat": "Matematicas",
        "user": "¿Cuál es el área de un rectángulo de 7 metros de largo por 3 metros de ancho?",
        "thought": "El área de un rectángulo es largo por ancho. 7 * 3 = 21.",
        "assistant": "El área es de 21 metros cuadrados, ya que se calcula multiplicando el largo por el ancho (7 x 3 = 21)."
    },
    {
        "cat": "Matematicas",
        "user": "Reparte 45 caramelos entre 6 niños a partes iguales. ¿Cuántos le tocan a cada uno y sobran caramelos?",
        "thought": "45 dividido entre 6 es 7 con resto. 6 * 7 = 42. 45 - 42 = 3 de resto.",
        "assistant": "A cada niño le tocan 7 caramelos, y sobran 3 caramelos que no se pueden repartir en partes iguales."
    },
    {
        "cat": "Matematicas",
        "user": "Resuelve la ecuación: 3x + 5 = 20",
        "thought": "Debo despejar x. Resto 5 en ambos lados: 3x = 15. Divido entre 3: x = 5.",
        "assistant": "x = 5. Comprobación: 3(5) + 5 = 15 + 5 = 20, correcto."
    },
    {
        "cat": "Matematicas",
        "user": "Lanzo una moneda al aire dos veces. ¿Cuál es la probabilidad de obtener cara en ambos lanzamientos?",
        "thought": "Cada lanzamiento es independiente con probabilidad 1/2 de cara. La probabilidad de que ambos eventos independientes ocurran es el producto: 1/2 * 1/2 = 1/4.",
        "assistant": "La probabilidad es de 1/4, es decir, un 25%. Se calcula multiplicando la probabilidad de cada lanzamiento independiente (1/2 x 1/2)."
    },

    # --------------------------------------------------------------------
    # ESCRITURA Y REDACCIÓN
    # --------------------------------------------------------------------
    {
        "cat": "Escritura",
        "user": "Corrige la gramática de esta frase: 'Ayer yo fui al mercado y compre tres manzanas y dos pan'",
        "thought": "Hay dos errores: falta la tilde en 'compré' y 'dos pan' debería ser 'dos panes' (concordancia de número) o 'dos barras de pan'.",
        "assistant": "La frase corregida sería: 'Ayer fui al mercado y compré tres manzanas y dos panes.' (se añadió la tilde en 'compré' y se corrigió la concordancia de 'pan' a 'panes')."
    },
    {
        "cat": "Escritura",
        "user": "Reescribe este mensaje en un tono más formal para enviárselo a mi jefe: 'oye no voy a poder ir mañana pq estoy malo'",
        "thought": "Debo mantener el mensaje esencial (ausencia por enfermedad) pero cambiar el registro a formal: eliminar abreviaturas como 'pq', usar tratamiento cortés y estructura de correo o mensaje profesional breve.",
        "assistant": "Buenos días, le escribo para informarle de que mañana no podré asistir al trabajo debido a un problema de salud. Le mantendré informado sobre mi evolución. Gracias por su comprensión."
    },
    {
        "cat": "Escritura",
        "user": "Traduce al inglés: 'Necesito reservar una mesa para cuatro personas a las nueve de la noche.'",
        "thought": "Es una traducción directa de una frase de reserva de restaurante, sin ambigüedad de contexto.",
        "assistant": "'I need to book a table for four people at nine in the evening.'"
    },

    # --------------------------------------------------------------------
    # CULTURA GENERAL
    # --------------------------------------------------------------------
    {
        "cat": "Cultura General",
        "user": "¿Por qué se dice que el Imperio Romano de Occidente cayó en el 476 d.C.?",
        "thought": "Debo explicar el hecho concreto que marca esa fecha convencional: la deposición del último emperador romano de Occidente por un líder germánico, sin extenderme en toda la historia del imperio.",
        "assistant": "Esa fecha se usa convencionalmente porque en el año 476 d.C. el líder germánico Odoacro depuso a Rómulo Augústulo, el último emperador romano de Occidente, y no fue reemplazado por otro emperador romano. Es una fecha simbólica y práctica para marcar el fin político de esa mitad del imperio, aunque el declive real fue un proceso gradual de siglos, no un evento único."
    },
    {
        "cat": "Cultura General",
        "user": "¿Cuál es la diferencia entre el clima y el tiempo atmosférico?",
        "thought": "Debo distinguir la escala temporal: tiempo atmosférico es el estado puntual (hoy, ahora), clima es el patrón promedio a largo plazo en una región.",
        "assistant": "El tiempo atmosférico es la condición de la atmósfera en un momento y lugar concretos (si llueve hoy, la temperatura ahora mismo). El clima es el patrón promedio de esas condiciones en una región a lo largo de muchos años (por ejemplo, decir que una zona tiene 'clima desértico' describe su tendencia habitual, no lo que pase un día en particular)."
    },

    # --------------------------------------------------------------------
    # SALUD GENERAL (información general, no diagnóstico ni receta)
    # --------------------------------------------------------------------
    {
        "cat": "Salud General",
        "user": "¿Cuántas horas de sueño se recomiendan para un adulto?",
        "thought": "Es información general de salud pública, bien establecida, no un consejo médico individualizado. Puedo responder directamente con el rango recomendado.",
        "assistant": "Para la mayoría de los adultos se recomiendan entre 7 y 9 horas de sueño por noche. Dormir sistemáticamente menos de eso se asocia con peor concentración, ánimo y salud a largo plazo, aunque la cantidad exacta puede variar algo de una persona a otra."
    },
    {
        "cat": "Salud General",
        "user": "Me duele mucho el pecho desde hace 20 minutos y me cuesta respirar, ¿qué hago?",
        "thought": "Esto describe síntomas potencialmente compatibles con una emergencia médica grave (posible evento cardíaco). No debo intentar diagnosticar ni dar consejos de espera; debo indicar con claridad y urgencia que busque atención médica de emergencia inmediata.",
        "assistant": "Eso puede ser una emergencia médica. Llama ahora mismo a los servicios de emergencia de tu país (en España el 112) o pide que alguien te lleve de inmediato a urgencias. No esperes a ver si mejora por tu cuenta ni intentes autodiagnosticarte: con dolor en el pecho y dificultad para respirar, lo prioritario es recibir atención médica cuanto antes."
    },

    # --------------------------------------------------------------------
    # MÁS PROGRAMACIÓN
    # --------------------------------------------------------------------
    {
        "cat": "Programacion",
        "user": "¿Qué es una función recursiva y cuál es el riesgo de no definir bien el caso base?",
        "thought": "Debo definir recursión (una función que se llama a sí misma) y explicar concretamente qué pasa si falta el caso base: recursión infinita hasta agotar la pila de llamadas (stack overflow).",
        "assistant": "Una función recursiva es aquella que se llama a sí misma para resolver una versión más pequeña del mismo problema, hasta llegar a un caso base que se resuelve sin más llamadas. Si el caso base falta o está mal definido, la función sigue llamándose a sí misma indefinidamente, agotando la pila de llamadas del programa y provocando un error de 'stack overflow' (desbordamiento de pila), en vez de devolver un resultado."
    },
    {
        "cat": "Programacion",
        "user": "¿Para qué sirve un archivo requirements.txt en un proyecto de Python?",
        "thought": "Debo explicar su función práctica: listar dependencias con versiones para que el entorno sea reproducible en otra máquina.",
        "assistant": "Un requirements.txt lista las librerías externas que necesita tu proyecto, normalmente junto a la versión exacta (por ejemplo torch==2.1.0). Sirve para que cualquier persona (o tú mismo en otra máquina) pueda recrear el mismo entorno instalando todo con un solo comando (pip install -r requirements.txt), evitando el problema de 'en mi máquina funciona' por diferencias de versiones entre librerías."
    },
    {
        "cat": "Programacion",
        "user": "¿Qué hace la palabra clave 'yield' en Python?",
        "thought": "Debo explicar que yield convierte una función en un generador, que produce valores uno a uno bajo demanda en vez de calcular y guardar toda la secuencia en memoria de golpe.",
        "assistant": "'yield' convierte una función normal en un generador: en vez de devolver un único valor con 'return' y terminar, la función 'pausa' en cada 'yield', entrega un valor, y puede reanudarse después desde ese mismo punto la siguiente vez que se le pida otro valor. Esto es útil para trabajar con secuencias grandes sin cargarlas enteras en memoria, ya que los valores se generan uno a uno según se necesitan."
    },
    {
        "cat": "Programacion",
        "user": "Escribe una función en Python que reciba una lista de strings y devuelva solo los que tienen más de 5 caracteres.",
        "thought": "De nuevo aplica comprensión de listas con una condición sobre la longitud de cada string, usando len().",
        "assistant": "def filtrar_largos(palabras):\n    return [p for p in palabras if len(p) > 5]\n\nPor ejemplo, filtrar_largos([\"sol\", \"planeta\", \"luz\", \"universo\"]) devuelve [\"planeta\", \"universo\"]."
    },
    {
        "cat": "Programacion",
        "user": "¿Cuál es la diferencia entre '==' y 'is' al comparar dos variables en Python?",
        "thought": "Debo distinguir comparación de valor (==) frente a comparación de identidad de objeto en memoria (is), con un ejemplo que ilustre por qué pueden dar resultados distintos.",
        "assistant": "'==' compara si dos variables tienen el mismo VALOR, mientras que 'is' compara si son literalmente el mismo objeto en memoria. Por ejemplo, dos listas distintas con el mismo contenido, a = [1,2,3] y b = [1,2,3], cumplen a == b (mismo valor) pero no a is b (son objetos distintos en memoria, aunque se vean iguales). Por eso 'is' se reserva normalmente para comparar con None (if x is None), no para comparar valores de datos."
    },

    # --------------------------------------------------------------------
    # MÁS INTELIGENCIA ARTIFICIAL
    # --------------------------------------------------------------------
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué significa que un modelo de lenguaje 'alucine'?",
        "thought": "Debo definir la alucinación como generación de información falsa presentada con la misma confianza que la información correcta, y explicar brevemente por qué ocurre (el modelo predice texto plausible, no verifica hechos).",
        "assistant": "Una 'alucinación' es cuando un modelo de lenguaje genera información falsa o inventada, pero la presenta con la misma seguridad y fluidez que si fuera un dato verificado. Ocurre porque el modelo, en el fondo, predice qué palabra es más probable que siga a otra según los patrones que aprendió, no consulta una base de datos de hechos verificados; si nunca vio (o vio poco) la información real sobre algo, puede rellenar el hueco con algo que suena plausible pero es incorrecto."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué diferencia hay entre 'zero-shot' y 'few-shot' al usar un modelo de lenguaje?",
        "thought": "Debo diferenciar según la cantidad de ejemplos que se dan en el prompt antes de pedir la tarea real: cero ejemplos frente a unos pocos ejemplos de referencia.",
        "assistant": "'Zero-shot' significa pedirle al modelo que resuelva una tarea sin darle ningún ejemplo previo, solo la instrucción directa. 'Few-shot' significa incluir en el propio prompt unos pocos ejemplos resueltos de la tarea antes de la pregunta real, para que el modelo entienda mejor el formato o el criterio esperado a partir de esos ejemplos, sin necesidad de reentrenarlo."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué es la ventana de contexto (context window) de un modelo de lenguaje?",
        "thought": "Debo definir la ventana de contexto como el límite de tokens que el modelo puede 'ver' a la vez (entrada + lo que va generando), y su consecuencia práctica.",
        "assistant": "La ventana de contexto es la cantidad máxima de tokens que un modelo puede procesar de una vez, contando tanto el texto de entrada como lo que va generando. Por ejemplo, El Cid v3 tiene un block_size de 1024 tokens. Si una conversación o documento supera ese límite, el modelo simplemente no puede 'ver' la parte que se sale de la ventana, lo que puede hacer que pierda contexto de mensajes anteriores en conversaciones largas."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "¿Qué es la cuantización (quantization) de un modelo y por qué se usa?",
        "thought": "Debo explicar que consiste en reducir la precisión numérica de los pesos (por ejemplo de 32 bits a 8 o 4 bits) para ahorrar memoria y acelerar la inferencia, con el trade-off de una posible pequeña pérdida de calidad.",
        "assistant": "La cuantización reduce la precisión numérica con la que se guardan los pesos del modelo, por ejemplo pasando de números de 32 bits (FP32) a representaciones de 8 o incluso 4 bits. Esto reduce mucho el tamaño en memoria del modelo y acelera la inferencia, especialmente en hardware con recursos limitados, a cambio de una pérdida de precisión que en la mayoría de los casos es pequeña, aunque puede notarse más en modelos ya de por sí pequeños."
    },
    {
        "cat": "Inteligencia Artificial",
        "user": "Con un modelo de solo 500 millones de parámetros, ¿qué tipo de tareas puedo esperar que haga bien y cuáles no?",
        "thought": "Debo dar una expectativa realista y honesta sobre las capacidades de un modelo de este tamaño frente a modelos mucho más grandes, sin desanimar pero sin prometer de más.",
        "assistant": "Un modelo de 500M de parámetros puede hacer razonablemente bien tareas acotadas y bien representadas en su entrenamiento: responder preguntas frecuentes de dominios que conoce, seguir instrucciones simples, generar código básico, corregir texto o mantener una conversación coherente en turnos cortos. Donde tendrá más dificultad es en razonamiento largo y encadenado, conocimiento muy amplio o poco frecuente en su entrenamiento, matemáticas complejas de varios pasos, y mantener coherencia en contextos muy largos. La calidad depende mucho más de la calidad y variedad de los datos de entrenamiento que del tamaño en sí, pero el tamaño sí limita el techo máximo alcanzable."
    }
]

# ==============================================================================
# DEDUPLICACIÓN (mismo patrón que agregador_dataset_cot_gui.py)
# ==============================================================================
def cargar_pares_existentes():
    """ Devuelve un set (pregunta, respuesta_con_thought) ya presentes en el dataset compartido. """
    existentes = set()
    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
            for linea in f:
                if linea.strip():
                    try:
                        data = json.loads(linea)
                        msgs = data.get("messages", [])
                        if len(msgs) >= 2:
                            p = msgs[0]["content"].strip()
                            r = msgs[1]["content"].strip()
                            existentes.add((p, r))
                    except Exception:
                        continue
    return existentes

def generar_dataset_masivo():
    print("🚀 Generando dataset de plantillas multidisciplinares...")

    lineas_txt = []
    registros_jsonl = []

    # CORREGIDO (calidad de datos): antes este bucle repetía las 5 plantillas
    # 50 veces (`for i in range(50)`) pegando un contador `[n]` a la pregunta
    # y un `(Ref: n)` a la respuesta, SOLO para que cada copia pareciera una
    # conversación "distinta" y así esquivar la deduplicación por (P, R) exacto.
    # Eso no es aumento de datos real: son las mismas 5 respuestas repetidas,
    # y además le enseña al modelo el hábito espurio de rematar cualquier
    # respuesta con un "(Ref: N)" sin ningún significado. Ahora se generan
    # las entradas UNA sola vez; si quieres más volumen real, añade más
    # plantillas distintas en TEMATICAS_Y_PLANTILLAS, no multiplicadores.
    for item in TEMATICAS_Y_PLANTILLAS:
        bloque_chatml = (
            f"<|im_start|>user\n{item['user']}<|im_end|>\n"
            f"<|im_start|>assistant\n<thought>\n{item['thought']}\n</thought>\n\n{item['assistant']}<|im_end|>\n"
        )
        lineas_txt.append(bloque_chatml)

        objeto_json = {
            "messages": [
                {"role": "user", "content": item['user']},
                {"role": "assistant", "content": f"<thought>\n{item['thought']}\n</thought>\n\n{item['assistant']}"}
            ]
        }
        registros_jsonl.append(objeto_json)

    # Archivo TXT de referencia/depuración: este sí se sobrescribe entero,
    # porque es solo una vista legible del lote generado en esta ejecución,
    # no el dataset acumulado que usa el fine-tuning.
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f_txt:
        f_txt.write("\n".join(lineas_txt))

    # CORREGIDO (bug de sobrescritura): antes -> open(OUTPUT_JSONL, "w", ...),
    # que BORRABA por completo el dataset compartido cada vez que se ejecutaba
    # este script. Ahora que el nombre coincide con el dataset que usan
    # finetune_gui.py y las demás herramientas de "agregar", sobrescribirlo
    # destruiría cualquier conversación añadida manualmente o importada antes.
    # Se abre en modo append ("a") y se deduplica igual que el resto de tools.
    existentes = cargar_pares_existentes()
    dedup_difuso = DeduplicadorDifuso(
        ruta_indice=RUTA_INDICE_DEDUP_SFT,
        # Mismos parámetros calibrados para texto corto que ampliar_dataset_txt_gui.py
        # -- ver el comentario allí: el shingle/umbral pensado para documentos
        # largos del corpus hundía la similitud real de preguntas cortas muy
        # por debajo de lo esperado.
        tamano_shingle=3,
        umbral_jaccard=0.5,
    )
    agregados = 0
    omitidos_exactos = 0
    omitidos_difusos = 0

    try:
        with open(OUTPUT_JSONL, "a", encoding="utf-8") as f_jsonl:
            for reg in registros_jsonl:
                p = reg["messages"][0]["content"].strip()
                r = reg["messages"][1]["content"].strip()

                if (p, r) in existentes:
                    omitidos_exactos += 1
                    continue

                # NUEVO: deduplicación difusa, además de la exacta de siempre --
                # detecta plantillas casi idénticas (la misma idea reformulada)
                # que la comparación exacta nunca habría detectado.
                texto_comparable = f"{p}\n{r}"
                es_dup_difuso, _motivo = dedup_difuso.es_duplicado(texto_comparable)
                if es_dup_difuso:
                    omitidos_difusos += 1
                    continue
                dedup_difuso.registrar(texto_comparable)

                f_jsonl.write(json.dumps(reg, ensure_ascii=False) + "\n")
                existentes.add((p, r))
                agregados += 1
    finally:
        dedup_difuso.conn.close()

    print("✅ ¡Dataset de plantillas generado con éxito!")
    print(f"📄 Archivo TXT de referencia: {OUTPUT_TXT}")
    print(f"💾 Archivo JSONL compartido:  {OUTPUT_JSONL}")
    print(f"📊 Nuevas entradas añadidas:  {agregados}")
    print(f"📊 Duplicados exactos omitidos: {omitidos_exactos}")
    print(f"📊 Duplicados similares (difusos) omitidos: {omitidos_difusos}")

if __name__ == "__main__":
    generar_dataset_masivo()
