# -*- coding: utf-8 -*-
"""
generar_pdf_desde_markdown.py

Conversor genérico de Markdown a PDF, con el mismo estilo visual que ya
usan las guías del proyecto (títulos, tablas, cajas de nota) -- pero
leyendo el contenido DIRECTAMENTE del .md, en vez de tenerlo duplicado a
mano en código Python. Así, actualizar una guía significa editar el .md
una sola vez; el PDF se regenera con el mismo contenido siempre, sin
riesgo de que las dos versiones se desincronicen (que es exactamente lo
que le pasó a las guías anteriores).

Soporta: encabezados (# ## ###), párrafos con **negrita** y `código`,
tablas Markdown, bloques de código con ```, citas en bloque (>, como
cajas de nota destacadas), listas con - o *, separadores (---), y un
salto de página automático antes de cada sección de nivel 2 (##).

Uso:
    python3 generar_pdf_desde_markdown.py entrada.md salida.pdf "Subtítulo de portada"
"""
import os
import re
import sys

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Preformatted,
    Table, TableStyle, HRFlowable, KeepTogether
)

styles = getSampleStyleSheet()

estilo_titulo = ParagraphStyle(
    "TituloPortada", parent=styles["Title"], fontSize=25, leading=31,
    spaceAfter=6, textColor=colors.HexColor("#1a2b4c"),
)
estilo_subtitulo = ParagraphStyle(
    "SubtituloPortada", parent=styles["Normal"], fontSize=13.5, leading=17,
    alignment=TA_CENTER, textColor=colors.HexColor("#555555"), spaceAfter=4,
)
estilo_h1 = ParagraphStyle(
    "H1", parent=styles["Heading1"], fontSize=17, leading=21,
    spaceBefore=16, spaceAfter=9, textColor=colors.HexColor("#1a2b4c"),
)
estilo_h2 = ParagraphStyle(
    "H2", parent=styles["Heading2"], fontSize=12.5, leading=16,
    spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#2c4770"),
)
estilo_body = ParagraphStyle(
    "Body", parent=styles["Normal"], fontSize=10.2, leading=14.8,
    alignment=TA_JUSTIFY, spaceAfter=8,
)
estilo_lista = ParagraphStyle(
    "Lista", parent=estilo_body, leftIndent=14, spaceAfter=4,
)
estilo_codigo = ParagraphStyle(
    "Codigo", parent=styles["Normal"], fontName="Courier", fontSize=8.3,
    leading=11, textColor=colors.HexColor("#1a2b4c"),
)
estilo_nota_cuerpo = ParagraphStyle(
    "NotaCuerpo", parent=estilo_body, fontSize=9.7, spaceAfter=0,
)
estilo_tabla_header = ParagraphStyle(
    "TablaHeader", parent=estilo_body, fontName="Helvetica-Bold", fontSize=9.3,
    textColor=colors.white, spaceAfter=0, alignment=TA_CENTER,
)
estilo_tabla_celda = ParagraphStyle(
    "TablaCelda", parent=estilo_body, fontSize=9, spaceAfter=0, alignment=TA_LEFT,
)

import textwrap

ANCHO_UTIL = 16.2 * cm
CARACTERES_MAX_POR_LINEA_CODIGO = 88  # calculado para Courier 8.3pt en ANCHO_UTIL, con margen

# CORREGIDO (encontrado al revisar el PDF real, no solo el texto extraído):
# los caracteres de dibujo de líneas (├── │ └── ─) que se usan en árboles
# de carpetas en los bloques de código NO existen en las fuentes estándar
# de 14 que trae reportlab (Courier, Helvetica...) -- se renderizaban como
# rectángulos negros sólidos (glifo "no encontrado"), no como el carácter
# real. Se sustituyen por equivalentes ASCII, que sí están garantizados en
# cualquier fuente.
_SUSTITUCIONES_CARACTERES = {
    "├──": "|--", "└──": "`--", "│": "|", "─": "-", "┌": "+", "┐": "+", "┘": "+", "└": "+",
    "→": "->", "←": "<-", "▼": "v", "▲": "^",
}

# Emojis y símbolos fuera del rango que soportan las fuentes estándar de
# reportlab -- se ELIMINAN por completo en bloques de código (no se
# pueden sustituir por un ASCII equivalente razonable como sí se hace con
# las líneas de árbol). Cubre los rangos Unicode donde vive la inmensa
# mayoría de emojis usados en el proyecto (✅❌⚠️📊💾🔬🚀 etc.), en vez de
# listar cada símbolo concreto uno a uno.
_RANGO_EMOJIS = re.compile(
    "["
    "\U0001F300-\U0001FAFF"  # símbolos y pictogramas, emoticonos, transporte, etc.
    "\U00002600-\U000027BF"  # símbolos diversos y dingbats (☁️ ✅ ❌ ⚠️ ✂️...)
    "\U0001F000-\U0001F0FF"
    "\U00002190-\U000021FF"  # flechas
    "\U00002B00-\U00002BFF"  # símbolos y flechas diversos (⭐ ⭕ ⬅️...)
    "\U0000FE00-\U0000FE0F"  # selectores de variación (el "️" tras ⚠)
    "]"
    " ?",  # consume tambien UN espacio inmediatamente después del emoji, si lo hay
    flags=re.UNICODE,
)


def _quitar_emojis(texto):
    """
    Solo elimina el emoji y, si lo había, UN espacio inmediatamente
    después (vía el propio patrón). Deliberadamente NO colapsa espacios
    múltiples ni recorta los extremos aquí -- eso destruiría la
    indentación real de un bloque de código (4 espacios seguidos son
    significativos en Python, no un accidente de formato). La limpieza
    cosmética adicional (espacios sueltos, extremos) se hace aparte, solo
    para texto en línea -- ver _md_inline_a_reportlab.
    """
    return _RANGO_EMOJIS.sub("", texto)


def _sanear_caracteres_no_soportados(texto):
    for original, reemplazo in _SUSTITUCIONES_CARACTERES.items():
        texto = texto.replace(original, reemplazo)
    return texto


def _ajustar_lineas_codigo(texto_codigo, max_caracteres=CARACTERES_MAX_POR_LINEA_CODIGO):
    """
    CORREGIDO (mismo hallazgo): Preformatted no ajusta líneas largas al
    ancho de la página -- una línea de código o de árbol de carpetas más
    larga que el ancho disponible simplemente se salía por el borde
    derecho de la hoja, cortada. Se ajusta manualmente cada línea larga,
    preservando la indentación inicial en las líneas de continuación para
    que siga pareciendo parte del mismo bloque.
    """
    lineas_resultado = []
    for linea in texto_codigo.split("\n"):
        if len(linea) <= max_caracteres:
            lineas_resultado.append(linea)
            continue
        indentacion = len(linea) - len(linea.lstrip(" "))
        envueltas = textwrap.wrap(
            linea, width=max_caracteres,
            subsequent_indent=" " * min(indentacion + 4, max_caracteres // 2),
            break_long_words=True, break_on_hyphens=False,
        )
        lineas_resultado.extend(envueltas if envueltas else [linea])
    return "\n".join(lineas_resultado)


def _md_inline_a_reportlab(texto):
    """
    Traduce el formato en línea de Markdown a las etiquetas que entiende
    reportlab: **negrita** -> <b>, *cursiva* -> <i>, `código` -> fuente
    monoespaciada, [texto](url) -> texto (un PDF estático no tiene forma
    de saltar a un ancla de página, así que se conserva solo el texto
    visible del enlace, no la URL), elimina emojis (mismas fuentes
    estándar sin soporte para ellos que en los bloques de código), y
    escapa los caracteres que reportlab interpretaría como XML.
    """
    texto = _quitar_emojis(texto)
    # Limpieza cosmética SOLO para texto en línea (párrafos, tablas,
    # listas) -- aquí los espacios múltiples nunca son significativos,
    # a diferencia de un bloque de código, así que es seguro colapsarlos.
    texto = re.sub(r" {2,}", " ", texto).strip()
    texto = texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # CORREGIDO (bug real encontrado en el PDF generado: la tabla de
    # contenidos salía con la sintaxis de enlace literal, sin convertir --
    # "[Visión general](#1-visión-general)" tal cual, en vez de solo
    # "Visión general"). Debe ir ANTES de negrita/cursiva, por si el texto
    # del enlace contiene asteriscos.
    texto = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", texto)
    texto = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", texto)
    # Cursiva de un solo asterisco -- se aplica DESPUÉS de la negrita
    # (que ya consumió los pares "**"), así que lo que quede con un solo
    # "*" a cada lado es cursiva real, no un resto de negrita sin cerrar.
    texto = re.sub(r"\*(.+?)\*", r"<i>\1</i>", texto)
    texto = re.sub(r"`(.+?)`", r'<font face="Courier" size="9">\1</font>', texto)
    return texto


_MARCADOR_PIPE_ESCAPADO = "\x00PIPE\x00"


def _parsear_fila_tabla(linea):
    # CORREGIDO (bug real encontrado al generar el PDF de verdad): antes se
    # dividía por CUALQUIER "|", incluida una barra vertical escapada
    # (\|) usada dentro de una celda para representar el carácter literal
    # -- por ejemplo, en `<|im_start|>` dentro de una tabla. Eso partía
    # una sola celda en varias columnas de más, descuadrando toda la
    # tabla. Ahora se protege "\|" con un marcador temporal antes de
    # dividir, y se restaura como "|" literal después.
    linea_protegida = linea.replace("\\|", _MARCADOR_PIPE_ESCAPADO)
    celdas = [c.strip() for c in linea_protegida.strip().strip("|").split("|")]
    return [c.replace(_MARCADOR_PIPE_ESCAPADO, "|") for c in celdas]


def _es_separador_tabla(linea):
    celdas = _parsear_fila_tabla(linea)
    return all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in celdas)


def convertir_markdown_a_story(ruta_md):
    """
    Recorre el Markdown línea a línea y construye la lista de elementos
    (`story`) que espera reportlab -- el mismo tipo de lista que ya
    construían a mano los generadores anteriores, solo que aquí se deriva
    del propio texto en vez de escribirse dos veces.
    """
    with open(ruta_md, encoding="utf-8") as f:
        lineas = f.readlines()

    story = []
    i = 0
    titulo_portada = None
    primera_h1_vista = False

    while i < len(lineas):
        linea_cruda = lineas[i]
        linea = linea_cruda.rstrip("\n")
        stripped = linea.strip()

        # Título de portada (# Título, se espera solo en la primera línea real)
        if stripped.startswith("# ") and titulo_portada is None:
            titulo_portada = stripped[2:].strip()
            i += 1
            continue

        # Encabezados de sección (## N. Texto) -- salto de página antes,
        # salvo la primerísima sección tras la portada.
        if stripped.startswith("## "):
            if primera_h1_vista:
                story.append(PageBreak())
            primera_h1_vista = True
            story.append(Paragraph(_md_inline_a_reportlab(stripped[3:].strip()), estilo_h1))
            i += 1
            continue

        # Subsecciones (### Texto)
        if stripped.startswith("### "):
            story.append(Paragraph(_md_inline_a_reportlab(stripped[4:].strip()), estilo_h2))
            i += 1
            continue

        # Separador horizontal (---) -- se ignora como maquetación (el
        # salto de página ya lo gestionan los propios encabezados de
        # sección), salvo que aparezca suelto entre párrafos, donde se
        # traduce en una línea fina divisoria.
        if stripped == "---":
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#dddddd")))
            story.append(Spacer(1, 8))
            i += 1
            continue

        # Bloques de código (```...```)
        if stripped.startswith("```"):
            i += 1
            lineas_codigo = []
            while i < len(lineas) and not lineas[i].strip().startswith("```"):
                lineas_codigo.append(lineas[i].rstrip("\n"))
                i += 1
            i += 1  # saltar la línea de cierre ```
            texto_codigo = "\n".join(lineas_codigo)
            texto_codigo = _sanear_caracteres_no_soportados(texto_codigo)
            texto_codigo = _quitar_emojis(texto_codigo)
            texto_codigo = _ajustar_lineas_codigo(texto_codigo)
            tabla_codigo = Table(
                [[Preformatted(texto_codigo, estilo_codigo)]], colWidths=[ANCHO_UTIL]
            )
            tabla_codigo.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f5f5f5")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(tabla_codigo)
            story.append(Spacer(1, 8))
            continue

        # Tablas Markdown: línea de cabecera, línea separadora (---|---), filas
        if stripped.startswith("|") and i + 1 < len(lineas) and _es_separador_tabla(lineas[i + 1]):
            encabezados = _parsear_fila_tabla(stripped)
            i += 2  # cabecera + separador
            filas = []
            while i < len(lineas) and lineas[i].strip().startswith("|"):
                filas.append(_parsear_fila_tabla(lineas[i].strip()))
                i += 1
            datos = [[Paragraph(_md_inline_a_reportlab(h), estilo_tabla_header) for h in encabezados]]
            for fila in filas:
                datos.append([Paragraph(_md_inline_a_reportlab(c), estilo_tabla_celda) for c in fila])
            ancho_col = ANCHO_UTIL / len(encabezados)
            t = Table(datos, colWidths=[ancho_col] * len(encabezados))
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a2b4c")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f7f7f7"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(t)
            story.append(Spacer(1, 10))
            continue

        # Citas en bloque (> texto) -- se agrupan líneas consecutivas y se
        # muestran como una caja de nota destacada, igual que las que ya
        # usaban las guías originales.
        if stripped.startswith(">"):
            lineas_cita = []
            while i < len(lineas) and lineas[i].strip().startswith(">"):
                lineas_cita.append(lineas[i].strip().lstrip(">").strip())
                i += 1
            texto_cita = " ".join(l for l in lineas_cita if l)
            caja = Table(
                [[Paragraph(_md_inline_a_reportlab(texto_cita), estilo_nota_cuerpo)]],
                colWidths=[ANCHO_UTIL],
            )
            caja.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff6e6")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e8c27a")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(caja)
            story.append(Spacer(1, 10))
            continue

        # Líneas en blanco -- separan párrafos, se ignoran individualmente
        if not stripped:
            i += 1
            continue

        # Listas (- item / * item), agrupando líneas consecutivas
        if stripped.startswith(("- ", "* ")):
            while i < len(lineas) and lineas[i].strip().startswith(("- ", "* ")):
                texto_item = lineas[i].strip()[2:].strip()
                story.append(Paragraph("&bull; " + _md_inline_a_reportlab(texto_item), estilo_lista))
                i += 1
            story.append(Spacer(1, 4))
            continue

        # CORREGIDO (bug real: la tabla de contenidos, una lista numerada
        # "1. [Texto](#ancla)", caía en el párrafo genérico de más abajo
        # -- que junta líneas consecutivas en un único párrafo -- y todas
        # las entradas quedaban aplastadas en un solo bloque de texto
        # envuelto, en vez de una lista con un ítem por línea). Listas
        # numeradas (1. item / 2. item...), mismo tratamiento que las de
        # guión, conservando el número original de cada línea tal cual
        # viene escrito en el Markdown (no se renumera).
        match_lista_numerada = re.match(r"^(\d+)\.\s+(.*)", stripped)
        if match_lista_numerada:
            while i < len(lineas):
                m = re.match(r"^(\d+)\.\s+(.*)", lineas[i].strip())
                if not m:
                    break
                numero, texto_item = m.group(1), m.group(2)
                story.append(Paragraph(f"{numero}. " + _md_inline_a_reportlab(texto_item), estilo_lista))
                i += 1
            story.append(Spacer(1, 4))
            continue

        # Párrafo normal -- se acumulan líneas consecutivas no vacías
        # (Markdown considera esto un único párrafo envuelto)
        lineas_parrafo = [stripped]
        i += 1
        while i < len(lineas) and lineas[i].strip() and not lineas[i].strip().startswith(
            ("#", "```", "|", ">", "-", "*", "---")
        ) and not re.match(r"^\d+\.\s+", lineas[i].strip()):
            lineas_parrafo.append(lineas[i].strip())
            i += 1
        texto_parrafo = " ".join(lineas_parrafo)
        story.append(Paragraph(_md_inline_a_reportlab(texto_parrafo), estilo_body))

    return story, titulo_portada


def generar_pdf(ruta_md, ruta_pdf, subtitulo_portada=""):
    story_contenido, titulo = convertir_markdown_a_story(ruta_md)

    story = []
    story.append(Spacer(1, 5 * cm))
    story.append(Paragraph(titulo or "El Cid v3", estilo_titulo))
    if subtitulo_portada:
        story.append(Spacer(1, 0.5 * cm))
        story.append(Paragraph(subtitulo_portada, estilo_subtitulo))
    story.append(Spacer(1, 1 * cm))
    story.append(HRFlowable(width="40%", thickness=1.2, color=colors.HexColor("#1a2b4c"), hAlign="CENTER"))
    story.append(PageBreak())
    story.extend(story_contenido)

    def pie_de_pagina(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#999999"))
        canvas.drawString(2 * cm, 1.3 * cm, titulo or "El Cid v3")
        canvas.drawRightString(A4[0] - 2 * cm, 1.3 * cm, f"Página {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        ruta_pdf, pagesize=A4,
        topMargin=2.2 * cm, bottomMargin=2.2 * cm,
        leftMargin=2.2 * cm, rightMargin=2.2 * cm,
        title=titulo or "El Cid v3", author="Eric Munoz",
    )
    doc.build(story, onFirstPage=pie_de_pagina, onLaterPages=pie_de_pagina)
    print(f"PDF generado: {ruta_pdf}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Uso: python3 generar_pdf_desde_markdown.py entrada.md salida.pdf [subtítulo de portada]")
        sys.exit(1)
    ruta_entrada = sys.argv[1]
    ruta_salida = sys.argv[2]
    subtitulo = sys.argv[3] if len(sys.argv) > 3 else ""
    generar_pdf(ruta_entrada, ruta_salida, subtitulo)
