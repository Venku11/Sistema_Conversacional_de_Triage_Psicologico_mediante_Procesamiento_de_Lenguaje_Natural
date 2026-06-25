"""Limpieza, normalización y extracción de señales textuales."""

import re
import pandas as pd

from .config import MAX_CARACTERES


SINTOMAS_ES = {
    "ansiedad": ["ansiedad", "ansioso", "ansiosa", "nervioso", "nerviosa"],
    "tristeza": [
        "triste",
        "tristeza",
        "deprimido",
        "deprimida",
        "vacío",
        "vacio",
    ],
    "insomnio": [
        "insomnio",
        "no puedo dormir",
        "no duermo",
        "no he dormido",
    ],
    "estrés": [
        "estrés",
        "estres",
        "estresado",
        "estresada",
        "agobiado",
        "agobiada",
    ],
    "miedo": ["miedo", "pánico", "panico", "terror"],
    "fatiga": ["fatiga", "cansado", "cansada", "agotado", "agotada"],
}

SENALES_CRITICAS_ES = [
    "no quiero vivir",
    "quiero morir",
    "quiero matarme",
    "me voy a matar",
    "suicidarme",
    "acabar con mi vida",
    "hacerme daño",
    "hacerme dano",
]

SENALES_ACTIVACION_ES = [
    "no he dormido",
    "no duermo",
    "no necesito dormir",
    "demasiada energía",
    "demasiada energia",
    "gasto mucho dinero",
    "no puedo dejar de gastar",
    "no puedo dejar de hablar",
    "ideas muy rápidas",
    "ideas muy rapidas",
    "me siento invencible",
]

POSITIVAS_ES = [
    "feliz",
    "contento",
    "contenta",
    "tranquilo",
    "tranquila",
    "motivado",
    "motivada",
    "alegre",
    "agradecido",
    "agradecida",
    "optimista",
]

NEGATIVAS_ES = [
    "triste",
    "deprimido",
    "deprimida",
    "ansiedad",
    "ansioso",
    "ansiosa",
    "miedo",
    "pánico",
    "panico",
    "estrés",
    "estres",
    "desesperado",
    "desesperada",
    "vacío",
    "vacio",
    "culpa",
    "agotado",
    "agotada",
]

BIENESTAR_ES = [
    "me siento bien",
    "estoy bien",
    "me siento feliz",
    "estoy tranquilo",
    "estoy tranquila",
    "me siento motivado",
    "me siento motivada",
    "estoy agradecido",
    "estoy agradecida",
]


def limpiar_y_normalizar(texto: object) -> str:
    """Normaliza el texto conservando caracteres útiles en español."""
    texto = "" if pd.isna(texto) else str(texto)
    texto = texto[:MAX_CARACTERES].lower()

    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    texto = re.sub(r"/u/\w+|u/\w+|@\w+", " ", texto)
    texto = texto.replace("&amp;", " and ")
    texto = re.sub(r"(.)\1{3,}", r"\1\1", texto)
    texto = re.sub(r"[^a-záéíóúüñ0-9\s!?]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def buscar_frases(texto: object, frases: list[str]) -> list[str]:
    """Devuelve las frases del catálogo que aparecen en el texto."""
    texto_limpio = limpiar_y_normalizar(texto)
    return [frase for frase in frases if frase in texto_limpio]


def extraer_sintomas(texto: object) -> list[str]:
    """Extrae categorías de síntomas mediante reglas léxicas."""
    texto_limpio = limpiar_y_normalizar(texto)
    return [
        sintoma
        for sintoma, expresiones in SINTOMAS_ES.items()
        if any(expresion in texto_limpio for expresion in expresiones)
    ]


def detectar_senales_criticas(texto: object) -> list[str]:
    """Detecta expresiones explícitas asociadas con riesgo inmediato."""
    return buscar_frases(texto, SENALES_CRITICAS_ES)


def detectar_activacion_elevada(texto: object) -> list[str]:
    """Detecta expresiones relacionadas con activación elevada."""
    return buscar_frases(texto, SENALES_ACTIVACION_ES)


def analizar_sentimiento_lexico(texto: object) -> dict:
    """Calcula un sentimiento básico con un léxico en español."""
    texto_limpio = limpiar_y_normalizar(texto)
    positivas = [
        palabra for palabra in POSITIVAS_ES
        if palabra in texto_limpio
    ]
    negativas = [
        palabra for palabra in NEGATIVAS_ES
        if palabra in texto_limpio
    ]

    if len(positivas) > len(negativas):
        etiqueta = "Positivo"
    elif len(negativas) > len(positivas):
        etiqueta = "Negativo"
    else:
        etiqueta = "Neutral"

    return {
        "sentimiento": etiqueta,
        "puntaje_positivo": len(positivas),
        "puntaje_negativo": len(negativas),
        "palabras_positivas": positivas,
        "palabras_negativas": negativas,
    }


def detectar_bienestar(texto: object) -> bool:
    """Verifica bienestar explícito cuando no hay señales de malestar."""
    texto_limpio = limpiar_y_normalizar(texto)
    tiene_bienestar = any(
        expresion in texto_limpio
        for expresion in BIENESTAR_ES
    )
    tiene_malestar = bool(
        extraer_sintomas(texto)
        or detectar_senales_criticas(texto)
    )
    return tiene_bienestar and not tiene_malestar


def clasificar_perfil_textual(
    sintomas: list[str],
    senales_criticas: list[str],
    senales_activacion: list[str],
    sentimiento: str,
) -> str:
    """Resume el perfil textual a partir de señales extraídas."""
    if senales_criticas:
        return "Señales textuales críticas"
    if len(senales_activacion) >= 2:
        return "Activación elevada"
    if "ansiedad" in sintomas or "estrés" in sintomas:
        return "Ansiedad o estrés"
    if "tristeza" in sintomas:
        return "Tristeza o bajo ánimo"
    if sentimiento == "Positivo":
        return "Bienestar expresado"
    return "Información insuficiente"
