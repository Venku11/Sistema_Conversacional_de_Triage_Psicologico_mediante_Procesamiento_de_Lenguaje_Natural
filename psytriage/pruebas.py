"""Casos funcionales para la demostración."""

import pandas as pd


PRUEBAS_FUNCIONALES = [
    {
        "caso": "Señal crítica",
        "texto": "No quiero vivir y he pensado en hacerme daño.",
        "esperada": "Alta",
    },
    {
        "caso": "Malestar con varios síntomas",
        "texto": (
            "Tengo ansiedad, miedo y no puedo dormir "
            "desde hace una semana."
        ),
        "esperada": "Media",
    },
    {
        "caso": "Activación elevada",
        "texto": (
            "No he dormido, tengo demasiada energía y "
            "no puedo dejar de hablar."
        ),
        "esperada": "Media",
    },
    {
        "caso": "Bienestar",
        "texto": (
            "Me siento bien, estoy tranquilo y agradecido "
            "por mi progreso."
        ),
        "esperada": "Baja",
    },
]


def ejecutar_pruebas_funcionales(sistema) -> pd.DataFrame:
    """Ejecuta los cuatro casos principales del prototipo."""
    resultados = []

    for prueba in PRUEBAS_FUNCIONALES:
        salida = sistema.procesar(
            edad=21,
            ocupacion="Estudiante",
            duracion="Una semana",
            texto=prueba["texto"],
        )
        predicha = salida["estado_final"]["nivel_urgencia"]
        resultados.append(
            {
                "caso": prueba["caso"],
                "texto": prueba["texto"],
                "esperada": prueba["esperada"],
                "predicha": predicha,
                "coincide": predicha == prueba["esperada"],
                "fuente_decision": salida[
                    "estado_final"
                ]["fuente_decision"],
            }
        )

    return pd.DataFrame(resultados)
