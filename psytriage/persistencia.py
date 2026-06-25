"""Guardado y carga del artefacto entrenado."""

from pathlib import Path

import joblib

from .config import (
    MAPA_URGENCIA_POR_SUBREDDIT,
    MAX_MUESTRAS_POR_CLASE,
    NOMBRE_EMBEDDING,
    ORDEN_CLASES,
    RUTA_MODELO,
    SEED,
    UMBRAL_BAJA_CONFIANZA,
    VERSION_SISTEMA,
)
from .modelo import cargar_modelo_embeddings
from .triage import SistemaPsyTriage


def guardar_artefacto(
    modelo_urgencia,
    metricas: dict,
    ruta: str | Path = RUTA_MODELO,
) -> Path:
    """Guarda un único archivo con modelo, configuración y métricas."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    paquete_modelo = {
        "version_sistema": VERSION_SISTEMA,
        "modelo_embeddings_nombre": NOMBRE_EMBEDDING,
        "modelo_urgencia": modelo_urgencia,
        "orden_clases": ORDEN_CLASES,
        "configuracion": {
            "seed": SEED,
            "max_muestras_por_clase": MAX_MUESTRAS_POR_CLASE,
            "umbral_baja_confianza": UMBRAL_BAJA_CONFIANZA,
            "mapa_urgencia_por_subreddit": (
                MAPA_URGENCIA_POR_SUBREDDIT
            ),
        },
        "metricas_prueba": metricas,
        "limitacion_etiquetas": (
            "Las etiquetas se derivan del subreddit y no son "
            "anotaciones clínicas."
        ),
    }

    joblib.dump(paquete_modelo, ruta)
    return ruta


def cargar_sistema(
    ruta: str | Path = RUTA_MODELO,
    dispositivo: str | None = None,
) -> tuple[SistemaPsyTriage, dict]:
    """Carga la SVM y el modelo de embeddings requerido."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {ruta}. "
            "Ejecuta primero entrenar.py."
        )

    paquete = joblib.load(ruta)
    modelo_embeddings = cargar_modelo_embeddings(
        nombre=paquete["modelo_embeddings_nombre"],
        dispositivo=dispositivo,
    )

    sistema = SistemaPsyTriage(
        modelo_embeddings=modelo_embeddings,
        modelo_urgencia=paquete["modelo_urgencia"],
        umbral_baja_confianza=paquete[
            "configuracion"
        ]["umbral_baja_confianza"],
    )
    return sistema, paquete
