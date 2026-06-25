"""Representación vectorial, entrenamiento y predicción."""

import random

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .config import (
    BATCH_EMBEDDINGS,
    NOMBRE_EMBEDDING,
    SEED,
    TEST_SIZE,
)


def configurar_semillas(seed: int = SEED) -> None:
    """Fija semillas para mejorar la reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def obtener_dispositivo() -> str:
    """Selecciona GPU cuando está disponible."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def cargar_modelo_embeddings(
    nombre: str = NOMBRE_EMBEDDING,
    dispositivo: str | None = None,
) -> SentenceTransformer:
    """Carga el modelo de embeddings."""
    return SentenceTransformer(
        nombre,
        device=dispositivo or obtener_dispositivo(),
    )


def entrenar_clasificador(
    df_modelo,
    modelo_embeddings: SentenceTransformer | None = None,
) -> tuple[SentenceTransformer, SVC, dict]:
    """Genera embeddings, divide los datos y entrena una SVM lineal."""
    configurar_semillas()

    if modelo_embeddings is None:
        modelo_embeddings = cargar_modelo_embeddings()

    textos = df_modelo["texto_limpio"].tolist()
    y = df_modelo["urgencia"].to_numpy()
    indices = np.arange(len(df_modelo))

    embeddings = modelo_embeddings.encode(
        textos,
        batch_size=BATCH_EMBEDDINGS,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    idx_train, idx_test = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    modelo_urgencia = SVC(
        kernel="linear",
        C=1.0,
        probability=True,
        class_weight="balanced",
        random_state=SEED,
    )
    modelo_urgencia.fit(
        embeddings[idx_train],
        y[idx_train],
    )

    pred_test = modelo_urgencia.predict(
        embeddings[idx_test]
    )
    proba_test = modelo_urgencia.predict_proba(
        embeddings[idx_test]
    )

    resultados = {
        "idx_train": idx_train,
        "idx_test": idx_test,
        "y_train": y[idx_train],
        "y_test": y[idx_test],
        "pred_test": pred_test,
        "proba_test": proba_test,
    }
    return modelo_embeddings, modelo_urgencia, resultados


def predecir_urgencia(
    texto_limpio: str,
    modelo_embeddings: SentenceTransformer,
    modelo_urgencia: SVC,
) -> dict:
    """Predice la urgencia y devuelve probabilidades por clase."""
    embedding = modelo_embeddings.encode(
        [texto_limpio],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    probabilidades = modelo_urgencia.predict_proba(embedding)[0]
    clases = modelo_urgencia.classes_
    indice_max = int(np.argmax(probabilidades))

    return {
        "urgencia": str(clases[indice_max]),
        "confianza": float(probabilidades[indice_max]),
        "probabilidades": {
            str(clase): float(probabilidad)
            for clase, probabilidad in zip(
                clases,
                probabilidades,
            )
        },
    }
