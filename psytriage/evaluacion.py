"""Métricas y análisis de errores del clasificador."""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from .config import ORDEN_CLASES


def calcular_metricas(y_test, pred_test) -> tuple[dict, pd.DataFrame]:
    """Calcula métricas generales y métricas de la clase Alta."""
    reporte_dict = classification_report(
        y_test,
        pred_test,
        labels=ORDEN_CLASES,
        output_dict=True,
        zero_division=0,
    )

    reporte_df = (
        pd.DataFrame(reporte_dict)
        .T
        .rename(
            columns={
                "precision": "Precisión",
                "recall": "Recall",
                "f1-score": "F1",
                "support": "Soporte",
            }
        )
    )

    real_alta = y_test == "Alta"
    pred_alta = pred_test == "Alta"
    falsos_negativos_alta = int(
        (real_alta & ~pred_alta).sum()
    )
    total_altas = int(real_alta.sum())

    metricas = {
        "accuracy": float(
            accuracy_score(y_test, pred_test)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, pred_test)
        ),
        "f1_macro": float(
            f1_score(
                y_test,
                pred_test,
                labels=ORDEN_CLASES,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_alta": float(
            recall_score(
                real_alta,
                pred_alta,
                zero_division=0,
            )
        ),
        "precision_alta": float(
            precision_score(
                real_alta,
                pred_alta,
                zero_division=0,
            )
        ),
        "f1_alta": float(
            f1_score(
                real_alta,
                pred_alta,
                zero_division=0,
            )
        ),
        "falsos_negativos_alta": falsos_negativos_alta,
        "total_reales_alta": total_altas,
        "tasa_falsos_negativos_alta": (
            float(falsos_negativos_alta / total_altas)
            if total_altas
            else 0.0
        ),
    }
    return metricas, reporte_df


def construir_analisis_errores(
    df_modelo: pd.DataFrame,
    idx_test,
    pred_test,
    proba_test,
) -> pd.DataFrame:
    """Construye una tabla con aciertos y tipos de error."""
    df_prueba = (
        df_modelo.iloc[idx_test][
            ["texto", "texto_limpio", "subreddit", "urgencia"]
        ]
        .copy()
        .reset_index(drop=True)
    )
    df_prueba["prediccion"] = pred_test
    df_prueba["confianza"] = proba_test.max(axis=1)
    df_prueba["es_error"] = (
        df_prueba["urgencia"] != df_prueba["prediccion"]
    )

    def clasificar_tipo_error(fila) -> str:
        if not fila["es_error"]:
            return "Acierto"
        if fila["urgencia"] == "Alta":
            return "Falso negativo de Alta"
        if fila["prediccion"] == "Alta":
            return "Falso positivo de Alta"
        return "Confusión Media/Baja"

    df_prueba["tipo_error"] = df_prueba.apply(
        clasificar_tipo_error,
        axis=1,
    )
    return df_prueba.sort_values(
        "confianza",
        ascending=False,
    )


def graficar_matriz_confusion(y_test, pred_test) -> None:
    """Muestra la matriz de confusión sin guardar archivos extra."""
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        pred_test,
        labels=ORDEN_CLASES,
        display_labels=ORDEN_CLASES,
        cmap="Blues",
        colorbar=False,
    )
    plt.title("Matriz de confusión del clasificador de urgencia")
    plt.tight_layout()
    plt.show()
