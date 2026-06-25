"""Entrena, evalúa y guarda el modelo de PsyTriage IA."""

import json

from psytriage.datos import preparar_dataset
from psytriage.evaluacion import (
    calcular_metricas,
    construir_analisis_errores,
    graficar_matriz_confusion,
)
from psytriage.modelo import entrenar_clasificador
from psytriage.persistencia import guardar_artefacto
from psytriage.pruebas import ejecutar_pruebas_funcionales
from psytriage.triage import SistemaPsyTriage


def main() -> None:
    """Ejecuta el pipeline completo de entrenamiento."""
    print("1. Preparando dataset...")
    df_modelo, archivos_omitidos = preparar_dataset()

    print("\nDistribución final:")
    print(df_modelo["urgencia"].value_counts())
    print("Total de textos:", len(df_modelo))
    print("Archivos omitidos:", len(archivos_omitidos))

    print("\n2. Generando embeddings y entrenando la SVM...")
    modelo_embeddings, modelo_urgencia, resultados = (
        entrenar_clasificador(df_modelo)
    )

    print("\n3. Evaluando el modelo...")
    metricas, reporte_df = calcular_metricas(
        resultados["y_test"],
        resultados["pred_test"],
    )
    print(json.dumps(metricas, indent=2, ensure_ascii=False))
    print("\nReporte por clase:")
    print(reporte_df.round(4))

    errores = construir_analisis_errores(
        df_modelo,
        resultados["idx_test"],
        resultados["pred_test"],
        resultados["proba_test"],
    )
    print("\nErrores con mayor confianza:")
    print(
        errores[errores["es_error"]][
            [
                "texto_limpio",
                "urgencia",
                "prediccion",
                "confianza",
                "tipo_error",
            ]
        ].head(12)
    )

    graficar_matriz_confusion(
        resultados["y_test"],
        resultados["pred_test"],
    )

    sistema = SistemaPsyTriage(
        modelo_embeddings,
        modelo_urgencia,
    )
    print("\n4. Pruebas funcionales:")
    print(ejecutar_pruebas_funcionales(sistema))

    ruta = guardar_artefacto(
        modelo_urgencia,
        metricas,
    )
    print("\n5. Artefacto guardado en:", ruta)
    print("No se guardaron textos originales ni datos personales.")


if __name__ == "__main__":
    main()
