"""Inicia la interfaz web utilizando el modelo entrenado."""

from psytriage.config import EN_COLAB
from psytriage.interfaz import crear_interfaz
from psytriage.persistencia import cargar_sistema


def main() -> None:
    """Carga el sistema y abre la interfaz Gradio."""
    sistema, paquete = cargar_sistema()
    print(
        "Modelo cargado:",
        paquete["version_sistema"],
    )

    interfaz = crear_interfaz(sistema)
    interfaz.launch(
        share=EN_COLAB,
        show_error=True,
    )


if __name__ == "__main__":
    main()
