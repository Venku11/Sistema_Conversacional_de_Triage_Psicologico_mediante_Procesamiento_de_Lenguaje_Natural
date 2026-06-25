"""Interfaz web del prototipo con Gradio."""

import json

import gradio as gr


def crear_interfaz(sistema) -> gr.Blocks:
    """Construye la interfaz sin iniciarla automáticamente."""

    def procesar_interfaz(edad, ocupacion, duracion, texto):
        try:
            salida = sistema.procesar(
                edad=edad,
                ocupacion=ocupacion,
                duracion=duracion,
                texto=texto,
            )
        except ValueError as error:
            return (
                f"**Error de entrada:** {error}",
                "",
                "{}",
            )

        resultado = salida["resultado"]
        resumen = (
            f"**Urgencia final:** "
            f"{resultado['urgencia_final']}  \n"
            f"**Predicción de la SVM:** "
            f"{resultado['urgencia_modelo']}  \n"
            f"**Fuente de decisión:** "
            f"{resultado['fuente_decision']}  \n"
            f"**Confianza:** "
            f"{resultado['confianza_modelo']:.2%}  \n"
            f"**Síntomas detectados:** "
            f"{', '.join(resultado['sintomas_detectados']) or 'Ninguno'}  \n"
            f"**Perfil textual:** "
            f"{resultado['perfil_emocional_textual']}"
        )

        return (
            salida["respuesta"],
            resumen,
            json.dumps(
                salida["estado_final"],
                indent=2,
                ensure_ascii=False,
            ),
        )

    with gr.Blocks(title="PsyTriage IA") as interfaz:
        gr.Markdown(
            """
            # PsyTriage IA
            Agente académico de triage psicológico de primer nivel.

            No realiza diagnósticos ni sustituye atención profesional.
            No introduzcas información personal real durante la demostración.
            """
        )

        with gr.Row():
            with gr.Column():
                entrada_edad = gr.Number(
                    label="Edad",
                    precision=0,
                    value=21,
                )
                entrada_ocupacion = gr.Textbox(
                    label="Ocupación principal",
                    value="Estudiante",
                )
                entrada_duracion = gr.Textbox(
                    label="¿Desde cuándo te sientes así?",
                    value="Desde hace una semana",
                )
                entrada_texto = gr.Textbox(
                    label="Describe cómo te has sentido",
                    lines=6,
                    placeholder=(
                        "Ejemplo: Tengo ansiedad y no puedo dormir."
                    ),
                )
                boton = gr.Button("Analizar")

            with gr.Column():
                salida_respuesta = gr.Markdown()
                salida_resumen = gr.Markdown()
                salida_estado = gr.Code(
                    label="Estado final del DST",
                    language="json",
                )

        gr.Examples(
            examples=[
                [
                    21,
                    "Estudiante",
                    "Desde hoy",
                    "No quiero vivir y he pensado en hacerme daño.",
                ],
                [
                    21,
                    "Estudiante",
                    "Desde hace una semana",
                    "Tengo ansiedad, miedo y no puedo dormir.",
                ],
                [
                    21,
                    "Estudiante",
                    "Desde hace varios días",
                    (
                        "Me siento bien, estoy tranquilo y "
                        "agradecido."
                    ),
                ],
            ],
            inputs=[
                entrada_edad,
                entrada_ocupacion,
                entrada_duracion,
                entrada_texto,
            ],
        )

        boton.click(
            fn=procesar_interfaz,
            inputs=[
                entrada_edad,
                entrada_ocupacion,
                entrada_duracion,
                entrada_texto,
            ],
            outputs=[
                salida_respuesta,
                salida_resumen,
                salida_estado,
            ],
        )

    return interfaz
