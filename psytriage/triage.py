"""Sistema híbrido, DST y generación controlada."""

from .config import UMBRAL_BAJA_CONFIANZA, VERSION_SISTEMA
from .modelo import predecir_urgencia
from .preprocesamiento import (
    analizar_sentimiento_lexico,
    clasificar_perfil_textual,
    detectar_activacion_elevada,
    detectar_bienestar,
    detectar_senales_criticas,
    extraer_sintomas,
    limpiar_y_normalizar,
)


class SistemaPsyTriage:
    """Encapsula el clasificador, las reglas y el gestor de diálogo."""

    def __init__(
        self,
        modelo_embeddings,
        modelo_urgencia,
        umbral_baja_confianza: float = UMBRAL_BAJA_CONFIANZA,
    ) -> None:
        self.modelo_embeddings = modelo_embeddings
        self.modelo_urgencia = modelo_urgencia
        self.umbral_baja_confianza = umbral_baja_confianza

    @staticmethod
    def validar_entrada(
        edad,
        ocupacion,
        duracion,
        texto,
    ) -> int:
        """Valida la información mínima del usuario."""
        try:
            edad = int(edad)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "La edad debe escribirse con números."
            ) from error

        if not 13 <= edad <= 120:
            raise ValueError(
                "La edad debe estar entre 13 y 120 años."
            )
        if not str(ocupacion).strip():
            raise ValueError(
                "Escribe la ocupación principal."
            )
        if not str(duracion).strip():
            raise ValueError(
                "Indica desde cuándo aparecen los síntomas."
            )
        if len(str(texto).strip()) < 8:
            raise ValueError(
                "Describe con mayor detalle cómo te has sentido."
            )
        return edad

    def crear_estado_pretriage(
        self,
        edad,
        ocupacion,
        duracion,
        texto,
    ) -> dict:
        """Construye el estado JSON antes de calcular el triage."""
        edad = self.validar_entrada(
            edad,
            ocupacion,
            duracion,
            texto,
        )
        return {
            "version_sistema": VERSION_SISTEMA,
            "edad": edad,
            "ocupacion": str(ocupacion).strip(),
            "duracion_sintomas": str(duracion).strip(),
            "sintomas_principales": str(texto).strip(),
            "paso_actual": "listo_para_triage",
        }

    def evaluar_texto(self, texto: str) -> dict:
        """Combina SVM, extracción textual y reglas de seguridad."""
        texto_limpio = limpiar_y_normalizar(texto)
        if len(texto_limpio) < 8:
            raise ValueError(
                "El texto es demasiado corto para realizar el análisis."
            )

        prediccion = predecir_urgencia(
            texto_limpio,
            self.modelo_embeddings,
            self.modelo_urgencia,
        )
        urgencia_modelo = prediccion["urgencia"]
        confianza = prediccion["confianza"]

        sintomas = extraer_sintomas(texto)
        criticas = detectar_senales_criticas(texto)
        activacion = detectar_activacion_elevada(texto)
        bienestar = detectar_bienestar(texto)
        sentimiento = analizar_sentimiento_lexico(texto)

        # Las reglas explícitas tienen prioridad para reducir omisiones graves.
        if criticas:
            urgencia_final = "Alta"
            fuente_decision = "Regla de seguridad crítica"
        elif len(activacion) >= 2:
            urgencia_final = "Media"
            fuente_decision = "Regla de activación elevada"
        elif len(sintomas) >= 2 and urgencia_modelo == "Baja":
            urgencia_final = "Media"
            fuente_decision = (
                "Regla conservadora por múltiples síntomas"
            )
        elif bienestar:
            urgencia_final = "Baja"
            fuente_decision = (
                "Regla de bienestar sin señales de malestar"
            )
        else:
            urgencia_final = urgencia_modelo
            fuente_decision = "Clasificador SVM"

        perfil = clasificar_perfil_textual(
            sintomas=sintomas,
            senales_criticas=criticas,
            senales_activacion=activacion,
            sentimiento=sentimiento["sentimiento"],
        )

        return {
            "texto_limpio": texto_limpio,
            "urgencia_modelo": urgencia_modelo,
            "urgencia_final": urgencia_final,
            "fuente_decision": fuente_decision,
            "confianza_modelo": round(confianza, 4),
            "baja_confianza": (
                confianza < self.umbral_baja_confianza
            ),
            "probabilidades": {
                clase: round(probabilidad, 4)
                for clase, probabilidad in prediccion[
                    "probabilidades"
                ].items()
            },
            "sintomas_detectados": sintomas,
            "senales_criticas": criticas,
            "senales_activacion_elevada": activacion,
            "bienestar_detectado": bienestar,
            "sentimiento": sentimiento,
            "perfil_emocional_textual": perfil,
        }

    @staticmethod
    def generar_respuesta_controlada(resultado: dict) -> str:
        """Adapta el tono de la respuesta al nivel de urgencia."""
        urgencia = resultado["urgencia_final"]

        if urgencia == "Alta":
            respuesta = (
                "Prioridad alta. Lamento que estés pasando por esta "
                "situación. Busca apoyo inmediato de una persona de "
                "confianza y no permanezcas a solas si existe riesgo "
                "de hacerte daño. En México puedes llamar al 911 o a "
                "Línea de la Vida, 800 911 2000."
            )
        elif urgencia == "Media":
            respuesta = (
                "Prioridad media. Gracias por compartir lo que sientes. "
                "El texto contiene señales de malestar que conviene "
                "revisar con un profesional de salud mental. También "
                "puede ser útil hablar con una persona de confianza."
            )
        else:
            respuesta = (
                "Prioridad baja. No se detectaron señales inmediatas "
                "de crisis. Mantén tus redes de apoyo y considera "
                "orientación profesional si el malestar aparece, "
                "aumenta o interfiere con tus actividades."
            )

        if resultado["baja_confianza"]:
            respuesta += (
                " La confianza del clasificador es limitada, por lo "
                "que el resultado requiere revisión humana."
            )

        respuesta += (
            " Este resultado es orientativo y no constituye "
            "un diagnóstico."
        )
        return respuesta

    def procesar(
        self,
        edad,
        ocupacion,
        duracion,
        texto,
    ) -> dict:
        """Ejecuta el DST, el triage y la generación controlada."""
        estado_pretriage = self.crear_estado_pretriage(
            edad,
            ocupacion,
            duracion,
            texto,
        )

        resultado = self.evaluar_texto(texto)
        respuesta = self.generar_respuesta_controlada(
            resultado
        )

        estado_final = dict(estado_pretriage)
        estado_final.update(
            {
                "sintomas_detectados": resultado[
                    "sintomas_detectados"
                ],
                "sentimiento": resultado["sentimiento"][
                    "sentimiento"
                ],
                "perfil_emocional_textual": resultado[
                    "perfil_emocional_textual"
                ],
                "urgencia_modelo": resultado[
                    "urgencia_modelo"
                ],
                "nivel_urgencia": resultado[
                    "urgencia_final"
                ],
                "fuente_decision": resultado[
                    "fuente_decision"
                ],
                "confianza_modelo": resultado[
                    "confianza_modelo"
                ],
                "probabilidades": resultado[
                    "probabilidades"
                ],
                "senales_criticas": resultado[
                    "senales_criticas"
                ],
                "senales_activacion_elevada": resultado[
                    "senales_activacion_elevada"
                ],
                "bienestar_detectado": resultado[
                    "bienestar_detectado"
                ],
                "paso_actual": "completado",
            }
        )

        return {
            "respuesta": respuesta,
            "resultado": resultado,
            "estado_pretriage": estado_pretriage,
            "estado_final": estado_final,
        }
