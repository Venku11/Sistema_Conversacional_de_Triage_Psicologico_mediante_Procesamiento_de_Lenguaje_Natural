# PsyTriage IA

Prototipo académico de triage psicológico para el proyecto final de Tecnologías de Lenguaje Natural.

## Enlace al video: https://www.youtube.com/watch?v=ULDuVuzDdsQ

## Estructura

```text
PsyTriage_IA_Modular/
├── app.py
├── entrenar.py
├── requirements.txt
├── notebooks/
│   └── PsyTriage_IA_Modular.ipynb
├── psytriage/
│   ├── config.py
│   ├── datos.py
│   ├── preprocesamiento.py
│   ├── modelo.py
│   ├── evaluacion.py
│   ├── triage.py
│   ├── persistencia.py
│   ├── pruebas.py
│   └── interfaz.py
└── artefactos/
```

## Responsabilidad de cada módulo

- `config.py`: parámetros, rutas y etiquetas.
- `datos.py`: descarga y preparación de RMHD.
- `preprocesamiento.py`: limpieza, síntomas, señales y sentimiento.
- `modelo.py`: embeddings, SVM y predicción.
- `evaluacion.py`: métricas, matriz de confusión y errores.
- `triage.py`: sistema híbrido, DST y generación controlada.
- `persistencia.py`: guardado y carga del modelo.
- `pruebas.py`: casos funcionales para la demostración.
- `interfaz.py`: aplicación web con Gradio.

## Ejecución

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Entrena y genera el único artefacto del modelo:

```bash
python entrenar.py
```

Después inicia la interfaz:

```bash
python app.py
```

El modelo se guarda en:

```text
artefactos/psytriage_modelo.joblib
```

También puede ejecutarse el notebook ubicado en `notebooks/`.

## Alcance

Las etiquetas de urgencia se derivan del subreddit de origen y no son anotaciones clínicas. El sistema es únicamente un prototipo académico, no realiza diagnósticos y requiere revisión humana.
