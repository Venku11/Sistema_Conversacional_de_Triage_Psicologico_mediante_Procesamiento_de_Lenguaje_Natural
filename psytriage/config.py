"""Configuración central del proyecto."""

from pathlib import Path
import os

SEED = 42

# Límites para mantener el entrenamiento viable en Google Colab.
MAX_MUESTRAS_POR_CLASE = 4000
MAX_BRUTAS_POR_CLASE = MAX_MUESTRAS_POR_CLASE * 3
MAX_CARACTERES = 1200
MIN_CARACTERES = 20
CHUNK_SIZE = 30000
BATCH_EMBEDDINGS = 64
TEST_SIZE = 0.20

DATASET_SLUG = "entenam/reddit-mental-health-dataset"
NOMBRE_EMBEDDING = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

ORDEN_CLASES = ["Baja", "Media", "Alta"]

# Etiquetas operativas derivadas del subreddit.
# No representan diagnósticos ni anotaciones clínicas.
MAPA_URGENCIA_POR_SUBREDDIT = {
    "suicidewatch": "Alta",
    "anxiety": "Media",
    "depression": "Media",
    "lonely": "Media",
    "mentalhealth": "Baja",
}

UMBRAL_BAJA_CONFIANZA = 0.45
VERSION_SISTEMA = "PsyTriage-ES-2.1"

PROYECTO_DIR = Path(__file__).resolve().parents[1]
RUTA_ARTEFACTOS = PROYECTO_DIR / "artefactos"
RUTA_MODELO = RUTA_ARTEFACTOS / "psytriage_modelo.joblib"

EN_COLAB = bool(os.environ.get("COLAB_RELEASE_TAG"))
