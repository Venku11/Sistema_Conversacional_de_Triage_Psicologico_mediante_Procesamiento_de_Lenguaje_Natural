"""Descarga y preparación del dataset RMHD."""

from pathlib import Path
import re

import pandas as pd
from tqdm.auto import tqdm

from .config import (
    CHUNK_SIZE,
    DATASET_SLUG,
    MAPA_URGENCIA_POR_SUBREDDIT,
    MAX_BRUTAS_POR_CLASE,
    MAX_MUESTRAS_POR_CLASE,
    MIN_CARACTERES,
    ORDEN_CLASES,
    SEED,
)
from .preprocesamiento import limpiar_y_normalizar


def obtener_dataset(ruta_manual: str | Path | None = None) -> tuple[Path, list[Path]]:
    """Obtiene la ruta del dataset desde una carpeta local o Kaggle."""
    if ruta_manual:
        ruta = Path(ruta_manual).expanduser().resolve()
    else:
        import kagglehub
        ruta = Path(kagglehub.dataset_download(DATASET_SLUG))

    archivos_csv = list(ruta.rglob("*.csv")) if ruta.exists() else []
    if not archivos_csv:
        raise FileNotFoundError(
            "No se encontraron archivos CSV. Revisa la ruta manual "
            "o la descarga de Kaggle."
        )
    return ruta, archivos_csv


def normalizar_nombre(nombre: object) -> str:
    """Normaliza nombres de columnas para compararlos."""
    return re.sub(r"[^a-z0-9]+", "", str(nombre).lower())


def leer_encabezado(ruta: Path) -> tuple[list[str], str]:
    """Lee el encabezado probando codificaciones comunes."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            columnas = pd.read_csv(
                ruta,
                nrows=0,
                encoding=encoding,
                encoding_errors="ignore",
            ).columns.tolist()
            return columnas, encoding
        except Exception:
            continue
    raise ValueError(f"No se pudo leer el encabezado de {ruta}")


def buscar_columna(columnas: list[str], candidatas: list[str]) -> str | None:
    """Busca la primera columna compatible con una lista de nombres."""
    mapa = {normalizar_nombre(columna): columna for columna in columnas}
    for candidata in candidatas:
        if candidata in mapa:
            return mapa[candidata]
    return None


def detectar_columnas(ruta: Path) -> dict:
    """Detecta las columnas de texto, título y subreddit."""
    columnas, encoding = leer_encabezado(ruta)
    return {
        "texto": buscar_columna(
            columnas,
            ["selftext", "body", "text", "post", "content", "comment"],
        ),
        "titulo": buscar_columna(columnas, ["title", "posttitle"]),
        "subreddit": buscar_columna(columnas, ["subreddit", "community"]),
        "encoding": encoding,
    }


def construir_texto(
    df: pd.DataFrame,
    columna_texto: str | None,
    columna_titulo: str | None,
) -> pd.Series:
    """Combina título y cuerpo del mensaje."""
    cuerpo = (
        df[columna_texto].fillna("").astype(str)
        if columna_texto
        else pd.Series("", index=df.index)
    )
    titulo = (
        df[columna_titulo].fillna("").astype(str)
        if columna_titulo
        else pd.Series("", index=df.index)
    )
    return (
        (titulo + " " + cuerpo)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def preparar_dataset(
    ruta_manual: str | Path | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Construye una muestra balanceada sin cargar todo el corpus en memoria."""
    _, archivos_csv = obtener_dataset(ruta_manual)

    acumulados = {clase: [] for clase in ORDEN_CLASES}
    conteos_brutos = {clase: 0 for clase in ORDEN_CLASES}
    archivos_omitidos: list[tuple[str, str]] = []
    lectura_terminada = False

    for ruta in tqdm(archivos_csv, desc="Leyendo archivos RMHD"):
        try:
            info = detectar_columnas(ruta)
            if not info["subreddit"] or (
                not info["texto"] and not info["titulo"]
            ):
                continue

            columnas = list(
                {
                    columna
                    for columna in [
                        info["texto"],
                        info["titulo"],
                        info["subreddit"],
                    ]
                    if columna
                }
            )

            lector = pd.read_csv(
                ruta,
                usecols=columnas,
                chunksize=CHUNK_SIZE,
                encoding=info["encoding"],
                encoding_errors="ignore",
                on_bad_lines="skip",
            )

            for chunk in lector:
                subreddit = (
                    chunk[info["subreddit"]]
                    .fillna("")
                    .astype(str)
                    .str.lower()
                    .str.replace(r"[^a-z]", "", regex=True)
                )

                mascara = subreddit.isin(MAPA_URGENCIA_POR_SUBREDDIT)
                if not mascara.any():
                    continue

                chunk = chunk.loc[mascara].copy()
                subreddit = subreddit.loc[chunk.index]
                texto = construir_texto(
                    chunk,
                    info["texto"],
                    info["titulo"],
                )

                temporal = pd.DataFrame(
                    {
                        "texto": texto,
                        "subreddit": subreddit,
                        "urgencia": subreddit.map(
                            MAPA_URGENCIA_POR_SUBREDDIT
                        ),
                    }
                )
                temporal = temporal[
                    temporal["texto"].str.len() >= MIN_CARACTERES
                ]

                for clase in ORDEN_CLASES:
                    faltan = (
                        MAX_BRUTAS_POR_CLASE - conteos_brutos[clase]
                    )
                    if faltan <= 0:
                        continue

                    grupo = temporal[temporal["urgencia"] == clase]
                    if grupo.empty:
                        continue

                    if len(grupo) > faltan:
                        grupo = grupo.sample(
                            n=faltan,
                            random_state=SEED + conteos_brutos[clase],
                        )

                    acumulados[clase].append(grupo)
                    conteos_brutos[clase] += len(grupo)

                if all(
                    conteos_brutos[clase] >= MAX_BRUTAS_POR_CLASE
                    for clase in ORDEN_CLASES
                ):
                    lectura_terminada = True
                    break

            if lectura_terminada:
                break

        except Exception as error:
            archivos_omitidos.append(
                (str(ruta), str(error)[:120])
            )

    partes = [
        parte
        for lista_partes in acumulados.values()
        for parte in lista_partes
    ]
    if not partes:
        raise RuntimeError(
            "No se localizaron textos utilizables. "
            "Revisa la estructura del dataset."
        )

    df_corpus = pd.concat(partes, ignore_index=True)
    df_corpus["texto_limpio"] = [
        limpiar_y_normalizar(texto)
        for texto in tqdm(
            df_corpus["texto"],
            desc="Normalizando textos",
        )
    ]
    df_corpus = df_corpus[
        df_corpus["texto_limpio"].str.len() >= MIN_CARACTERES
    ].drop_duplicates("texto_limpio")

    muestras_balanceadas = []
    for _, grupo in df_corpus.groupby("urgencia"):
        n = min(MAX_MUESTRAS_POR_CLASE, len(grupo))
        muestras_balanceadas.append(
            grupo.sample(n=n, random_state=SEED)
        )

    df_modelo = (
        pd.concat(muestras_balanceadas, ignore_index=True)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )

    clases_faltantes = set(ORDEN_CLASES) - set(
        df_modelo["urgencia"].unique()
    )
    if clases_faltantes:
        raise RuntimeError(
            "Faltan clases en el dataset preparado: "
            + ", ".join(sorted(clases_faltantes))
        )

    return df_modelo, archivos_omitidos
