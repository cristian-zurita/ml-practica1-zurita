"""
Módulo de carga y preprocesamiento del dataset
Wall-Following Robot Navigation.

Este script prepara los datos que posteriormente serán utilizados para
entrenar y evaluar los modelos de Machine Learning de la práctica.

Flujo general:
1. Carga el archivo original `sensor_readings_24.data`.
2. Asigna nombres a las 24 variables correspondientes a los sensores
   ultrasónicos (`US1` a `US24`) y a la variable objetivo `Class`.
3. Separa las variables de entrada X de la variable objetivo y.
4. Divide el dataset en conjuntos de entrenamiento y prueba utilizando
   una proporción 80/20.
5. Utiliza una división estratificada para conservar aproximadamente
   la misma proporción de clases en train y test.
6. Aplica RobustScaler a las variables numéricas.
7. El escalador se ajusta exclusivamente con los datos de entrenamiento
   para evitar fuga de información (data leakage).
8. Los datos de prueba se transforman utilizando únicamente los parámetros
   aprendidos a partir del conjunto de entrenamiento.
9. Reconstruye los datos procesados junto con la variable objetivo.
10. Añade una columna `split` para identificar si cada observación pertenece
    al conjunto `train` o `test`.
11. Guarda el resultado final en:
    `data/processed/dataset.parquet`.

Entradas:
- `data/raw/sensor_readings_24.data`

Salidas:
- `data/processed/dataset.parquet`

Funciones principales:
- load_raw_data(path): carga el dataset original.
- preprocess(df): separa las variables de entrada X y la variable objetivo y.
- split_data(X, y): realiza la división estratificada 80/20.

Nota sobre fuga de datos:
El escalado se realiza después de dividir el dataset. RobustScaler aprende
la mediana y el rango intercuartílico únicamente de X_train. Posteriormente,
estos mismos parámetros se utilizan para transformar X_test sin volver a
ajustar el escalador.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


# Nombres de las 24 variables de entrada.
SENSOR_COLUMNS = [f"US{i}" for i in range(1, 25)]

# 24 sensores + variable objetivo.
COLUMNS = SENSOR_COLUMNS + ["Class"]

# Clases permitidas por el dataset original.
VALID_CLASSES = frozenset({
    "Move-Forward",
    "Slight-Right-Turn",
    "Sharp-Right-Turn",
    "Slight-Left-Turn",
})



def load_raw_data(path):
    """
    Carga el dataset y valida su estructura y contenido.

    Cada observación debe contener 24 mediciones
    numéricas finitas y una etiqueta de clasificación
    perteneciente al dominio permitido.

    Raises:
        FileNotFoundError: Si el archivo no existe.
        ValueError: Si el dataset está vacío o contiene
            datos estructural, numérica o semánticamente
            inválidos.
    """
    columnas_esperadas = len(COLUMNS)
    observaciones = 0

    # 1. Validación estructural.
    with open(path, "r", encoding="utf-8", newline="") as archivo:

        for numero_linea, linea in enumerate(archivo, start=1):

            if not linea.strip():
                continue

            try:
                fila = next(csv.reader([linea], strict=True))
            except csv.Error as error:
                raise ValueError(
                    f"Formato CSV inválido en la línea {numero_linea}."
                ) from error

            if len(fila) != columnas_esperadas:
                raise ValueError(
                    f"Línea {numero_linea}: se esperaban "
                    f"{columnas_esperadas} columnas, "
                    f"pero se encontraron {len(fila)}."
                )

            observaciones += 1

        if observaciones == 0:
            raise ValueError("El dataset está vacío.")

        archivo.seek(0)

        df = pd.read_csv(
            archivo,
            header=None,
            names=COLUMNS,
        )

    # 2. Validación numérica.
    for columna in SENSOR_COLUMNS:

        valores = pd.to_numeric(
            df[columna],
            errors="coerce",
        )

        invalidos = ~np.isfinite(
            valores.to_numpy(
                dtype=float,
                na_value=np.nan,
            )
        )

        if invalidos.any():
            posicion = int(np.flatnonzero(invalidos)[0])

            raise ValueError(
                f"Observación {posicion + 1}, "
                f"columna {columna}: "
                "se requiere un valor numérico finito."
            )

        df[columna] = valores

    # 3. Validación semántica.
    clases_invalidas = ~df["Class"].isin(VALID_CLASSES)

    if clases_invalidas.any():
        posicion = int(
            np.flatnonzero(clases_invalidas.to_numpy())[0]
        )

        raise ValueError(
            f"Observación {posicion + 1}, "
            f"columna Class: etiqueta inválida "
            f"{df['Class'].iloc[posicion]!r}."
        )

    return df




def preprocess(df):
    """
    Separa las variables de entrada X y la variable objetivo y.

    El escalado todavía no se realiza aquí porque primero debemos
    separar entrenamiento y prueba para evitar fuga de datos.
    """
    X = df[SENSOR_COLUMNS].copy()
    y = df["Class"].copy()

    return X, y



def split_data(X, y):
    """
    Divide los datos en entrenamiento y prueba mediante
    una separación estratificada 80/20 y reproducible.

    Parameters:
        X: DataFrame con las variables de entrada.
        y: Series con las etiquetas de clasificación.

    Raises:
        ValueError: Si las entradas o la distribución
            de clases no permiten una división válida.
    """

    # 1. Validación de correspondencia.
    if len(X) != len(y):
        raise ValueError(
            "X e y deben tener la misma cantidad de observaciones."
        )

    if not X.index.equals(y.index):
        raise ValueError(
            "Los índices de X e y deben coincidir en contenido y orden."
        )

    if not X.index.is_unique or not y.index.is_unique:
        raise ValueError(
            "X e y no deben contener índices duplicados."
        )

    # 2. Validación de etiquetas.
    if y.isna().any():
        raise ValueError(
            "La variable objetivo contiene etiquetas faltantes."
        )

    clases_originales = set(y.unique())

    if len(clases_originales) < 2:
        raise ValueError(
            "Se requieren al menos dos clases para la clasificación."
        )

    # 3. División estratificada y reproducible.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 4. Validación de la representación de clases.
    clases_train = set(y_train.unique())
    clases_test = set(y_test.unique())

    if (
        clases_train != clases_originales
        or clases_test != clases_originales
    ):
        raise ValueError(
            "Todas las clases deben estar representadas "
            "en entrenamiento y prueba."
        )

    return X_train, X_test, y_train, y_test



def main():
    """
    Ejecuta el flujo completo de preprocesamiento.
    """

    # Obtener automáticamente la raíz del proyecto.
    project_root = Path(__file__).resolve().parents[1]

    raw_path = (
        project_root
        / "data"
        / "raw"
        / "sensor_readings_24.data"
    )

    processed_path = (
        project_root
        / "data"
        / "processed"
        / "dataset.parquet"
    )

    # 1. Cargar dataset.
    df = load_raw_data(raw_path)

    # 2. Separar variables de entrada y objetivo.
    X, y = preprocess(df)

    # 3. Dividir ANTES de escalar.
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 4. Crear el escalador.
    scaler = RobustScaler()

    # El scaler aprende SOLO de entrenamiento.
    X_train_scaled = scaler.fit_transform(X_train)

    # Test usa los parámetros aprendidos en train.
    X_test_scaled = scaler.transform(X_test)

    # Convertir los arrays nuevamente a DataFrame.
    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=SENSOR_COLUMNS,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=SENSOR_COLUMNS,
        index=X_test.index
    )

    # Recuperar variable objetivo.
    train_processed = X_train_scaled.copy()
    train_processed["Class"] = y_train

    test_processed = X_test_scaled.copy()
    test_processed["Class"] = y_test

    # Identificar el subconjunto al que pertenece cada observación.
    train_processed["split"] = "train"
    test_processed["split"] = "test"

    # Unir para guardar un solo archivo procesado.
    processed_df = pd.concat(
        [train_processed, test_processed],
        ignore_index=True
    )

    # Guardar en formato Parquet.
    processed_df.to_parquet(
        processed_path,
        index=False
    )

    # Verificaciones.
    print("Dataset original:", df.shape)
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\nDistribución de clases en TRAIN:")
    print(y_train.value_counts(normalize=True).round(4))

    print("\nDistribución de clases en TEST:")
    print(y_test.value_counts(normalize=True).round(4))

    print("\nScaler ajustado únicamente con X_train.")
    print("Archivo generado:")
    print(processed_path)


if __name__ == "__main__":
    main()