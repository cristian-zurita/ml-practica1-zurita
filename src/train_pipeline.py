

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from src.data_loader import (
    load_raw_data,
    preprocess,
    split_data,
)



def crear_pipeline():
    """Construye el pipeline de clasificación SVM."""
    return Pipeline([
        ("escalador", RobustScaler()),
        ("clasificador", SVC()),
    ])


def entrenar_pipeline(X_train, y_train):
    """
    Construye y entrena el pipeline utilizando
    exclusivamente los datos de entrenamiento.

    Returns:
        Pipeline entrenado.

    Raises:
        ValueError: Si los datos no son válidos para
            el entrenamiento.
    """
    modelo = crear_pipeline()
    modelo.fit(X_train, y_train)

    return modelo


def evaluar_pipeline(modelo, X_test, y_test):
    """
    Evalúa un modelo previamente entrenado sin reajustarlo.

    Returns:
        Tupla con accuracy y F1 macro.
    """
    predicciones = modelo.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predicciones,
    )

    f1_macro = f1_score(
        y_test,
        predicciones,
        average="macro",
    )

    return accuracy, f1_macro


def guardar_pipeline_verificado(
    modelo,
    ruta,
    X_verificacion,
    predicciones_esperadas,
):
    """
    Guarda y verifica un pipeline antes de reemplazar
    el archivo definitivo.

    Conserva el archivo anterior si se produce un error
    antes del reemplazo.

    Raises:
        OSError: Si falla una operación de almacenamiento.
        RuntimeError: Si las predicciones recuperadas
            no coinciden con las esperadas.
    """

    ruta = Path(ruta)

    # 1. Garantizar la existencia del directorio.
    ruta.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 2. Crear un directorio temporal en el mismo
    # sistema de archivos que el destino.
    with TemporaryDirectory(
        prefix=".pipeline-",
        dir=ruta.parent,
    ) as directorio_temporal:

        ruta_temporal = (
            Path(directorio_temporal) / ruta.name
        )

        # 3. Serializar el modelo.
        joblib.dump(modelo, ruta_temporal)

        # 4. Recuperar el modelo temporal.
        modelo_recuperado = joblib.load(
            ruta_temporal
        )

        # 5. Verificar las predicciones.
        predicciones_recuperadas = (
            modelo_recuperado.predict(X_verificacion)
        )

        if not np.array_equal(
            predicciones_esperadas,
            predicciones_recuperadas,
        ):
            raise RuntimeError(
                "Las predicciones del modelo "
                "recuperado no coinciden."
            )

        # 6. Reemplazar el archivo definitivo.
        os.replace(ruta_temporal, ruta)

    return ruta


def main():
    """Orquesta el flujo de entrenamiento y evaluación."""

    # 1. Localizar la carpeta principal del proyecto.
    raiz = Path(__file__).resolve().parents[1]

    # 2. Cargar los datos originales.
    ruta = raiz / "data/raw/sensor_readings_24.data"
    df = load_raw_data(ruta)

    # 3. Separar características y etiquetas.
    X, y = preprocess(df)

    # 4. Dividir entrenamiento y prueba.
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 5. Entrenar el pipeline.
    modelo = entrenar_pipeline(X_train, y_train)

    # 6. Evaluar el modelo.
    accuracy, f1_macro = evaluar_pipeline(
        modelo,
        X_test,
        y_test,
    )

    print("Accuracy:", round(accuracy, 4))
    print("F1 macro:", round(f1_macro, 4))

    # 7. Obtener predicciones para verificar persistencia.
    predicciones = modelo.predict(X_test)


    # 8. Guardar y verificar el pipeline.
    ruta_modelo = raiz / "models" / "svm_pipeline.joblib"

    guardar_pipeline_verificado(
        modelo,
        ruta_modelo,
        X_test,
        predicciones,
    )

    print("Modelo guardado:", ruta_modelo)
    print("Verificación: predicciones idénticas.")


if __name__ == "__main__":
    main()
