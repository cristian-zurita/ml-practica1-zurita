from pathlib import Path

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


def main():
    # 1. Localizar la carpeta principal del proyecto.
    raiz = Path(__file__).resolve().parents[1]

    # 2. Cargar los datos originales (sin escalar).
    ruta = raiz / "data/raw/sensor_readings_24.data"
    df = load_raw_data(ruta)

    # 3. Separar características y etiquetas.
    X, y = preprocess(df)

    # 4. Dividir entrenamiento y prueba.
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 5. Construir nuestro pipeline.
    modelo = crear_pipeline()

    # 6. Entrenar el pipeline completo.
    modelo.fit(X_train, y_train)

    # 7. Evaluar utilizando datos de prueba.
    predicciones = modelo.predict(X_test)

    accuracy = accuracy_score(y_test, predicciones)
    f1_macro = f1_score(
        y_test,
        predicciones,
        average="macro",
    )

    print("Accuracy:", round(accuracy, 4))
    print("F1 macro:", round(f1_macro, 4))

    # Guardar el pipeline entrenado.
    ruta_modelo = raiz / "models" / "svm_pipeline.joblib"
    joblib.dump(modelo, ruta_modelo)

    # Recuperar el pipeline desde el archivo.
    modelo_recuperado = joblib.load(ruta_modelo)

    # Comprobar que las predicciones no cambian.
    predicciones_recuperadas = modelo_recuperado.predict(X_test)

    if not np.array_equal(predicciones, predicciones_recuperadas):
        raise RuntimeError("Las predicciones no coinciden.")

    print("Modelo guardado:", ruta_modelo)
    print("Verificación: predicciones idénticas.")


if __name__ == "__main__":
    main()
