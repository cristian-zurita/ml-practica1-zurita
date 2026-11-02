
import joblib
import numpy as np

from src.train_pipeline import crear_pipeline


def test_persistencia_pipeline(tmp_path):
    # 1. Generar 20 observaciones con 24 sensores.
    rng = np.random.default_rng(42)
    X = rng.normal(size=(20, 24))

    # 2. Crear dos clases de entrenamiento.
    y = np.array([0] * 10 + [1] * 10)

    # 3. Construir y entrenar el Pipeline.
    modelo = crear_pipeline()
    modelo.fit(X, y)

    # 4. Obtener predicciones originales.
    predicciones_originales = modelo.predict(X[:5])

    # 5. Guardar el modelo en una carpeta temporal.
    ruta = tmp_path / "svm_pipeline.joblib"
    joblib.dump(modelo, ruta)

    # 6. Recuperar el modelo guardado.
    modelo_recuperado = joblib.load(ruta)

    # 7. Comprobar que las predicciones sean idénticas.
    predicciones_recuperadas = modelo_recuperado.predict(X[:5])

    np.testing.assert_array_equal(
        predicciones_originales,
        predicciones_recuperadas,
    )

    # 8. Comprobar la estructura del Pipeline.
    assert modelo_recuperado.n_features_in_ == 24

    assert list(modelo_recuperado.named_steps) == [
        "escalador",
        "clasificador",
    ]
