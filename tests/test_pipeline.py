
import joblib
import numpy as np
import pytest

from src import train_pipeline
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


def test_entrenar_pipeline():
    """Comprueba el entrenamiento y el ajuste del escalador."""
    X_train = np.arange(
        240, dtype=float
    ).reshape(10, 24)

    y_train = np.array([0] * 5 + [1] * 5)

    modelo = train_pipeline.entrenar_pipeline(
        X_train, y_train
    )

    escalador = modelo.named_steps["escalador"]

    mediana_esperada = np.median(X_train, axis=0)

    iqr_esperado = (
        np.percentile(X_train, 75, axis=0)
        - np.percentile(X_train, 25, axis=0)
    )

    np.testing.assert_allclose(
        escalador.center_,
        mediana_esperada,
    )

    np.testing.assert_allclose(
        escalador.scale_,
        iqr_esperado,
    )

    assert modelo.n_features_in_ == 24
    assert modelo.predict(X_train).shape == (10,)


def test_evaluar_pipeline_no_reajusta():
    """Comprueba que evaluar no modifique el escalador."""
    X_train = np.arange(
        240, dtype=float
    ).reshape(10, 24)

    y_train = np.array([0] * 5 + [1] * 5)

    modelo = train_pipeline.entrenar_pipeline(
        X_train, y_train
    )

    escalador = modelo.named_steps["escalador"]

    centro_original = escalador.center_.copy()
    escala_original = escalador.scale_.copy()

    X_test = X_train[:4] + 10000
    y_test = np.array([0, 0, 1, 1])

    accuracy, f1_macro = train_pipeline.evaluar_pipeline(
        modelo, X_test, y_test
    )

    np.testing.assert_array_equal(
        escalador.center_,
        centro_original,
    )

    np.testing.assert_array_equal(
        escalador.scale_,
        escala_original,
    )

    assert 0 <= accuracy <= 1
    assert 0 <= f1_macro <= 1


def test_evaluar_pipeline_metricas():
    """Verifica las métricas con predicciones conocidas."""

    class ModeloFijo:
        def predict(self, X):
            return np.array([0, 0, 0, 1])

    X_test = np.zeros((4, 24))
    y_test = np.array([0, 0, 1, 1])

    accuracy, f1_macro = train_pipeline.evaluar_pipeline(
        ModeloFijo(), X_test, y_test
    )

    assert accuracy == pytest.approx(0.75)
    assert f1_macro == pytest.approx(11 / 15)


@pytest.mark.parametrize(
    "caso",
    ["una_clase", "nan", "infinito", "longitudes"],
)
def test_entrenar_pipeline_datos_invalidos(caso):
    """Comprueba el rechazo de entradas inválidas."""
    X = np.arange(
        240, dtype=float
    ).reshape(10, 24)

    y = np.array([0] * 5 + [1] * 5)

    if caso == "una_clase":
        y = np.zeros(10, dtype=int)

    elif caso == "nan":
        X[0, 0] = np.nan

    elif caso == "infinito":
        X[0, 0] = np.inf

    elif caso == "longitudes":
        y = y[:-1]

    with pytest.raises(ValueError):
        train_pipeline.entrenar_pipeline(X, y)
