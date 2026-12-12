
from pathlib import Path

import joblib
import numpy as np
import pytest

from src import train_pipeline


@pytest.fixture
def modelo_entrenado():
    """Genera un modelo pequeño para las pruebas."""
    X = np.arange(
        240, dtype=float
    ).reshape(10, 24)

    y = np.array([0] * 5 + [1] * 5)

    modelo = train_pipeline.entrenar_pipeline(X, y)

    predicciones = modelo.predict(X)

    return modelo, X, predicciones


def test_guardar_pipeline_crea_directorio(
    tmp_path, modelo_entrenado
):
    """Guarda el modelo aunque el directorio no exista."""
    modelo, X, predicciones = modelo_entrenado

    ruta = tmp_path / "models" / "svm_pipeline.joblib"

    train_pipeline.guardar_pipeline_verificado(
        modelo, ruta, X, predicciones
    )

    assert ruta.is_file()

    recuperado = joblib.load(ruta)

    np.testing.assert_array_equal(
        predicciones,
        recuperado.predict(X),
    )

    assert list(ruta.parent.iterdir()) == [ruta]


def test_guardar_pipeline_reemplaza_archivo(
    tmp_path, modelo_entrenado
):
    """Reemplaza el archivo anterior si todo es correcto."""
    modelo, X, predicciones = modelo_entrenado

    ruta = tmp_path / "svm_pipeline.joblib"
    ruta.write_bytes(b"archivo anterior")

    train_pipeline.guardar_pipeline_verificado(
        modelo, ruta, X, predicciones
    )

    recuperado = joblib.load(ruta)

    np.testing.assert_array_equal(
        predicciones,
        recuperado.predict(X),
    )

    assert list(tmp_path.iterdir()) == [ruta]


def test_guardar_pipeline_error_escritura(
    tmp_path, modelo_entrenado, monkeypatch
):
    """Conserva el archivo anterior si falla la escritura."""
    modelo, X, predicciones = modelo_entrenado

    ruta = tmp_path / "svm_pipeline.joblib"

    contenido_original = b"archivo anterior"
    ruta.write_bytes(contenido_original)

    def escritura_fallida(objeto, destino, **kwargs):
        Path(destino).write_bytes(b"escritura parcial")
        raise OSError("Error simulado de escritura")

    monkeypatch.setattr(
        train_pipeline.joblib,
        "dump",
        escritura_fallida,
    )

    with pytest.raises(OSError):
        train_pipeline.guardar_pipeline_verificado(
            modelo, ruta, X, predicciones
        )

    assert ruta.read_bytes() == contenido_original

    assert list(tmp_path.iterdir()) == [ruta]


def test_guardar_pipeline_predicciones_distintas(
    tmp_path, modelo_entrenado, monkeypatch
):
    """Rechaza un modelo recuperado con resultados diferentes."""
    modelo, X, predicciones = modelo_entrenado

    ruta = tmp_path / "svm_pipeline.joblib"

    contenido_original = b"archivo anterior"
    ruta.write_bytes(contenido_original)

    class ModeloAlterado:

        def predict(self, X):
            return np.full(len(X), -1)

    monkeypatch.setattr(
        train_pipeline.joblib,
        "load",
        lambda ruta: ModeloAlterado(),
    )

    with pytest.raises(RuntimeError, match="predicciones"):
        train_pipeline.guardar_pipeline_verificado(
            modelo, ruta, X, predicciones
        )

    assert ruta.read_bytes() == contenido_original

    assert list(tmp_path.iterdir()) == [ruta]


def test_guardar_pipeline_error_lectura(
    tmp_path, modelo_entrenado, monkeypatch
):
    """Conserva el modelo anterior si falla la lectura."""
    modelo, X, predicciones = modelo_entrenado

    ruta = tmp_path / "svm_pipeline.joblib"

    contenido_original = b"archivo anterior"
    ruta.write_bytes(contenido_original)

    def lectura_fallida(*args, **kwargs):
        raise OSError("Error simulado de lectura")

    monkeypatch.setattr(
        train_pipeline.joblib,
        "load",
        lectura_fallida,
    )

    with pytest.raises(OSError, match="lectura"):
        train_pipeline.guardar_pipeline_verificado(
            modelo, ruta, X, predicciones
        )

    assert ruta.read_bytes() == contenido_original
    assert list(tmp_path.iterdir()) == [ruta]


def test_guardar_pipeline_error_reemplazo(
    tmp_path, modelo_entrenado, monkeypatch
):
    """Conserva el modelo anterior si falla el reemplazo."""
    modelo, X, predicciones = modelo_entrenado

    ruta = tmp_path / "svm_pipeline.joblib"

    contenido_original = b"archivo anterior"
    ruta.write_bytes(contenido_original)

    def reemplazo_fallido(*args, **kwargs):
        raise OSError("Error simulado de reemplazo")

    monkeypatch.setattr(
        train_pipeline.os,
        "replace",
        reemplazo_fallido,
    )

    with pytest.raises(OSError, match="reemplazo"):
        train_pipeline.guardar_pipeline_verificado(
            modelo, ruta, X, predicciones
        )

    assert ruta.read_bytes() == contenido_original
    assert list(tmp_path.iterdir()) == [ruta]
