
import joblib
import numpy as np
import pandas as pd

from src import train_pipeline


def test_main_pipeline(tmp_path, monkeypatch, capsys):
    """
    Comprueba la integración del pipeline completo:
    carga, división, entrenamiento, evaluación
    y persistencia del modelo.
    """

    # 1. Preparar la estructura temporal del proyecto.
    ruta_dataset = (
        tmp_path / "data/raw/sensor_readings_24.data"
    )

    ruta_dataset.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 2. Generar un dataset sintético de 40 observaciones.
    filas = []

    for valor, etiqueta in [
        (0.5, "Move-Forward"),
        (2.0, "Sharp-Right-Turn"),
    ]:
        for _ in range(20):
            sensores = [str(valor)] * 24
            fila = ",".join(sensores + [etiqueta])
            filas.append(fila)

    ruta_dataset.write_text(
        "\n".join(filas) + "\n",
        encoding="utf-8",
    )

    # 3. Redirigir la raíz del proyecto al entorno temporal.
    monkeypatch.setattr(
        train_pipeline,
        "__file__",
        str(tmp_path / "src/train_pipeline.py"),
    )

    # 4. Ejecutar el pipeline completo.
    train_pipeline.main()

    # 5. Verificar los mensajes de salida.
    salida = capsys.readouterr().out

    assert "Accuracy: 1.0" in salida
    assert "F1 macro: 1.0" in salida
    assert "Modelo guardado:" in salida
    assert "predicciones idénticas" in salida

    # 6. Verificar la existencia del modelo.
    ruta_modelo = (
        tmp_path / "models/svm_pipeline.joblib"
    )

    assert ruta_modelo.is_file()
    assert ruta_modelo.stat().st_size > 0

    # 7. Recuperar el modelo generado.
    modelo = joblib.load(ruta_modelo)

    assert modelo.n_features_in_ == 24

    # 8. Comprobar su capacidad de predicción.
    X_verificacion = pd.DataFrame(
        [[0.5] * 24, [2.0] * 24],
        columns=[f"US{i}" for i in range(1, 25)],
    )

    predicciones = modelo.predict(X_verificacion)

    np.testing.assert_array_equal(
        predicciones,
        ["Move-Forward", "Sharp-Right-Turn"],
    )
