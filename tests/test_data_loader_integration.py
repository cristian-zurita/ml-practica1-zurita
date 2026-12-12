
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src import data_loader


def test_main_data_loader(tmp_path, monkeypatch):
    """Verifica la integración del preprocesamiento."""

    # 1. Preparar un proyecto temporal.
    raw_path = (
        tmp_path / "data" / "raw"
        / "sensor_readings_24.data"
    )

    raw_path.parent.mkdir(parents=True)

    # 2. Generar 40 observaciones con 24 sensores.
    rng = np.random.default_rng(42)

    X = rng.uniform(0.1, 5.0, size=(40, 24))

    clases = sorted(data_loader.VALID_CLASSES)
    y = np.repeat(clases, 10)

    df = pd.DataFrame(
        X,
        columns=data_loader.SENSOR_COLUMNS,
    )

    df["Class"] = y

    df.to_csv(
        raw_path,
        header=False,
        index=False,
    )

    # 3. Redirigir la raíz del proyecto.
    monkeypatch.setattr(
        data_loader,
        "__file__",
        str(tmp_path / "src" / "data_loader.py"),
    )

    # 4. Interceptar la exportación Parquet.
    resultado = {}

    def capturar_parquet(self, path, index):
        resultado["df"] = self.copy()
        resultado["ruta"] = Path(path)
        resultado["index"] = index

    monkeypatch.setattr(
        pd.DataFrame,
        "to_parquet",
        capturar_parquet,
    )

    # 5. Ejecutar el flujo de producción.
    data_loader.main()

    procesado = resultado["df"]

    # 6. Verificar estructura y distribución.
    assert procesado.shape == (40, 26)

    assert list(procesado.columns) == (
        data_loader.COLUMNS + ["split"]
    )

    assert procesado["split"].value_counts().to_dict() == {
        "train": 32,
        "test": 8,
    }

    assert not procesado.isna().any().any()

    # 7. Construir una referencia independiente.
    original = pd.read_csv(
        raw_path,
        header=None,
        names=data_loader.COLUMNS,
    )

    X = original[data_loader.SENSOR_COLUMNS]
    y = original["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    scaler = RobustScaler()
    scaler.fit(X_train)

    # 8. Verificar sensores y etiquetas.
    train = procesado[procesado["split"] == "train"]
    test = procesado[procesado["split"] == "test"]

    np.testing.assert_allclose(
        train[data_loader.SENSOR_COLUMNS].to_numpy(),
        scaler.transform(X_train),
    )

    np.testing.assert_allclose(
        test[data_loader.SENSOR_COLUMNS].to_numpy(),
        scaler.transform(X_test),
    )

    np.testing.assert_array_equal(
        train["Class"].to_numpy(),
        y_train.to_numpy(),
    )

    np.testing.assert_array_equal(
        test["Class"].to_numpy(),
        y_test.to_numpy(),
    )

    # 9. Verificar los parámetros de exportación.
    assert resultado["ruta"] == (
        tmp_path / "data" / "processed"
        / "dataset.parquet"
    )

    assert resultado["index"] is False
