
import pandas as pd
import pytest

from src.data_loader import load_raw_data


def crear_fila(n_sensores=24, etiqueta="Move-Forward"):
    """Genera una observación artificial del robot."""
    sensores = ["0.5"] * n_sensores
    return ",".join(sensores + [etiqueta])


def test_load_valid_dataset(tmp_path):
    ruta = tmp_path / "valid.data"

    ruta.write_text(
        crear_fila() + "\n",
        encoding="utf-8",
    )

    df = load_raw_data(ruta)

    columnas_esperadas = [
        f"US{i}" for i in range(1, 25)
    ] + ["Class"]

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 25)
    assert list(df.columns) == columnas_esperadas
    assert df.index.equals(pd.RangeIndex(1))
    assert df.iloc[0, :24].tolist() == [0.5] * 24
    assert df.loc[0, "Class"] == "Move-Forward"


def test_load_missing_file(tmp_path):
    ruta = tmp_path / "missing.data"

    with pytest.raises(FileNotFoundError):
        load_raw_data(ruta)


@pytest.mark.parametrize("contenido", ["", "\n\n"])
def test_load_empty_dataset(tmp_path, contenido):
    ruta = tmp_path / "empty.data"
    ruta.write_text(contenido, encoding="utf-8")

    with pytest.raises(ValueError, match="vacío"):
        load_raw_data(ruta)


@pytest.mark.parametrize("n_sensores", [23, 25])
@pytest.mark.parametrize("posicion", [0, 1])
def test_load_invalid_column_count(
    tmp_path, n_sensores, posicion
):
    ruta = tmp_path / "invalid.data"

    filas = [crear_fila()]
    filas.insert(posicion, crear_fila(n_sensores))

    ruta.write_text(
        "\n".join(filas) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="25 columnas"):
        load_raw_data(ruta)


@pytest.mark.parametrize(
    "valor",
    ["error", "", "NaN", "inf", "-inf"],
)
def test_load_invalid_sensor_value(tmp_path, valor):
    """Rechaza mediciones inválidas de los sensores."""
    ruta = tmp_path / "invalid_sensor.data"

    sensores = ["0.5"] * 24
    sensores[0] = valor

    fila = ",".join(sensores + ["Move-Forward"])

    ruta.write_text(
        fila + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="US1"):
        load_raw_data(ruta)


@pytest.mark.parametrize("etiqueta", ["Stop", ""])
def test_load_invalid_class(tmp_path, etiqueta):
    """Rechaza etiquetas desconocidas o vacías."""
    ruta = tmp_path / "invalid_class.data"

    ruta.write_text(
        crear_fila(etiqueta=etiqueta) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Class"):
        load_raw_data(ruta)

@pytest.mark.parametrize("indice", [11, 23])
@pytest.mark.parametrize("valor", ["error", "NaN", "inf"])
def test_load_invalid_sensor_later_row(tmp_path, indice, valor):
    """Detecta mediciones inválidas en otros sensores."""
    ruta = tmp_path / "invalid_sensor_later.data"

    sensores = ["0.5"] * 24
    sensores[indice] = valor

    fila_invalida = ",".join(sensores + ["Move-Forward"])

    ruta.write_text(
        crear_fila() + "\n" + fila_invalida + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=rf"Observación 2, columna US{indice + 1}:",
    ):
        load_raw_data(ruta)


def test_load_all_valid_classes(tmp_path):
    """Comprueba la aceptación de las cuatro clases."""
    ruta = tmp_path / "valid_classes.data"

    clases = [
        "Move-Forward",
        "Slight-Right-Turn",
        "Sharp-Right-Turn",
        "Slight-Left-Turn",
    ]

    filas = [
        crear_fila(etiqueta=clase)
        for clase in clases
    ]

    ruta.write_text(
        "\n".join(filas) + "\n",
        encoding="utf-8",
    )

    df = load_raw_data(ruta)

    assert df.shape == (4, 25)
    assert df["Class"].tolist() == clases


def test_load_original_dataset():
    """Verifica que la validación conserve los datos originales."""
    from pathlib import Path

    raiz = Path(__file__).resolve().parents[1]
    ruta = raiz / "data/raw/sensor_readings_24.data"

    columnas = [
        f"US{i}" for i in range(1, 25)
    ] + ["Class"]

    original = pd.read_csv(
        ruta,
        header=None,
        names=columnas,
    )

    validado = load_raw_data(ruta)

    assert validado.shape == (5456, 25)

    pd.testing.assert_frame_equal(
        original,
        validado,
        check_exact=True,
    )


def test_load_malformed_csv(tmp_path):
    """Rechaza archivos con sintaxis CSV inválida."""

    ruta = tmp_path / "malformed.data"

    fila_valida = crear_fila()

    fila_invalida = '0.5,"0.8,1.2'

    ruta.write_text(
        fila_valida + "\n" + fila_invalida + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Formato CSV inválido en la línea 2",
    ):
        load_raw_data(ruta)
