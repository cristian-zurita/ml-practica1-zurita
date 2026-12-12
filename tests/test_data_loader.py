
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
