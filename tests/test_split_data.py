
import pandas as pd
import pytest

from src.data_loader import split_data


def test_split_data():
    # Crear 40 observaciones artificiales.
    X = pd.DataFrame({
        "sensor": range(40)
    })

    # Cuatro clases, con 10 observaciones cada una.
    y = pd.Series(["A", "B", "C", "D"] * 10)

    # Ejecutar nuestra funcion original.
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Comprobar que la division sea 80/20.
    assert len(X_train) == 32
    assert len(X_test) == 8

    # Comprobar que los indices no se repitan.
    assert set(X_train.index).isdisjoint(X_test.index)

    # Comprobar que datos y etiquetas sigan alineados.
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)

    # Verificar la proporcion de clases en prueba.
    assert all(y_test.value_counts() == 2)


def test_split_misaligned_indices():
    """Rechaza índices desalineados entre X e y."""
    X = pd.DataFrame({"US1": range(20)})
    y = pd.Series(["A"] * 10 + ["B"] * 10)

    y = y.iloc[::-1]

    with pytest.raises(ValueError, match="índices"):
        split_data(X, y)


def test_split_duplicate_indices():
    """Rechaza identificadores de observación duplicados."""
    indices = [0, 0] + list(range(2, 20))

    X = pd.DataFrame(
        {"US1": range(20)},
        index=indices,
    )

    y = pd.Series(
        ["A"] * 10 + ["B"] * 10,
        index=indices,
    )

    with pytest.raises(ValueError, match="duplicados"):
        split_data(X, y)


def test_split_missing_labels():
    """Rechaza etiquetas faltantes."""
    X = pd.DataFrame({"US1": range(20)})
    y = pd.Series(["A"] * 10 + ["B"] * 9 + [None])

    with pytest.raises(ValueError, match="faltantes"):
        split_data(X, y)


def test_split_single_class():
    """Exige al menos dos clases para la clasificación."""
    X = pd.DataFrame({"US1": range(20)})
    y = pd.Series(["A"] * 20)

    with pytest.raises(ValueError, match="dos clases"):
        split_data(X, y)


def test_split_missing_class_in_subset():
    """Detecta clases ausentes después de la división."""
    X = pd.DataFrame({"US1": range(20)})
    y = pd.Series(["A"] * 18 + ["B"] * 2)

    with pytest.raises(ValueError, match="representadas"):
        split_data(X, y)


def test_split_reproducibility():
    """Comprueba reproducibilidad y correspondencia."""
    X = pd.DataFrame(
        {"US1": range(40)},
        index=range(100, 140),
    )

    y = pd.Series(
        ["A"] * 20 + ["B"] * 20,
        index=X.index,
    )

    primera = split_data(X, y)
    segunda = split_data(X, y)

    for resultado1, resultado2 in zip(primera, segunda):
        assert resultado1.equals(resultado2)

    X_train, X_test, y_train, y_test = primera

    pd.testing.assert_series_equal(
        y_train,
        y.loc[X_train.index],
    )

    pd.testing.assert_series_equal(
        y_test,
        y.loc[X_test.index],
    )


def test_split_different_lengths():
    """Rechaza cantidades diferentes de observaciones."""
    X = pd.DataFrame({"US1": range(20)})
    y = pd.Series(["A"] * 10 + ["B"] * 9)

    with pytest.raises(ValueError, match="misma cantidad"):
        split_data(X, y)


def test_split_empty_dataset():
    """Rechaza conjuntos de datos vacíos."""
    X = pd.DataFrame({"US1": []})
    y = pd.Series([], dtype=str)

    with pytest.raises(ValueError, match="dos clases"):
        split_data(X, y)


def test_split_single_sample_class():
    """Rechaza clases con una sola observación."""
    X = pd.DataFrame({"US1": range(20)})
    y = pd.Series(["A"] * 19 + ["B"])

    with pytest.raises(ValueError):
        split_data(X, y)


def test_split_insufficient_test_size():
    """Rechaza divisiones sin espacio para todas las clases."""
    X = pd.DataFrame({"US1": range(8)})
    y = pd.Series(["A", "A", "B", "B",
                   "C", "C", "D", "D"])

    with pytest.raises(ValueError):
        split_data(X, y)


def test_split_original_dataset():
    """Comprueba que se conserve la división original."""
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    from src.data_loader import load_raw_data, preprocess

    raiz = Path(__file__).resolve().parents[1]
    ruta = raiz / "data/raw/sensor_readings_24.data"

    df = load_raw_data(ruta)
    X, y = preprocess(df)

    original = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    validado = split_data(X, y)

    for esperado, obtenido in zip(original, validado):
        if isinstance(esperado, pd.DataFrame):
            pd.testing.assert_frame_equal(
                esperado, obtenido, check_exact=True
            )
        else:
            pd.testing.assert_series_equal(
                esperado, obtenido, check_exact=True
            )

    X_train, X_test, y_train, y_test = validado

    assert X_train.shape == (4364, 24)
    assert X_test.shape == (1092, 24)

    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_train.index) | set(X_test.index) == set(X.index)

    assert set(y_train.unique()) == set(y.unique())
    assert set(y_test.unique()) == set(y.unique())
