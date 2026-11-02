
import pandas as pd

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
