
# Reproducibilidad del Pipeline de Machine Learning

## Información del experimento

- Autor: Cristian Zurita.
- Fecha: 11 de diciembre de 2026.
- Checkpoint: CP-05.
- Rama: feat/reproducible-pipeline.
- Commit base: ae94472.
- Sistema operativo: CachyOS Linux x86_64.
- Versión de Python: 3.14.10.

## 1. Objetivo

Evaluar la capacidad de reconstruir el entorno de ejecución
del Pipeline SVM mediante dependencias explícitas y verificar
la consistencia de sus resultados en entornos independientes.

## 2. Configuración experimental

Dataset: Wall-Following Robot Navigation Data.

- Observaciones totales: 5456.
- Variables de entrada: 24.
- Clases de navegación: 4.
- División estratificada: 80 % entrenamiento y 20 % prueba.
- Semilla: random_state=42.
- Preprocesamiento: RobustScaler.
- Clasificador: Support Vector Machine (SVC).

El escalador se ajusta exclusivamente con los datos de
entrenamiento mediante un Pipeline de scikit-learn.

## 3. Gestión de dependencias

Se establecieron tres archivos independientes:

| Archivo | Propósito |
|---|---|
| requirements-pipeline.txt | Dependencias directas de ejecución |
| requirements-dev.txt | Dependencias de ejecución y pruebas |
| requirements-dev.lock.txt | Versiones exactas del entorno validado |

El archivo requirements.txt original se conserva para los
experimentos académicos existentes.

El archivo de bloqueo contiene 15 paquetes, sin incluir pip.

## 4. Metodología

1. Verificar el funcionamiento del entorno principal.
2. Crear un entorno virtual independiente.
3. Instalar las dependencias declaradas de desarrollo.
4. Ejecutar las pruebas automatizadas.
5. Entrenar y almacenar el Pipeline SVM.
6. Comparar las métricas de ambos entrenamientos.
7. Comparar individualmente las predicciones.
8. Registrar las versiones mediante pip freeze.
9. Crear un tercer entorno virtual temporal.
10. Instalar desde el archivo de bloqueo.
11. Verificar las versiones y ejecutar las pruebas.

## 5. Resultados

### 5.1. Entrenamiento supervisado

| Métrica | Original | Validación |
|---|---:|---:|
| Accuracy | 0.8690 | 0.8690 |
| F1 macro | 0.8692 | 0.8692 |

Las métricas reportadas coincidieron en ambos entornos.

### 5.2. Consistencia de predicciones

- Predicciones comparadas: 1092.
- Predicciones coincidentes: 1092.
- Predicciones diferentes: 0.
- Concordancia: 100 %.

Cada modelo fue cargado utilizando su entorno correspondiente.

La concordancia del 100 % representa igualdad entre las
clasificaciones obtenidas, no una precisión del 100 %
respecto a las etiquetas reales.

### 5.3. Validación de dependencias

| Entorno | Pruebas | Conflictos detectados |
|---|---:|---:|
| Principal | 2/2 | 0 |
| Validación | 2/2 | 0 |
| Temporal desde lockfile | 2/2 | 0 |

La instalación desde el archivo de bloqueo se realizó
correctamente y las versiones registradas coincidieron.

## 6. Instrucciones de reproducción

Desde la raíz del repositorio, utilizando Python 3.14.10:

```bash
python -m venv .venv
```

Activación en Bash:

```bash
source .venv/bin/activate
```

Activación en Fish:

```fish
source .venv/bin/activate.fish
```

Instalación y verificación:

```bash
python -m pip install -r requirements-dev.lock.txt
python -m pip check
python -m pytest -q tests
python -m src.train_pipeline
```

El último comando genera o reemplaza el archivo:

models/svm_pipeline.joblib

## 7. Limitaciones

- La validación se realizó en una sola computadora.
- No se ha verificado la compatibilidad multiplataforma.
- El archivo de bloqueo no incorpora hashes de paquetes.
- La versión de pip y las bibliotecas del sistema operativo
  no están bloqueadas.
- Las métricas corresponden al conjunto de prueba utilizado.
- La posible dependencia temporal entre observaciones
  requiere una evaluación adicional.
- No se ha validado el funcionamiento sobre un robot físico.
- Los experimentos académicos y notebooks no están cubiertos
  completamente por las nuevas dependencias.
- El tercer entorno fue validado mediante pruebas
  automatizadas, sin repetir el entrenamiento completo.
- La comparación entre modelos se realizó mediante comandos
  temporales y todavía no dispone de una prueba automatizada
  específica dentro del repositorio.

## 8. Conclusión

El Pipeline SVM presenta evidencia de reproducibilidad local
mediante entornos Python independientes, dependencias
versionadas, pruebas automatizadas y persistencia del modelo.

La reconstrucción del entorno a partir del archivo de bloqueo
fue validada satisfactoriamente.

El siguiente paso consiste en automatizar estas verificaciones
mediante integración continua y ampliar la cobertura de pruebas.
