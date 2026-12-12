
# Integración Continua del Pipeline de Machine Learning

## Información general

- Autor: Cristian Zurita.
- Fecha: 11 de diciembre de 2026.
- Checkpoint: CP-06.
- Rama: feat/reproducible-pipeline.
- Commit validado: 588667d.
- Workflow: Machine Learning CI.
- Ejecución: #1.

## 1. Objetivo

Implementar un mecanismo de integración continua que permita
verificar automáticamente las dependencias y las pruebas del
Pipeline SVM en infraestructura independiente del entorno local.

## 2. Configuración

| Componente | Configuración |
|---|---|
| Plataforma | GitHub Actions |
| Runner | Ubuntu 24.04 |
| Python | 3.14.10 |
| Workflow | .github/workflows/ci.yml |
| Dependencias | requirements-dev.lock.txt |
| Framework de pruebas | Pytest 9.2.0 |
| Análisis estático local | Actionlint 1.7.12 |
| Evento de activación | Push |
| Permisos | contents: read |
| Tiempo máximo | 10 minutos |

## 3. Metodología

1. Diseñar el workflow de integración continua.
2. Verificar localmente las pruebas automatizadas.
3. Validar estáticamente el workflow mediante Actionlint.
4. Registrar la configuración en Git.
5. Revisar los cambios antes de su publicación.
6. Publicar exclusivamente la rama de desarrollo.
7. Inspeccionar los registros de GitHub Actions.

## 4. Resultados

### 4.1. Validación local

- Actionlint: sin errores reportados.
- Pytest: 2 pruebas aprobadas.
- Tiempo de Pytest: 1.23 segundos.

### 4.2. Validación remota

| Indicador | Resultado |
|---|---|
| Estado del workflow | Success |
| Duración total | 35 segundos |
| Duración del job | 32 segundos |
| Instalación de dependencias | Exitosa |
| Tiempo de instalación | 23 segundos |
| Versión de Python | 3.14.10 |
| Conflictos reportados por pip check | 0 |
| Pruebas aprobadas | 2 de 2 |
| Tiempo de Pytest | 1.41 segundos |

Salida observada de pip check:

```text
No broken requirements found.
```

Salida observada de Pytest:

```text
.. [100%]
2 passed in 1.41s
```

## 5. Evidencia

Repositorio:

https://github.com/cristian-zurita/ml-practica1-zurita

Historial de integración continua:

https://github.com/cristian-zurita/ml-practica1-zurita/actions

Commit validado:

588667d8c05a554deb4442e19e87fd86cccfd6e0

## 6. Limitaciones

- La integración continua ejecuta únicamente las pruebas
  automatizadas existentes.
- No se ejecuta el entrenamiento completo del modelo.
- No se ha medido la cobertura del código.
- No se ha validado Windows ni macOS.
- Las acciones utilizan etiquetas de versión mayor,
  no identificadores SHA completos.
- El workflow se activa únicamente mediante push
  a la rama feat/reproducible-pipeline.
- No se han implementado mecanismos de despliegue continuo.
- Una ejecución exitosa no garantiza la ausencia de
  errores en funcionalidades que no disponen de pruebas.
- Las duraciones registradas no constituyen un
  benchmark controlado de rendimiento.

## 7. Mejoras futuras

- Ampliar las pruebas automatizadas.
- Incorporar validación de entradas.
- Evaluar cobertura de código.
- Fijar las acciones mediante SHA completos.
- Evaluar compatibilidad multiplataforma.
- Incorporar verificaciones para Pull Requests.
- Evaluar el entrenamiento automatizado del modelo.
- Incorporar un indicador de estado CI en el README.

## 8. Conclusión

La primera ejecución de integración continua finalizó
satisfactoriamente en GitHub Actions.

Los resultados aportan evidencia de que las pruebas del
Pipeline SVM pueden ejecutarse en infraestructura externa,
utilizando las dependencias versionadas del proyecto.

Esta implementación constituye una base para ampliar
las prácticas de calidad de software y MLOps.
