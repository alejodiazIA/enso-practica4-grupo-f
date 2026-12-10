# Demostración del incremento

Registro técnico del 10 de diciembre de 2026. Las referencias al tablero reflejan tareas de revisión abiertas ese día. Las capturas son de la aplicación con el CSV oficial.

## Reproducir la ejecución

Activa el entorno descrito en el README y ejecuta desde la raíz:

```sh
python -m unittest discover -s tests -v
python -m scripts.verificar_incremento ../Dataset_Prevision_Demanda.csv ../Dataset_Optimizacion_Demanda.csv
```

La primera orden comprueba lectura y limpieza, aislamiento del test, optimización, recarga JSON y cobertura del último periodo del CSV. La segunda entrena y evalúa ambos métodos con los datos oficiales y comprueba que la predicción se conserva al volver a cargar el modelo optimizado.

## Demostración de usuario

1. Cargar el CSV de previsión y comprobar sus 114 048 filas en la vista previa.
2. Preprocesar y entrenar ambos métodos con parámetro 4, 365 días de entrenamiento y 30 de test.
3. Alternar entre la regresión armónica y el perfil semanal. Ver las curvas real, programada y prevista a cinco minutos, una hora y un día.
4. Guardar un modelo, volver a cargarlo y confirmar que conserva la ficha.
5. Cargar el CSV de optimización. Preprocesarlo y ejecutar el optimizador con 365/30/7/7 días. La ficha debe mostrar doce ventanas y el último test termina el 30 de noviembre.

Los MAPE del test inicial fueron 11,03 % para la regresión armónica y 8,86 % para el perfil semanal. En el último test incremental fueron 6,19 % y 8,08 %, respectivamente. Las cifras corresponden a periodos distintos y no miden una mejora de precisión sobre las mismas observaciones.

## Trazabilidad

| Historia | Tarea de seguimiento |
| --- | --- |
| #1 Repositorio | #9 Vincular el incremento al repositorio GitHub del Grupo F |
| #2 Previsión | #10 Revisar importación, preprocesado y evaluación temporal |
| #3 Carga de modelos | #11 Verificar guardado y recarga del JSON |
| #4 Visualizador de modelos | #12 Revisar la ficha y las métricas |
| #5 Visualizador de demanda | #13 Revisar las cuatro vistas y la granularidad |
| #6 Optimizador | #14 Verificar optimización cronológica |
| #7 Documentación | #15 Revisar README y completar memoria |

Para la revisión con el equipo y el Product Owner, queda registrar fecha, asistentes, resultado de cada demostración, cambios solicitados y responsable de cada acción. En la retrospectiva, documentar una mejora concreta acordada y su seguimiento.
