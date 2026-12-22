# Previsión de demanda eléctrica

Práctica 4 de Enxeñaría de Software, Grupo F. Aplicación local para explorar datos de demanda eléctrica, entrenar dos modelos de series temporales, comparar sus curvas y reentrenarlos con datos actualizados.

## Instalación y arranque

Requiere Python 3.12 con Tkinter. En macOS sirve el instalador de Python de python.org. En Linux puede hacer falta el paquete `python3-tk`. La interfaz se ejecuta en el escritorio.

Desde la raíz del repositorio:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.app
```

En PowerShell, activa el entorno con `.venv\Scripts\Activate.ps1`. Los CSV oficiales están en la carpeta superior de la copia local o en Datasets del Campus Virtual.

## Manual de usuario

1. **Importar.** Pulsa **Abrir CSV…** y selecciona `Dataset_Prevision_Demanda.csv`. La vista previa muestra las primeras filas y el número de ausencias en `Real`. El CSV debe tener `Hora` y `Real`. Con `Programada` también aparecerá esa curva. `Hora` utiliza fecha local ISO en pasos de 5 minutos.
2. **Preprocesar.** Elige eliminar filas, rellenar con la media o mediana de la ventana anterior, o usar una constante. Introduce el tamaño de ventana en pasos de cinco minutos cuando corresponda. Pulsa **Preprocesar** y confirma si hay ausencias.

   ![Vista previa tras cargar el CSV de previsión](docs/vista-previa.jpg)

3. **Entrenar.** Elige **Regresión armónica** o **Perfil semanal**. Prueba con parámetro 4, 365 días de entrenamiento y 30 días de test, y pulsa **Entrenar**. El hiperparámetro admite 2, 4, 8 o 12 en la regresión armónica y 2, 4, 8 o 16 en el perfil semanal. La ficha muestra el método, el hiperparámetro, el final de entrenamiento y MAE, RMSE y MAPE de test. Puedes entrenar ambos y elegir uno en **Modelo activo** dentro de **Curvas de demanda**.
4. **Visualizar.** En **Curvas de demanda**, elige una ventana y una granularidad de 5 min, 1 hora o 1 día. Consulta **Real**, **Programada**, **Prevista** o **Superpuestas**. La curva prevista se calcula con el modelo activo. Las granularidades agregadas muestran medias de los intervalos correspondientes.

   ![Test de 30 días con demanda real, programada y estimada](docs/curvas.jpg)

5. **Guardar y recuperar.** Usa **Guardar JSON…** para persistir el modelo activo. **Cargar JSON…** recupera los parámetros y métricas. Abre un CSV para usar un modelo recuperado en una gráfica. El JSON no guarda los datos de test, por lo que con un modelo recuperado la ventana **Test del modelo** muestra el CSV completo. Los JSON se validan al cargar.
6. **Optimizar.** Con un modelo entrenado o cargado, abre y preprocesa `Dataset_Optimizacion_Demanda.csv`. Conserva activo el método que quieras reentrenar. Prueba con 365 días iniciales, incrementos de 30 días, validación de 7 días y test de 7 días, y pulsa **Optimizar con CSV actual**. El incremento debe ser al menos la suma de validación y test. La ficha registra los tamaños, el hiperparámetro seleccionado y el MAE de test de cada ventana. Guarda el modelo optimizado con **Guardar JSON…**.

El modo de consola usa las mismas rutinas de preprocesado y separación:

```sh
python -m src.app --consola ../Dataset_Prevision_Demanda.csv
python -m src.app --modelo modelo.json
```

## Decisiones técnicas

- La regresión Ridge usa armónicos diarios, calendario y estacionalidad anual. El perfil semanal calcula el promedio por día de la semana y franja a partir de las últimas semanas. Ambos reciben como objetivo la demanda real. Las predicciones para una ventana solo requieren su calendario y el modelo previamente ajustado.
- Cada ajuste usa datos anteriores a su evaluación. La búsqueda en rejilla elige por MAE de validación y evalúa luego sobre el test posterior. El siguiente incremento incorpora observaciones ya pasadas a su historial y mantiene separadas sus propias ventanas. El modelo final conserva la métrica del último test y el historial de ventanas. El MAPE omite objetivos iguales a cero.
- NumPy proporciona álgebra vectorizada y Tkinter ofrece controles nativos con pocas dependencias. PyQt permitiría componentes más extensos. Para persistir se consideraron pickle y joblib, pero ambos necesitan cargar objetos Python de confianza. JSON basta para los pesos, perfiles y metadatos de estos modelos y permite validar su esquema sin ejecutar objetos serializados.
- Usar las fechas del CSV completo en una gráfica incluye tramos ya vistos durante el ajuste. Para comparar rendimiento fuera de muestra usa **Test del modelo**. Los CSV de previsión y optimización comparten un tramo de histórico.
- Este incremento funciona sobre CSV locales y se centra en el subsistema de demanda. Los modelos estacionales no incorporan meteorología ni festivos y pueden perder precisión en cambios de régimen.

`src/modelos.py` concentra datos, predicción y persistencia. `src/app.py` gestiona interfaz y consola. El código usa nombres de dominio en español, convenciones PEP 8 y unidades explícitas.

## Pruebas e integración continua

Las pruebas se ejecutan con Pytest desde la raíz del repositorio:

```sh
python -m pytest -v
```

GitHub Actions ejecuta este comando en Python 3.12 al subir cambios a una rama y al abrir o actualizar una solicitud de cambios dirigida a `main`. El resultado aparece en la pestaña **Actions** del repositorio.
