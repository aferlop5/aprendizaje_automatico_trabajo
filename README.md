# Reconocimiento de vocales LSE mediante CNN

Proyecto de aprendizaje automático para clasificar imágenes de cinco vocales de la Lengua de Signos Española (LSE): `A`, `E`, `I`, `O` y `U`.

## Contenido

- `scripts/comparativa_cnn.ipynb`: notebook principal del proyecto.
- `results/`: configuraciones, divisiones del conjunto de datos, métricas y figuras generadas.
- `realtime_vocal_detector/`: código del detector de vocales en tiempo real y configuración del modelo.
- `requirements.txt`: dependencias de Python.

## Flujo del notebook

El notebook contiene el flujo completo de análisis:

1. Configuración y reproducibilidad.
2. Análisis exploratorio y control de calidad.
3. División del conjunto de datos evitando fugas entre personas.
4. Preprocesamiento y aumento de datos.
5. Comparación de las arquitecturas ResNet50, EfficientNetB3, LSE-CNN3, InceptionV3 y Xception.
6. Entrenamiento y evaluación sobre el conjunto de test.
7. Predicciones visuales y Grad-CAM.
8. Selección del mejor modelo y función de predicción final.

## Instalación

Se recomienda usar un entorno virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Ejecución

Abre el notebook con Jupyter:

```bash
jupyter lab scripts/comparativa_cnn.ipynb
```

Los resultados incluidos en `results/` corresponden a las ejecuciones y configuraciones guardadas durante el desarrollo del proyecto.

## Detector en tiempo real

El script `realtime_vocal_detector/realtime_vocal_detector.py` permite clasificar vocales LSE usando la webcam y MediaPipe para localizar la mano.

Modos disponibles:

```bash
python realtime_vocal_detector/realtime_vocal_detector.py --mode mediapipe
python realtime_vocal_detector/realtime_vocal_detector.py --mode manual_roi --roi-size 500
python realtime_vocal_detector/realtime_vocal_detector.py --mode full_frame
```

El repositorio incluye el checkpoint `realtime_vocal_detector/best_model.keras` y el asset `realtime_vocal_detector/models/hand_landmarker.task`. El checkpoint se gestiona mediante Git LFS.

Pulsa `S` para guardar un caso de depuración y `Q` o `ESC` para cerrar la aplicación.

## Clases y configuración principal

- Clases: `A`, `E`, `I`, `O`, `U`.
- Tamaño de entrada: `224 x 224` píxeles.
- Semilla de reproducibilidad: `42`.
- División: 70 % entrenamiento, 15 % validación y 15 % test.

