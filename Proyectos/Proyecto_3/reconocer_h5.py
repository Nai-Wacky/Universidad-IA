import os
import re
import numpy as np
import cv2 as cv
from tensorflow.keras.models import load_model

# Configuración (ajusta según tu entrenamiento en CNNriesgo.ipynb)
CASCADE_PATH = './haarcascade_frontalface_alt.xml'
MODEL_PATH = './riesgo.h5'
DATASET_DIR = './datasets'  # Se usa para leer las clases en el mismo orden si CLASES está vacío
IMG_SIZE = (128, 128)       # (ancho, alto) -> IMG_W, IMG_H en CNNriesgo.ipynb
UMBRAL_CONFIANZA = 0.60     # Mínimo de probabilidad para asignar una identidad

# Puedes escribir las clases manualmente en el mismo orden que imprimió la celda 3,
# o dejarlo vacío [] para leerlas automáticamente desde DATASET_DIR.
CLASES = []


def obtener_clases_desde_dataset(dataset_dir):
    clases = []
    for root, _, filenames in sorted(os.walk(dataset_dir)):
        img_files = [
            f for f in filenames
            if re.search(r'\.(jpg|jpeg|png|bmp|tiff|webp)$', f, re.IGNORECASE)
        ]
        if img_files:
            clases.append(os.path.basename(os.path.normpath(root)))
    return clases


if not CLASES:
    CLASES = obtener_clases_desde_dataset(DATASET_DIR)

if not CLASES:
    raise ValueError(
        'No se encontraron clases. Define CLASES manualmente o verifica DATASET_DIR.'
    )

print('Clases cargadas:', CLASES)

# compile=False evita errores si el .h5 se guardó con parámetros antiguos del optimizador (ej. decay)
model = load_model(MODEL_PATH, compile=False)

rostro_cascade = cv.CascadeClassifier(CASCADE_PATH)
if rostro_cascade.empty():
    raise FileNotFoundError(f'No se pudo cargar el clasificador: {CASCADE_PATH}')

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('No se pudo abrir la cámara web (índice 0).')

print('Reconocimiento activo. Presiona ESC o "q" para salir.')

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rostros = rostro_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in rostros:
            rostro_bgr = frame[y:y+h, x:x+w]
            # CNNriesgo convierte las imágenes a RGB con PIL; OpenCV captura en BGR
            rostro_rgb = cv.cvtColor(rostro_bgr, cv.COLOR_BGR2RGB)
            rostro_resized = cv.resize(rostro_rgb, IMG_SIZE)
            rostro_input = np.expand_dims(
                rostro_resized.astype(np.float32) / 255.0, axis=0
            )

            probs = model.predict(rostro_input, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            confianza = float(probs[pred_idx])

            if confianza >= UMBRAL_CONFIANZA and pred_idx < len(CLASES):
                etiqueta = f'{CLASES[pred_idx]} ({confianza:.0%})'
                color = (0, 255, 0)
            else:
                etiqueta = f'Desconocido ({confianza:.0%})'
                color = (0, 0, 255)

            cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv.putText(
                frame, etiqueta, (x, max(y - 10, 20)),
                cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv.LINE_AA
            )

        cv.imshow('Reconocimiento facial (H5)', frame)
        key = cv.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):  # ESC o 'q'
            break
finally:
    cap.release()
    cv.destroyAllWindows()