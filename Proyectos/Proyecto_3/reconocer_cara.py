import json
import numpy as np
import cv2 as cv
from tensorflow.keras.models import load_model

# Configuración (debe coincidir con CNNcaras.ipynb y extraer.py)
CASCADE_PATH = './haarcascade_frontalface_alt.xml'
MODEL_PATH = './modelo_caras.keras'
CLASSES_PATH = './personas.json'
IMG_SIZE = (128, 128)       # (ancho, alto)
UMBRAL_CONFIANZA = 0.70     # Mínimo de probabilidad para asignar una identidad

# Cargar modelo, nombres de personas y detector Haar Cascade
model = load_model(MODEL_PATH)
with open(CLASSES_PATH, 'r', encoding='utf-8') as f:
    personas = json.load(f)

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
            # El modelo se entrenó con imágenes RGB (PIL), así que convertimos de BGR a RGB
            rostro_rgb = cv.cvtColor(rostro_bgr, cv.COLOR_BGR2RGB)
            rostro_resized = cv.resize(rostro_rgb, IMG_SIZE)
            rostro_input = np.expand_dims(rostro_resized.astype(np.float32) / 255.0, axis=0)

            probs = model.predict(rostro_input, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            confianza = float(probs[pred_idx])

            if confianza >= UMBRAL_CONFIANZA:
                etiqueta = f'{personas[pred_idx]} ({confianza:.0%})'
                color = (0, 255, 0)
            else:
                etiqueta = f'Desconocido ({confianza:.0%})'
                color = (0, 0, 255)

            cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv.putText(
                frame, etiqueta, (x, max(y - 10, 20)),
                cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv.LINE_AA
            )

        cv.imshow('Reconocimiento facial', frame)
        key = cv.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):  # ESC o 'q'
            break
finally:
    cap.release()
    cv.destroyAllWindows()