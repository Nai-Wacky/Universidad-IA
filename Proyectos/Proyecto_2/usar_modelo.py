import os
from collections import deque

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# --- Configuración ---
MODEL_PATH = 'riesgo.h5'
VIDEO_PATH = os.path.join('test', 'evaluacion_cnn.mp4')
OUTPUT_PATH = os.path.join('test', 'evaluacion_cnn_resultado.mp4')

# IMPORTANTE: el orden debe coincidir exactamente con el orden de clases (sriesgos)
# usado durante el entrenamiento del modelo.
CLASES = ['Incendio', 'Terremoto', 'Tornado', 'Tsunami']

# Ventana de suavizado temporal (1 = sin suavizado, >1 = promedio de últimos N frames)
SMOOTH_WINDOW = 5
MOSTRAR_VENTANA = True
GUARDAR_VIDEO = True

# Tamaño máximo de visualización en pantalla (ajusta según tu laptop)
MAX_DISPLAY_W = 960
MAX_DISPLAY_H = 540
WINDOW_NAME = 'Evaluacion CNN - Desastres Naturales'

def dibujar_panel_probabilidades(frame, probs, clases):
    """Dibuja un panel semitransparente en la esquina superior derecha con las probabilidades."""
    h, w = frame.shape[:2]

    panel_w = 300
    row_h = 34
    pad = 14
    margin = 16
    panel_h = pad * 2 + row_h * len(clases)

    x1 = max(0, w - panel_w - margin)
    y1 = margin
    x2 = w - margin
    y2 = min(h, y1 + panel_h)

    # Fondo semitransparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

    top_idx = int(np.argmax(probs))
    bar_max_w = panel_w - pad * 2

    for i, (nombre, prob) in enumerate(zip(clases, probs)):
        y_text = y1 + pad + i * row_h + 14
        es_top = i == top_idx
        color_texto = (80, 255, 140) if es_top else (230, 230, 230)
        color_barra = (80, 255, 140) if es_top else (180, 180, 180)

        etiqueta = f'{nombre}: {prob * 100:5.1f}%'
        cv2.putText(
            frame,
            etiqueta,
            (x1 + pad, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color_texto,
            2 if es_top else 1,
            cv2.LINE_AA,
        )

        # Barra de progreso debajo del texto
        y_bar = y_text + 8
        cv2.rectangle(
            frame,
            (x1 + pad, y_bar),
            (x1 + pad + bar_max_w, y_bar + 6),
            (60, 60, 60),
            -1,
        )
        bar_w = int(bar_max_w * float(np.clip(prob, 0.0, 1.0)))
        if bar_w > 0:
            cv2.rectangle(
                frame,
                (x1 + pad, y_bar),
                (x1 + pad + bar_w, y_bar + 6),
                color_barra,
                -1,
            )


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'No se encontró el modelo en: {MODEL_PATH}')
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f'No se encontró el video en: {VIDEO_PATH}')

    model = load_model(MODEL_PATH)

    # Tomar automáticamente el tamaño de entrada esperado por el .h5
    _, img_h, img_w, _ = model.input_shape
    if img_h is None or img_w is None:
        img_h, img_w = 128, 128

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f'No se pudo abrir el video: {VIDEO_PATH}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if MOSTRAR_VENTANA:
        # Escala proporcional sin agrandar videos que ya sean pequeños
        escala = min(MAX_DISPLAY_W / width, MAX_DISPLAY_H / height, 1.0)
        disp_w = int(width * escala)
        disp_h = int(height * escala)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)

    writer = None
    if GUARDAR_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    historial = deque(maxlen=max(1, SMOOTH_WINDOW))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # OpenCV lee en BGR; el modelo se entrenó en RGB y normalizado a [0, 1]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_AREA)
            batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)

            probs = model(batch, training=False).numpy()[0]
            historial.append(probs)
            probs_suavizadas = np.mean(historial, axis=0)

            dibujar_panel_probabilidades(frame, probs_suavizadas, CLASES)

            if writer is not None:
                writer.write(frame)

            if MOSTRAR_VENTANA:
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if MOSTRAR_VENTANA:
            cv2.destroyAllWindows()

    if GUARDAR_VIDEO:
        print(f'Video evaluado guardado en: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()