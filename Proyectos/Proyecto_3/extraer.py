import os
import cv2 as cv

# Configuración
cascade_path = './haarcascade_frontalface_alt.xml'
video_path = './videos/Mujer_2.mp4'
output_dir = './datasets/Mujer_2'
cada_n_fotogramas = 10       # Procesa y guarda solo cada N fotogramas
tamano_rostro = (128, 128)  # Tamaño uniforme para la CNN (ancho, alto)

# Asegura que la carpeta de salida exista
os.makedirs(output_dir, exist_ok=True)

rostro = cv.CascadeClassifier(cascade_path)
cap = cv.VideoCapture(video_path)

frame_count = 0
saved_count = 0
img = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % cada_n_fotogramas == 0:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rostros = rostro.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in rostros:
            img = frame[y:y+h, x:x+w]
            img = cv.resize(img, tamano_rostro)
            saved_count += 1
            ruta_salida = os.path.join(output_dir, f'Mujer_2_{saved_count}.jpg')
            cv.imwrite(ruta_salida, img)

    cv.imshow('rostros', frame)
    if img is not None:
        cv.imshow('cara', img)
    if cv.waitKey(1) == 27:  # ESC
        break

cap.release()
cv.destroyAllWindows()