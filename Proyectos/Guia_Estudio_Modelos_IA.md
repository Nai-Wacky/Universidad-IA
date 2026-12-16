# Guía de Estudio: Modelos de IA de los 4 Proyectos

Esta guía resume **qué entra, cómo se procesan los datos, qué parámetros usa cada modelo (y qué significa cada uno) y qué sale**, pensada para estudiar y responder preguntas técnicas de tu materia de Inteligencia Artificial.

---

## Resumen Rápido de los 4 Proyectos

| Proyecto | Archivo(s) | Tipo de Modelo | Tarea | Entrada Principal | Salida Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Proyecto 1A** | `proyecto_mlp.py` | **MLP** (`MLPClassifier`) | Clasificación tabular (9 acciones) | Vector de **14 features** numéricas | Clase `0..8` (dirección WASD) |
| **Proyecto 1B** | `proyecto_arbol.py` | **Árbol de Decisión** (`DecisionTreeClassifier`) | Clasificación tabular (9 acciones) | Vector de **14 features** numéricas | Clase `0..8` (dirección WASD) |
| **Proyecto 2** | `CNNriesgo.ipynb` | **CNN** (`Sequential` en Keras) | Clasificación de imágenes (4 desastres) | Tensor `(192, 192, 3)` normalizado | 4 probabilidades (`softmax`) → clase |
| **Proyecto 3** | `CNNriesgo.ipynb` | **CNN** (`Sequential` en Keras) | Clasificación de imágenes (5 personas) | Tensor `(128, 128, 3)` normalizado | 5 probabilidades (`softmax`) → clase |
| **Proyecto 4** | `ft_imagen_lora_hernandez.ipynb` | **Difusión Latente + LoRA** (Stable Diffusion v1.5) | Generación de imágenes (Fine-Tuning) | Texto (prompt) + 32 pares img/texto | Imagen RGB `512×512` con estilo `dklepsrsz` |

---

## Proyecto 1: Juego "Esquiva 3 Balas" (`proyecto_mlp.py` y `proyecto_arbol.py`)

Ambos archivos resuelven exactamente el mismo problema: un agente que aprende por **aprendizaje supervisado (imitación)** a esquivar 3 balas (1 perseguidora y 2 laterales) copiando las teclas que presionó el jugador en modo manual (`M`).

### 1. ¿Qué entra al modelo? (`X` — 14 características)
En cada frame del juego (`45 FPS`), la función `_extraer_features()` construye un vector de **14 números flotantes** (`Sample`):
- **`jx`, `jy` (2 features):** Posición del centro del jugador normalizada entre `0` y `1` dividiendo entre el ancho y alto de la pantalla (`centerx / w`, `centery / h`).
- **`dx1, dy1, vx1, vy1` (4 features):** Distancia relativa normalizada de la **bala perseguidora** al jugador (`(bala.center - jugador.center) / w o h`) y su velocidad en `x` e `y`.
- **`dx2, dy2, vx2, vy2` (4 features):** Distancia relativa normalizada y velocidad de la **bala lateral 1**.
- **`dx3, dy3, vx3, vy3` (4 features):** Distancia relativa normalizada y velocidad de la **bala lateral 2**.

> **¿Por qué usar distancias relativas (`dx, dy`) en vez de coordenadas absolutas de las balas?** Porque al modelo le importa *qué tan cerca y en qué dirección viene la bala respecto al jugador*, lo que generaliza mejor en cualquier parte de la pantalla.

### 2. ¿Cómo se procesan los datos?
1. **Recolección:** En modo manual se guardan los frames (mínimo **120 frames** para poder entrenar). La acción (`y`) se registra **antes** de mover al jugador en ese frame.
2. **Caso borde:** Si solo se capturó una clase (por ejemplo, el jugador nunca se movió), no entrena un modelo real sino que guarda `self.clase_unica`.
3. **División Train / Test (`train_test_split`):**
   - `test_size=0.2`: **80%** para entrenar y **20%** para evaluar.
   - `random_state=42`: Semilla fija para que la división sea reproducible.
   - `stratify=strat`: Mantiene la misma proporción de teclas/clases en train y test (solo si todas las clases tienen al menos 2 ejemplos).
4. **Diferencia clave de preprocesamiento:**
   - **En `proyecto_mlp.py` SÍ se escala:** Usa `StandardScaler()` (`media = 0`, `desviación estándar = 1`). Se hace `fit_transform(X_train)` con los datos de entrenamiento y luego `transform(X_test)` (y también `transform(X)` al jugar en modo automático). *¿Por qué?* Porque las redes neuronales son sensibles a las escalas: las velocidades (`vx, vy`) tienen magnitudes distintas a las posiciones normalizadas (`0..1`).
   - **En `proyecto_arbol.py` NO se escala:** Los árboles de decisión hacen cortes por umbrales (`si dx1 <= -0.05 entonces...`), por lo que multiplicar o desplazar una variable no cambia las divisiones.

---

### 3. Modelo 1A: Red Neuronal Multicapa (`MLPClassifier` en `proyecto_mlp.py`)

Un **Perceptrón Multicapa (MLP)** es una red neuronal densa (todas las neuronas de una capa conectadas con todas las de la siguiente) que aprende combinaciones no lineales de las 14 entradas.

#### Parámetros usados y qué significa cada uno:
- `hidden_layer_sizes=(200)`: Define **1 capa oculta con 200 neuronas**. Aprende patrones intermedios combinando las 14 features de entrada.
- `activation="relu"`: Función de activación **ReLU** ($\max(0, z)$). Introduce no linealidad (sin ella, la red sería solo una regresión lineal) y evita el desvanecimiento del gradiente.
- `solver="adam"`: Optimizador **Adam** (Adaptive Moment Estimation). Ajusta los pesos usando promedios móviles del gradiente y su varianza; converge rápido y requiere poca sintonización manual.
- `max_iter=1000`: Número máximo de épocas (pasadas completas por el dataset) durante el entrenamiento antes de detenerse si no converge antes.
- `random_state=42`: Fija los pesos iniciales aleatorios para obtener resultados reproducibles.

---

### 4. Modelo 1B: Árbol de Decisión (`DecisionTreeClassifier` en `proyecto_arbol.py`)

Un **Árbol de Decisión** construye reglas tipo `if / else` jerárquicas sobre las 14 features hasta llegar a una hoja que decide la acción.

#### Parámetros usados y qué significa cada uno:
- `criterion="gini"`: Mide la **impureza de Gini** para decidir qué feature y qué umbral separan mejor las clases en cada nodo (busca que cada rama quede lo más "pura" posible, con ejemplos de una sola clase).
- `max_depth=12`: **Profundidad máxima** del árbol (máximo 12 niveles de preguntas). Limita la complejidad para evitar **sobreajuste (overfitting)** (que memorice frames exactos en vez de generalizar).
- `min_samples_leaf=4`: Exige que cada **hoja terminal** tenga al menos **4 ejemplos**. También previene el sobreajuste al impedir hojas creadas por 1 o 2 frames aislados o ruidosos.
- `random_state=42`: Fija el desempate aleatorio cuando dos divisiones son igual de buenas.

### 5. ¿Qué sale del modelo? (Proyecto 1A y 1B)
- **Salida (`y`):** Un entero entre **`0` y `8`** (9 clases posibles):
  - `0`: Quieto `(0, 0)`
  - `1`: Arriba `W` `(0, -1)` | `2`: Abajo `S` `(0, 1)` | `3`: Izquierda `A` `(-1, 0)` | `4`: Derecha `D` `(1, 0)`
  - `5`: `W+A` | `6`: `W+D` | `7`: `S+A` | `8`: `S+D` (diagonales normalizadas con `±0.7071`).
- **Métricas mostradas al entrenar:**
  - En ambos: `accuracy` en el conjunto de prueba (`clf.score(X_test, y_test)`).
  - En el árbol: también muestra la profundidad real alcanzada (`clf.get_depth()`).
- **En inferencia (modo automático `A`):** El juego llama a `decision_auto_mover()`, que extrae las 14 features del frame actual, aplica `scaler.transform` (solo en el MLP), ejecuta `modelo.predict(...)` y mueve al jugador según la clase predicha.

---

## Proyecto 2: CNN para Clasificación de Desastres (`Proyecto_2/CNNriesgo.ipynb`)

Entrena una **Red Neuronal Convolucional (CNN)** desde cero en TensorFlow/Keras para clasificar fotografías de **4 desastres naturales**.

### 1. ¿Qué entra al modelo?
- **Dataset (`./dataset`):** **12,047 imágenes** repartidas en 4 carpetas (clases):
  - `0`: `incendio` (1,527)
  - `1`: `terremoto` (3,715)
  - `2`: `tornado` (4,354)
  - `3`: `tsunami` (2,451)
- **Forma del tensor de entrada:** `(N, 192, 192, 3)` → imágenes a color RGB de `192 × 192` píxeles y `3` canales.

### 2. ¿Cómo se procesan los datos?
1. **Lectura y redimensionado:** Cada imagen se convierte a `RGB` (eliminando canales alfa si los tiene) y se redimensiona a `192×192` con interpolación `Image.BILINEAR`. Inicialmente queda en `uint8` (`0` a `255`).
2. **Primer split (Train / Test — 80% / 20%):**
   - `train_X`: `9,637` imágenes | `test_X`: `2,410` imágenes (`random_state=42`).
3. **Normalización:** Se convierte a `float32` y se divide entre `255.0` para dejar los píxeles en el rango **`[0, 1]`**. Esto estabiliza los gradientes y acelera la convergencia.
4. **One-Hot Encoding (`to_categorical`):** Convierte cada etiqueta entera en un vector binario de longitud 4 (ej. `0` → `[1, 0, 0, 0]`). Es obligatorio para usar la pérdida `categorical_crossentropy`.
5. **Segundo split (Train / Validación — 80% / 20% del Train):**
   - `train_X`: **`7,709`** imágenes para ajustar pesos.
   - `valid_X`: **`1,928`** imágenes para vigilar el sobreajuste en cada época sin tocar el `test`.

### 3. Arquitectura de la CNN (capa por capa)
La red tiene **2,452,708 parámetros entrenables** distribuidos en 3 bloques convolucionales + clasificador denso:

1. **Bloque Convolucional 1:**
   - `Conv2D(32, kernel_size=(3, 3), activation='linear', padding='same', input_shape=(192, 192, 3))`: Aplica **32 filtros** de `3×3` para detectar bordes y texturas básicas. `padding='same'` mantiene el tamaño `192×192`.
   - `LeakyReLU(alpha=0.1)`: Activación no lineal que deja pasar el `10%` (`0.1`) de los valores negativos (evita "neuronas muertas" de ReLU tradicional).
   - `MaxPooling2D((2, 2), padding='same')`: Reduce el tamaño espacial a la mitad (`96×96`) quedándose con el valor máximo de cada ventana `2×2` (invarianza a pequeños desplazamientos y menos cómputo).
   - `Dropout(0.5)`: Apaga al azar el **50%** de las neuronas durante entrenamiento para reducir el sobreajuste.
2. **Bloque Convolucional 2:**
   - `Conv2D(64, (3, 3), padding='same')` → `LeakyReLU(0.1)` → `MaxPooling2D((2, 2))` (reduce a `48×48`, extrae formas más complejas con 64 filtros).
3. **Bloque Convolucional 3:**
   - `Conv2D(128, (3, 3), padding='same')` → `LeakyReLU(0.1)` → `MaxPooling2D((2, 2))` (reduce a `24×24`, extrae patrones de alto nivel con 128 filtros).
4. **Clasificador (Cabeza Densa):**
   - `Flatten()`: Aplana el volumen `24 × 24 × 128` a un vector 1D de `73,728` valores.
   - `Dense(32, activation='linear')` + `LeakyReLU(0.1)`: Capa oculta de 32 neuronas que combina las características visuales extraídas.
   - `Dropout(0.5)`: Regularización del 50% antes de la salida.
   - `Dense(4, activation='softmax')`: **Capa de salida**. Convierte los puntajes en **4 probabilidades que suman 1**.

### 4. Hiperparámetros y Compilación
- `INIT_LR = 1e-3` (`0.001`): **Learning rate** (tamaño del paso al actualizar pesos).
- `epochs = 30`: La red recorre el conjunto de entrenamiento completo **30 veces**.
- `batch_size = 64`: Actualiza los pesos cada **64 imágenes** (`121` pasos por época).
- `loss = categorical_crossentropy`: Función de pérdida estándar para clasificación multiclase con etiquetas one-hot; penaliza fuertemente cuando la probabilidad predicha para la clase real es baja.
- `optimizer = SGD(learning_rate=INIT_LR, decay=INIT_LR/100)`: Descenso de gradiente estocástico. *(Nota: en la versión actual de Keras del entorno, el argumento `decay` muestra un warning y es ignorado).*
- `metrics = ['accuracy']`: Porcentaje de aciertos para monitoreo.

### 5. ¿Qué sale del modelo?
- **Archivo guardado:** `./riesgo.h5`.
- **Predicción (`predict`):** Vector de 4 probabilidades por imagen; se usa `np.argmax(probs, axis=1)` para obtener el índice de la clase ganadora y traducirlo con `sriesgos`.
- **Resultados obtenidos en Test (2,410 imágenes):**
  - **Test Accuracy:** **`77.84%`** (`0.7784`), **Test Loss:** `0.5944` (`1,876` aciertos y `534` errores).
  - En el `classification_report` se observa que `incendio` (`F1=0.94`) se distingue muy bien, mientras que `terremoto` tiene recall bajo (`0.53`) porque visualmente es más heterogéneo y se confunde con `tornado` (que tiene precision `0.64` y recall `1.00`).

---

## Proyecto 3: CNN para Reconocimiento Facial (`Proyecto_3/CNNriesgo.ipynb`)

Usa **exactamente la misma arquitectura base y flujo** que el Proyecto 2, pero adaptado a **reconocimiento de rostros** de 5 personas específicas.

### 1. Diferencias clave frente al Proyecto 2
- **Entrada:** Imágenes más pequeñas: `IMG_H, IMG_W, IMG_C = 128, 128, 3` (en lugar de `192×192×3`).
- **Dataset (`./dataset`):** **5,909 imágenes** en **5 clases** (`nClasses = 5`):
  - `0`: `Hombre_1` (1,251)
  - `1`: `Hombre_2` (1,122)
  - `2`: `Mujer_1` (960)
  - `3`: `Mujer_2` (1,262)
  - `4`: `Mujer_3` (1,314)
- **Splits:**
  - Train/Test (80/20): `4,727` train / `1,182` test.
  - Train/Validación (80/20): **`3,781`** train / **`946`** validación.
- **Tamaño del modelo:** **`1,142,021` parámetros entrenables** (menos de la mitad que en el Proyecto 2).
  - *¿Por qué bajaron los parámetros si las capas son las mismas?* Porque la entrada es `128×128` en vez de `192×192`. Tras 3 capas `MaxPooling2D(2,2)`, el mapa de características llega a `16×16×128` (`32,768` valores tras `Flatten()`), mucho menor que `24×24×128` (`73,728` valores) del Proyecto 2, reduciendo drásticamente los pesos de la capa `Dense(32)`.
- **Hiperparámetros idénticos:** `INIT_LR = 1e-3`, `epochs = 30`, `batch_size = 64`, `SGD`, `categorical_crossentropy`.

### 2. ¿Qué sale del modelo?
- **Archivo guardado:** `./riesgo.h5`.
- **Resultados obtenidos en Test (1,182 imágenes):**
  - **Test Accuracy:** **`98.73%`** (`0.9873`), **Test Loss:** `0.0647` (`1,167` aciertos y solo `15` errores).
  - **F1-score por clase:** entre `0.97` y `1.00` en las 5 personas.
  - *¿Por qué funciona tanto mejor que en el Proyecto 2?* Porque los rostros tienen una estructura espacial muy consistente y alineada (ojos, nariz, boca siempre en posiciones similares), mientras que los desastres naturales tienen fondos, ángulos y escalas sumamente variados.

---

## Proyecto 4: Fine-Tuning de Generación de Imágenes con LoRA (`ft_imagen_lora_hernandez.ipynb`)

A diferencia de los proyectos 1–3 (modelos de **clasificación**), aquí se hace **ajuste fino (Fine-Tuning)** sobre un **modelo generativo de difusión latente** (`Stable Diffusion v1.5`) usando **LoRA (Low-Rank Adaptation)** en Google Colab (GPU Tesla T4 de `15.64 GB` VRAM).

### 1. ¿Qué es LoRA y por qué se usa?
Entrenar desde cero o modificar todos los pesos de Stable Diffusion (~860M+ de parámetros en la UNet) requiere demasiada VRAM y muchos datos. **LoRA congela los pesos originales** del modelo base e inyecta matrices pequeñas de **bajo rango** (pares de matrices $A$ y $B$) dentro de las capas de atención de la UNet. Así solo se entrena una fracción mínima de parámetros (unos pocos megabytes) para aprender un estilo o concepto nuevo con apenas **32 imágenes**.

### 2. ¿Qué entra al entrenamiento?
- **Modelo base:** `stable-diffusion-v1-5/stable-diffusion-v1-5` (compuesto por: **Text Encoder CLIP**, **UNet** y **VAE**).
- **Dataset (`dataset/`):** **32 imágenes** (`.jpg`/`.png`) + archivo **`metadata.jsonl`**.
  - Cada línea asocia una imagen con su descripción (`--caption_column=text`), incluyendo una palabra clave única (*trigger word*): **`dklepsrsz`**.
  - Ejemplo real del dataset: `{"file_name":"001.jpg","text":"A dklepsrsz of a family waiting at the door for dad to arrive to give him a shirt"}`.

### 3. ¿Cómo procesa los datos durante el entrenamiento?
En cada paso del script `train_text_to_image_lora.py`:
1. **VAE (Encoder):** Convierte la imagen `512×512` a un tensor comprimido en el **espacio latente** (`64×64×4`).
2. **CLIP Text Encoder (congelado):** Tokeniza la descripción (`text`) y la convierte en embeddings que guían la generación. *(Como indica la salida del notebook, en este entrenamiento LoRA se aplicó a la UNet y no al `text_encoder`).*
3. **Proceso de Difusión (Forward + Denoising):** Se añade ruido gaussiano aleatorio al latente de la imagen en un paso de tiempo $t$ aleatorio. La **UNet** (con los adaptadores LoRA activos) recibe el latente ruidoso + el embedding del texto y debe **predecir el ruido** que se añadió.
4. **Pérdida (Loss):** Mide el error cuadrático medio (MSE) entre el ruido real añadido y el ruido predicho por la UNet; los gradientes actualizan **únicamente las matrices LoRA**.

### 4. Parámetros de entrenamiento y qué significa cada uno

| Parámetro | Valor usado | Qué significa y por qué se usa |
| :--- | :--- | :--- |
| `--pretrained_model_name_or_path` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | Modelo base preentrenado sobre el cual se montan los adaptadores LoRA. |
| `--resolution` | `512` | Redimensiona/recorta las imágenes de entrenamiento a `512×512` (resolución nativa de SD 1.5). |
| `--train_batch_size` | `1` | Procesa 1 imagen por paso en GPU para no saturar los 15.6 GB de VRAM. |
| `--gradient_accumulation_steps` | `4` | Acumula gradientes durante 4 pasos antes de actualizar pesos → **batch efectivo = `1 × 4 = 4`**. |
| `--gradient_checkpointing` | Activado | No guarda todas las activaciones intermedias en VRAM (las recalcula en backward); ahorra mucha memoria a costa de un poco de velocidad. |
| `--max_train_steps` | `500` | Número total de actualizaciones de pesos. Con 32 imágenes y batch efectivo 4 (8 pasos = 1 época), equivale a **~62.5 épocas**. |
| `--learning_rate` | `1e-4` (`0.0001`) | Tasa de aprendizaje. En LoRA suele ser más alta que en fine-tuning completo (`1e-5` o `1e-6`) porque se entrenan pocos parámetros nuevos. |
| `--lr_scheduler` | `constant` | Mantiene el `learning_rate` fijo durante los 500 pasos. |
| `--lr_warmup_steps` | `0` | Sin calentamiento gradual inicial; empieza directamente con `1e-4`. |
| `--mixed_precision` | `fp16` | Entrena en precisión de 16 bits en lugar de 32 bits; reduce a la mitad el uso de VRAM y acelera en GPU T4. |
| `--rank` | `4` | **Rango de las matrices LoRA** ($r=4$). Controla la capacidad/tamaño del adaptador. Un rango bajo (`4`) produce un archivo muy ligero y evita sobreajustar con solo 32 imágenes. |
| `--checkpointing_steps` | `250` | Guarda respaldos intermedios en `checkpoint-250` y `checkpoint-500`. |
| `--seed` | `42` | Semilla aleatoria para reproducibilidad. |

### 5. ¿Qué sale del modelo? (Entrenamiento e Inferencia)
- **Archivo de pesos entrenados:** `modelo_lora/pytorch_lora_weights.safetensors` (además de `checkpoint-250` y `checkpoint-500`).
- **Inferencia comparativa (`Celda F1`):**
  - Se carga `StableDiffusionPipeline` en `torch.float16` en `"cuda"`.
  - Se usa el **mismo `SEED = 42`** y **`num_inference_steps = 30`** (pasos de eliminación de ruido) con:
    - `PROMPT`: `"A dklepsrsz of a men sitting in a chair reading the newspaper"` (incluye la *trigger word* para activar el estilo aprendido).
    - `negative_prompt`: `"blurry, low quality, watermark, text"` (indica qué evitar generar).
  - **Salida A (`comparacion_A_base.png`):** Imagen RGB `512×512` generada por el modelo base **sin** LoRA (la palabra `dklepsrsz` no tiene significado especial para él).
  - **Salida B (`comparacion_B_lora.png`):** Imagen RGB `512×512` generada tras ejecutar `pipe.load_lora_weights(LORA)`. Partiendo del mismo ruido inicial (`SEED = 42`), aplica el estilo visual aprendido de las 32 imágenes.

---

## Puntos Clave para Examen / Exposición Oral

1. **¿Por qué el MLP necesita `StandardScaler` y el Árbol de Decisión no?**
   - El MLP calcula sumas ponderadas ($w \cdot x + b$) y gradientes; si una variable tiene valores grandes y otra pequeños, domina la actualización de pesos. El Árbol solo compara umbrales individuales por variable (`x_i <= umbral`).
2. **¿Cómo evitas el sobreajuste (overfitting) en cada proyecto?**
   - **Árbol (P1B):** Limitando `max_depth=12` y exigiendo `min_samples_leaf=4`.
   - **CNN (P2 y P3):** Usando capas `Dropout(0.5)`, `MaxPooling2D` (reduce dimensión) y vigilando `val_loss` / `val_accuracy` en el conjunto de validación.
   - **LoRA (P4):** Congelando el modelo base y usando un rango pequeño (`--rank=4`) con `500` pasos.
3. **¿Por qué `CNNriesgo.ipynb` logra `98.73%` en Proyecto 3 y `77.84%` en Proyecto 2?**
   - Aunque la arquitectura es idéntica, en P3 las caras tienen una estructura geométrica muy repetitiva y controlada; en P2 los desastres naturales presentan escenas abiertas muy diversas (por ejemplo, escombros de terremoto vs daños de tornado).
4. **¿Cuál es la diferencia entre `train`, `validation` y `test` en las CNN?**
   - **Train:** Ajusta los pesos mediante retropropagación.
   - **Validation:** Evalúa cada época para detectar sobreajuste sin modificar pesos.
   - **Test:** Se evalúa **una sola vez al final** para medir la generalización real con datos nunca vistos.
5. **En Proyecto 4, ¿qué pasa si quitas la trigger word (`dklepsrsz`) del prompt o si cambias `SEED`?**
   - Sin `dklepsrsz`, la UNet activa menos el estilo aprendido porque durante el entrenamiento ese token fue asociado al estilo del dataset. Cambiar `SEED` cambia el ruido gaussiano inicial y genera una composición distinta.
