import os
import csv
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Opcional: para graficar los datos en 2D y 3D
import matplotlib
# Configuramos backend para ventanas interactivas (TkAgg funciona en la mayoría de sistemas)
try:
    matplotlib.use("TkAgg")
except Exception:
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        pass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.ion()

# Ventana base y factor de escala
BASE_W, BASE_H = 1080, 720
EXTRA_SCALE = 1.1

# Mapeo de acciones (0 = quieto, 1..8 = 8 direcciones)
ACCION_A_VECTOR = {
    0: (0.0, 0.0),                        # Quieto
    1: (0.0, -1.0),                       # Arriba (W)
    2: (0.0, 1.0),                        # Abajo (S)
    3: (-1.0, 0.0),                       # Izquierda (A)
    4: (1.0, 0.0),                        # Derecha (D)
    5: (-0.7071, -0.7071),                # Arriba-Izquierda (W+A)
    6: (0.7071, -0.7071),                 # Arriba-Derecha (W+D)
    7: (-0.7071, 0.7071),                 # Abajo-Izquierda (S+A)
    8: (0.7071, 0.7071),                  # Abajo-Derecha (S+D)
}

NOMBRES_ACCION = {
    0: "Quieto",
    1: "W (Arriba)",
    2: "S (Abajo)",
    3: "A (Izq)",
    4: "D (Der)",
    5: "W+A",
    6: "W+D",
    7: "S+A",
    8: "S+D",
}


@dataclass
class Sample:
    # Posición normalizada del jugador
    jx: float
    jy: float
    # Bala 1: Perseguidora (distancia relativa normalizada + velocidad)
    dx1: float
    dy1: float
    vx1: float
    vy1: float
    # Bala 2: Lateral 1 (distancia relativa normalizada + velocidad)
    dx2: float
    dy2: float
    vx2: float
    vy2: float
    # Bala 3: Lateral 2 (distancia relativa normalizada + velocidad)
    dx3: float
    dy3: float
    vx3: float
    vy3: float
    # Clase objetivo: 0 a 8
    accion: int


class Juego:
    def __init__(self) -> None:
        pygame.init()

        self._flags = 0
        self._fullscreen = False

        start_w = BASE_W
        start_h = BASE_H
        self.pantalla = pygame.display.set_mode((start_w, start_h), self._flags)
        pygame.display.set_caption("Juego: 3 Balas + Movimiento 2D (WASD) + MLP")

        # Colores
        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)

        # Estado global
        self.corriendo = True
        self.modo_auto = False

        # Datos / modelo
        self.datos_modelo: List[Sample] = []
        self.modelo: Optional[MLPClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.modelo_entrenado = False
        self.clase_unica: Optional[int] = None
        self.ultima_accion_pred: Optional[int] = None

        # Geometría y velocidades (se escalan en _apply_resolution)
        self.w, self.h = start_w, start_h
        self.scale = 1.0
        self.margin = 50
        self.player_size = (32, 48)
        self.bullet_size = (16, 16)
        self.ship_size = (64, 64)
        self.fondo_speed = 3
        self.player_speed = 7.0

        # Animación
        self.current_frame = 0
        self.frame_speed = 10
        self.frame_count = 0

        # Velocidades de las 3 balas
        # Bala 1: perseguidora
        self.bala_pers_speed = 4.2
        self.vx1, self.vy1 = 0.0, 0.0
        self.pos1_x, self.pos1_y = 0.0, 0.0

        # Balas 2 y 3: laterales con ligero ángulo
        self.vx2, self.vy2 = -8.0, 1.0
        self.pos2_x, self.pos2_y = 0.0, 0.0

        self.vx3, self.vy3 = 8.0, -1.0
        self.pos3_x, self.pos3_y = 0.0, 0.0

        self.fondo_x1 = 0
        self.fondo_x2 = start_w

        self._apply_resolution(start_w, start_h, reset_positions=True)
        self._reset_estado_juego()

    # ----------------- resolución / assets -----------------
    def _apply_resolution(self, w: int, h: int, reset_positions: bool) -> None:
        self.w, self.h = int(w), int(h)

        self.scale = min(self.w / BASE_W, self.h / BASE_H) * EXTRA_SCALE
        self.scale = max(1.0, self.scale)

        self.margin = int(50 * self.scale)
        self.player_size = (int(32 * self.scale), int(48 * self.scale))
        self.bullet_size = (int(16 * self.scale), int(16 * self.scale))
        self.ship_size = (int(64 * self.scale), int(64 * self.scale))
        self.fondo_speed = max(1, int(2 * self.scale))
        self.player_speed = 7.0 * self.scale
        self.bala_pers_speed = 4.2 * self.scale

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))

        self._cargar_assets()

        if reset_positions or not hasattr(self, "jugador"):
            self.jugador = pygame.Rect(
                self.w // 2 - self.player_size[0] // 2,
                self.h // 2 - self.player_size[1] // 2,
                self.player_size[0],
                self.player_size[1],
            )
            self.bala_pers = pygame.Rect(0, 0, self.bullet_size[0], self.bullet_size[1])
            self.bala_lat1 = pygame.Rect(0, 0, self.bullet_size[0], self.bullet_size[1])
            self.bala_lat2 = pygame.Rect(0, 0, self.bullet_size[0], self.bullet_size[1])
            

    def _cargar_assets(self) -> None:
        def safe_load(path: str, size: Tuple[int, int], fallback_color=(200, 200, 200, 255)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                surf = pygame.Surface(size, pygame.SRCALPHA)
                surf.fill(fallback_color)
                return surf

        base = os.path.dirname(__file__)
        self.jugador_frames = [
            safe_load(os.path.join(base, "assets/sprites/mono_frame_1.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_2.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_3.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_4.png"), self.player_size),
        ]
        self.bala_img = safe_load(
            os.path.join(base, "assets/sprites/purple_ball.png"),
            self.bullet_size,
            (160, 120, 255, 255),
        )
        # Tinte rojizo para distinguir visualmente la bala perseguidora
        self.bala_pers_img = self.bala_img.copy()
        self.bala_pers_img.fill((255, 100, 100, 255), special_flags=pygame.BLEND_RGBA_MULT)

        self.fondo_img = safe_load(
            os.path.join(base, "assets/game/fondo2.png"),
            (self.w, self.h),
            (40, 40, 40, 255),
        )

        

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            w = info.current_w or self.w
            h = info.current_h or self.h
            self.pantalla = pygame.display.set_mode((w, h), pygame.FULLSCREEN)
            self._apply_resolution(w, h, reset_positions=True)
        else:
            self.pantalla = pygame.display.set_mode((BASE_W, BASE_H), self._flags)
            self._apply_resolution(BASE_W, BASE_H, reset_positions=True)
        self._reset_estado_juego()

    # ----------------- estado juego / modelo -----------------
    def _spawn_bala_perseguidora(self) -> None:
        # Aparece en una esquina aleatoria lejos del centro para evitar muerte instantánea
        esquinas = [
            (self.margin, self.margin),
            (self.w - self.margin, self.margin),
            (self.margin, self.h - self.margin),
            (self.w - self.margin, self.h - self.margin),
        ]
        sx, sy = random.choice(esquinas)
        self.pos1_x, self.pos1_y = float(sx), float(sy)
        self.bala_pers.x, self.bala_pers.y = int(self.pos1_x), int(self.pos1_y)
        self.vx1, self.vy1 = 0.0, 0.0

    def _spawn_bala_lateral(self, num_bala: int) -> None:
        # Aparece en borde izquierdo o derecho con altura aleatoria y ángulo leve
        lado_izq = random.choice([True, False])
        rapidez_x = random.uniform(6.0, 10.5) * self.scale
        # Pequeño ángulo vertical (entre -2.2 y +2.2 píxeles/frame)
        vy = random.uniform(-2.2, 2.2) * self.scale
        y_inicial = float(random.randint(self.margin, self.h - self.margin))

        if lado_izq:
            x_inicial = float(-self.bullet_size[0])
            vx = rapidez_x
        else:
            x_inicial = float(self.w)
            vx = -rapidez_x

        if num_bala == 2:
            self.pos2_x, self.pos2_y = x_inicial, y_inicial
            self.vx2, self.vy2 = vx, vy
            self.bala_lat1.x, self.bala_lat1.y = int(x_inicial), int(y_inicial)
        else:
            self.pos3_x, self.pos3_y = x_inicial, y_inicial
            self.vx3, self.vy3 = vx, vy
            self.bala_lat2.x, self.bala_lat2.y = int(x_inicial), int(y_inicial)

    def _reset_estado_juego(self) -> None:
        # Jugador reaparece en el medio de la pantalla
        self.jugador.x = self.w // 2 - self.player_size[0] // 2
        self.jugador.y = self.h // 2 - self.player_size[1] // 2

        # Reiniciar las 3 balas (incluyendo la perseguidora al morir)
        self._spawn_bala_perseguidora()
        self._spawn_bala_lateral(2)
        self._spawn_bala_lateral(3)

        self.fondo_x1 = 0
        self.fondo_x2 = self.w

    def _reset_modelo(self) -> None:
        self.modelo = None
        self.scaler = None
        self.modelo_entrenado = False
        self.clase_unica = None
        self.ultima_accion_pred = None

    # ----------------- export / gráficas -----------------
    def exportar_datos_csv(self) -> str:
        if not self.datos_modelo:
            return "No hay datos para exportar."

        base = os.path.dirname(__file__)
        ruta = os.path.join(base, "datos_mlp.csv")

        try:
            with open(ruta, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "jx", "jy",
                    "dx1", "dy1", "vx1", "vy1",
                    "dx2", "dy2", "vx2", "vy2",
                    "dx3", "dy3", "vx3", "vy3",
                    "accion"
                ])
                for s in self.datos_modelo:
                    writer.writerow([
                        s.jx, s.jy,
                        s.dx1, s.dy1, s.vx1, s.vy1,
                        s.dx2, s.dy2, s.vx2, s.vy2,
                        s.dx3, s.dy3, s.vx3, s.vy3,
                        s.accion
                    ])
        except Exception as e:
            return f"Error al guardar CSV: {e}"

        return f"CSV guardado en datos_mlp.csv ({len(self.datos_modelo)} filas)."

    def graficar_datos_2d(self) -> str:
        """
        Grafica la posición relativa de la bala perseguidora (dx1 vs dy1)
        coloreada por la acción (0-8).
        """
        if not self.datos_modelo:
            return "No hay datos para graficar."

        xs = [s.dx1 for s in self.datos_modelo]
        ys = [s.dy1 for s in self.datos_modelo]
        cs = [s.accion for s in self.datos_modelo]

        fig_num = plt.figure("Datos MLP - 2D", figsize=(8, 6)).number
        plt.figure(fig_num)
        plt.clf()

        ax = plt.gca()
        sc = ax.scatter(xs, ys, c=cs, cmap="tab10", alpha=0.7, edgecolors="k", s=30)
        plt.colorbar(sc, ax=ax, label="Acción (0=Quieto, 1-8=Direcciones)")
        ax.set_xlabel("Distancia relativa X bala perseguidora (dx1)")
        ax.set_ylabel("Distancia relativa Y bala perseguidora (dy1)")
        ax.set_title("Datos entrenamiento MLP - 2D")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show(block=False)
        plt.draw()

        return "Mostrando gráfica 2D interactiva."

    def graficar_datos_3d(self) -> str:
        if not self.datos_modelo:
            return "No hay datos para graficar."

        xs = [s.dx1 for s in self.datos_modelo]
        ys = [s.dy1 for s in self.datos_modelo]
        zs = list(range(len(self.datos_modelo)))
        cs = [s.accion for s in self.datos_modelo]

        fig = plt.figure("Datos MLP - 3D", figsize=(8, 6))
        plt.clf()

        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(xs, ys, zs, c=cs, cmap="tab10", alpha=0.7, edgecolors="k", s=30)
        plt.colorbar(sc, ax=ax, label="Acción (0-8)")
        ax.set_xlabel("dx1 (Bala perseguidora)")
        ax.set_ylabel("dy1 (Bala perseguidora)")
        ax.set_zlabel("Índice (tiempo)")
        ax.set_title("Datos entrenamiento MLP - 3D")
        plt.tight_layout()
        plt.show(block=False)
        plt.draw()

        return "Mostrando gráfica 3D interactiva."

    # ----------------- movimiento jugador (WASD) -----------------
    def obtener_accion_teclado(self) -> int:
        keys = pygame.key.get_pressed()
        arriba = keys[pygame.K_w]
        abajo = keys[pygame.K_s]
        izq = keys[pygame.K_a]
        der = keys[pygame.K_d]

        # Cancelar teclas opuestas
        if arriba and abajo:
            arriba = abajo = False
        if izq and der:
            izq = der = False

        if arriba and izq:
            return 5
        if arriba and der:
            return 6
        if abajo and izq:
            return 7
        if abajo and der:
            return 8
        if arriba:
            return 1
        if abajo:
            return 2
        if izq:
            return 3
        if der:
            return 4
        return 0

    def mover_jugador(self, accion: int) -> None:
        vx, vy = ACCION_A_VECTOR.get(accion, (0.0, 0.0))
        self.jugador.x += int(round(vx * self.player_speed))
        self.jugador.y += int(round(vy * self.player_speed))

        # Limitar dentro de la pantalla
        self.jugador.x = max(0, min(self.w - self.jugador.width, self.jugador.x))
        self.jugador.y = max(0, min(self.h - self.jugador.height, self.jugador.y))

    # ----------------- física de las 3 balas -----------------
    def _actualizar_balas(self) -> None:
        # 1. Bala perseguidora: sigue al jugador continuamente y solo se reinicia al morir
        dx = self.jugador.centerx - self.bala_pers.centerx
        dy = self.jugador.centery - self.bala_pers.centery
        dist = math.hypot(dx, dy)
        if dist > 0:
            self.vx1 = (dx / dist) * self.bala_pers_speed
            self.vy1 = (dy / dist) * self.bala_pers_speed
        else:
            self.vx1, self.vy1 = 0.0, 0.0

        self.pos1_x += self.vx1
        self.pos1_y += self.vy1
        self.bala_pers.x = int(self.pos1_x)
        self.bala_pers.y = int(self.pos1_y)

        # 2. Bala lateral 1: cruza de lado a lado con ángulo leve
        self.pos2_x += self.vx2
        self.pos2_y += self.vy2
        self.bala_lat1.x = int(self.pos2_x)
        self.bala_lat1.y = int(self.pos2_y)

        if (
            self.bala_lat1.right < 0
            or self.bala_lat1.left > self.w
            or self.bala_lat1.bottom < 0
            or self.bala_lat1.top > self.h
        ):
            self._spawn_bala_lateral(2)

        # 3. Bala lateral 2: cruza de lado a lado con ángulo leve
        self.pos3_x += self.vx3
        self.pos3_y += self.vy3
        self.bala_lat2.x = int(self.pos3_x)
        self.bala_lat2.y = int(self.pos3_y)

        if (
            self.bala_lat2.right < 0
            or self.bala_lat2.left > self.w
            or self.bala_lat2.bottom < 0
            or self.bala_lat2.top > self.h
        ):
            self._spawn_bala_lateral(3)

    # ----------------- datos / ML -----------------
    def _extraer_features(self) -> List[float]:
        jx = self.jugador.centerx / float(self.w)
        jy = self.jugador.centery / float(self.h)

        # Distancias relativas normalizadas (bala - jugador)
        dx1 = (self.bala_pers.centerx - self.jugador.centerx) / float(self.w)
        dy1 = (self.bala_pers.centery - self.jugador.centery) / float(self.h)

        dx2 = (self.bala_lat1.centerx - self.jugador.centerx) / float(self.w)
        dy2 = (self.bala_lat1.centery - self.jugador.centery) / float(self.h)

        dx3 = (self.bala_lat2.centerx - self.jugador.centerx) / float(self.w)
        dy3 = (self.bala_lat2.centery - self.jugador.centery) / float(self.h)

        return [
            jx, jy,
            dx1, dy1, self.vx1, self.vy1,
            dx2, dy2, self.vx2, self.vy2,
            dx3, dy3, self.vx3, self.vy3,
        ]

    def registrar_decision_manual(self, accion: int) -> None:
        feats = self._extraer_features()
        self.datos_modelo.append(Sample(*feats, accion=accion))

    def entrenar_modelo(self) -> Tuple[bool, str]:
        samples = list(self.datos_modelo)
        if len(samples) < 120:
            return False, "Necesitas más datos (>= 120 frames). Juega en MANUAL."

        X = [
            [
                s.jx, s.jy,
                s.dx1, s.dy1, s.vx1, s.vy1,
                s.dx2, s.dy2, s.vx2, s.vy2,
                s.dx3, s.dy3, s.vx3, s.vy3,
            ]
            for s in samples
        ]
        y = [s.accion for s in samples]
        clases = sorted(set(y))

        if len(clases) < 2:
            self._reset_modelo()
            self.clase_unica = int(clases[0])
            self.modelo_entrenado = True
            return True, f"Modelo trivial entrenado: siempre acción {self.clase_unica} ({NOMBRES_ACCION[self.clase_unica]})."

        conteos = [y.count(c) for c in clases]
        strat = y if min(conteos) >= 2 else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=strat
        )
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        clf = MLPClassifier(
            hidden_layer_sizes=(200), #Tamaño de las capas ocultas
            activation="relu", #Función de activación ReLU, Ayuda a capturar relaciones no lineales
            solver="adam", # Optimizador Adam, eficiente para grandes conjuntos de datos
            max_iter=1000, # Número máximo de iteraciones para el entrenamiento
            random_state=42, # Semilla para reproducibilidad
        )
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)

        self._reset_modelo()
        self.scaler = scaler
        self.modelo = clf
        self.modelo_entrenado = True
        return True, f"MLP entrenado (14 entradas -> 9 clases). Accuracy test ≈ {acc:.3f}"

    def decision_auto_mover(self) -> int:
        if not self.modelo_entrenado:
            return 0

        if self.clase_unica is not None and self.modelo is None:
            self.ultima_accion_pred = self.clase_unica
            return self.clase_unica

        if self.modelo is None or self.scaler is None:
            return 0

        X = [self._extraer_features()]
        Xs = self.scaler.transform(X)
        pred = int(self.modelo.predict(Xs)[0])
        self.ultima_accion_pred = pred
        return pred

    # ----------------- menú -----------------
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("MENÚ - ESQUIVA 3 BALAS (WASD + MLP)", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(60 * self.scale)))

        opciones = [
            "M - Manual con WASD (reinicia dataset y borra modelo)",
            "A - Auto (usa MLP entrenado)",
            "T - Entrenar MLP",
            "C - Exportar datos a CSV",
            "Q - Salir",
        ]
        x0 = int(80 * self.scale)
        y = int(140 * self.scale)
        line_h = self.fuente.get_linesize()
        pad = max(6, int(6 * self.scale))
        for op in opciones:
            t = self.fuente.render(op, True, self.BLANCO)
            self.pantalla.blit(t, (x0, y))
            y += line_h + pad

        y += int(8 * self.scale)
        estado = [
            f"Memoria: {len(self.datos_modelo)} frames | Modelo: {'sí' if self.modelo_entrenado else 'no'}",
            f"Resolución: {self.w}x{self.h} | Controles: W/A/S/D | ESC/P: Menú",
        ]
        for line in estado:
            t = self.fuente_chica.render(line, True, self.GRIS)
            self.pantalla.blit(t, (x0, y))
            y += self.fuente_chica.get_linesize()

        if msg:
            mm = self.fuente_chica.render(msg, True, self.AMARILLO)
            self.pantalla.blit(mm, (x0, y + int(12 * self.scale)))

        pygame.display.flip()

    def mostrar_menu(self) -> None:
        msg = ""
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                    break
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        self.modo_auto = False
                        self.datos_modelo.clear()
                        self._reset_modelo()
                        self._reset_estado_juego()
                        esperando = False
                        break
                    if e.key == pygame.K_a:
                        if not self.modelo_entrenado:
                            msg = "Primero entrena el MLP (T) en esta sesión."
                        else:
                            self.modo_auto = True
                            self._reset_estado_juego()
                            esperando = False
                            break
                    if e.key == pygame.K_t:
                        ok, info = self.entrenar_modelo()
                        msg = info if ok else f"Error: {info}"
                    if e.key == pygame.K_c:
                        msg = self.exportar_datos_csv()
                    if e.key == pygame.K_g:
                        msg = self.graficar_datos_2d()
                    if e.key == pygame.K_f:
                        self._toggle_fullscreen()
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False
                        return

    # ----------------- render / loop -----------------
    def _update_frame(self) -> None:
        self.fondo_x1 -= self.fondo_speed
        self.fondo_x2 -= self.fondo_speed
        if self.fondo_x1 <= -self.w:
            self.fondo_x1 = self.w
        if self.fondo_x2 <= -self.w:
            self.fondo_x2 = self.w
        self.pantalla.blit(self.fondo_img, (self.fondo_x1, 0))
        self.pantalla.blit(self.fondo_img, (self.fondo_x2, 0))

        self.frame_count += 1
        if self.frame_count >= self.frame_speed:
            self.current_frame = (self.current_frame + 1) % len(self.jugador_frames)
            self.frame_count = 0

        self.pantalla.blit(self.jugador_frames[self.current_frame], (self.jugador.x, self.jugador.y))

        # Actualizar y dibujar las 3 balas
        self._actualizar_balas()
        self.pantalla.blit(self.bala_pers_img, (self.bala_pers.x, self.bala_pers.y))
        self.pantalla.blit(self.bala_img, (self.bala_lat1.x, self.bala_lat1.y))
        self.pantalla.blit(self.bala_img, (self.bala_lat2.x, self.bala_lat2.y))

        # Detección de colisión con colliderect contra cualquiera de las 3 balas
        if (
            self.jugador.colliderect(self.bala_pers)
            or self.jugador.colliderect(self.bala_lat1)
            or self.jugador.colliderect(self.bala_lat2)
        ):
            self._reset_estado_juego()

        # Info del modelo en pantalla
        if self.modelo_entrenado and self.modo_auto and self.ultima_accion_pred is not None:
            nombre = NOMBRES_ACCION.get(self.ultima_accion_pred, str(self.ultima_accion_pred))
            txt = self.fuente_chica.render(
                f"AUTO | Acción MLP: {self.ultima_accion_pred} ({nombre})", True, self.AMARILLO
            )
            self.pantalla.blit(txt, (10, 10))
        elif not self.modo_auto:
            txt = self.fuente_chica.render(
                f"MANUAL | Frames grabados: {len(self.datos_modelo)}", True, self.BLANCO
            )
            self.pantalla.blit(txt, (10, 10))

    def loop(self) -> None:
        reloj = pygame.time.Clock()
        self.mostrar_menu()

        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_q:
                        self.corriendo = False
                    elif e.key in (pygame.K_ESCAPE, pygame.K_p):
                        self._reset_estado_juego()
                        self.mostrar_menu()
                    elif e.key == pygame.K_f:
                        self._toggle_fullscreen()

            if not self.corriendo:
                break

            if self.modo_auto:
                accion = self.decision_auto_mover()
                self.mover_jugador(accion)
            else:
                accion = self.obtener_accion_teclado()
                # Registramos estado actual ANTES de aplicar el desplazamiento de este frame
                self.registrar_decision_manual(accion)
                self.mover_jugador(accion)

            self._update_frame()
            pygame.display.flip()
            reloj.tick(45)

        pygame.quit()


def main() -> None:
    Juego().loop()


if __name__ == "__main__":
    main()