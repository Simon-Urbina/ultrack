"""Seguimiento de una cámara que panea y hace zoom desde un punto fijo.

Si la cámara solo gira y hace zoom, dos cuadros cualesquiera se relacionan por una homografía. Con eso se
llevan todos los frames a un mismo plano de referencia, llamado mapa, y basta calibrar ese plano una vez:

  frame --(to_ref, cambia en cada frame)--> mapa --(una sola por mapa)--> metros

Entre frames vecinos se usa flujo óptico, que es rápido pero acumula error. Por eso se guardan cuadros clave y
cada RELOC_EVERY frames se vuelve a ubicar el actual contra ellos, lo que corrige la deriva. Tras un corte se
hace lo mismo: si la nueva toma se parece a un cuadro clave se recupera la posición. Si no se parece a ninguno
durante NEW_MAP_AFTER frames (otra cámara, repeticiones, jugadas de otro partido) se abre un mapa nuevo.

En un fundido el flujo óptico pasa de una cámara a otra sin romperse. Por eso la posición caduca si pasan
UNVERIFIED_MAX frames sin confirmarla contra un cuadro clave, y discard dice cuántos frames anteriores no valen.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_W = 960            # ancho al que se trabaja; las homografías se devuelven en píxeles del frame original
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.5  # flujo óptico: en un corte los puntos no siguen un movimiento común
MAX_STRETCH = 3.0       # dos vistas de la misma cámara a 70° una de otra se deforman menos que esto
MAX_ZOOM = 6.0          # cuánto puede cambiar el tamaño de una vista a otra de la misma cámara
RELOC_EVERY = 30
UNVERIFIED_MAX = 60     # 1 s a 60 fps
NEW_KEY_OVERLAP = 0.6   # se crea un cuadro clave cuando el más parecido cubre menos de esto
MAX_KEYS_TRIED = 4
LOST_RETRY = 5          # sin ubicar, se compara contra todos los cuadros clave cada tantos frames
NEW_MAP_AFTER = 15
OVERLAY_FREQ = 0.5      # el marcador desaparece en repeticiones y pausas


@dataclass(eq=False)
class _Key:
    points: np.ndarray       # (N, 2)
    descriptors: np.ndarray
    to_ref: np.ndarray
    map_id: int


def _stretch(h: np.ndarray, at: np.ndarray) -> float:
    """Cuánto más estira h en una dirección que en la otra alrededor de un punto; inf si voltea la imagen o la aplasta."""
    x, y, w = h @ [*at, 1.0]
    jac = (h[:2, :2] * w - np.outer([x, y], h[2, :2])) / w**2
    big, small = np.linalg.svd(jac, compute_uv=False)
    real = np.linalg.det(jac) > 0 and 1 / MAX_ZOOM < np.sqrt(big * small) < MAX_ZOOM
    return float(big / small) if real else np.inf


def _ransac(src: np.ndarray, dst: np.ndarray, min_ratio: float) -> np.ndarray | None:
    if len(src) < MIN_INLIERS:
        return None
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if h is None or mask.sum() < max(MIN_INLIERS, min_ratio * len(src)):
        return None
    # Con pocas coincidencias casuales RANSAC aplasta la imagen sobre una línea, algo que ninguna cámara hace.
    return h if _stretch(h, src[mask.ravel() == 1].reshape(-1, 2).mean(axis=0)) < MAX_STRETCH else None


def overlay_mask(frames: list[np.ndarray]) -> np.ndarray:
    """Zonas con gráficos de la transmisión (marcador, logos), a WORK_W de ancho; 255 = gráfico.

    Son los píxeles que casi no cambian entre muestras de momentos distintos y forman bordes nítidos en la imagen
    mediana (el pasto tampoco cambia mucho, pero no tiene bordes). Hay que ignorarlos: como siempre están en el
    mismo lugar, dos tomas distintas parecerían la misma.
    """
    grays = []
    for f in frames:
        s = WORK_W / f.shape[1]
        grays.append(cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    stack = np.stack(grays)
    median = np.median(stack, axis=0).astype(np.uint8)
    steady = np.mean(np.abs(stack.astype(np.int16) - median) < 12, axis=0) > OVERLAY_FREQ
    edges = cv2.dilate(cv2.Canny(median, 80, 160), np.ones((3, 3), np.uint8)) > 0
    fixed = (edges & steady).astype(np.uint8) * 255
    fixed = cv2.morphologyEx(fixed, cv2.MORPH_CLOSE, np.ones((15, 31), np.uint8))
    fixed = cv2.morphologyEx(fixed, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))  # quita coincidencias sueltas
    return cv2.dilate(fixed, np.ones((15, 15), np.uint8))


class CameraTracker:
    """update() devuelve la homografía frame -> mapa (el número está en map_id), o None si no se pudo ubicar."""

    def __init__(self, overlay: np.ndarray | None = None):
        """overlay: resultado de overlay_mask()."""
        self.overlay = overlay
        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.keys: list[_Key] = []
        self.prev: np.ndarray | None = None
        self.to_ref: np.ndarray | None = None
        self.map_id = -1
        self.cut = False           # True si este frame no continúa la toma anterior
        self.discard = 0           # frames previos a este cuya posición resultó no ser fiable
        self._anchor: _Key | None = None   # último cuadro clave que confirmó la posición
        self._since_reloc = 0
        self._lost = 0

    def update(self, frame: np.ndarray, people: np.ndarray | None = None) -> np.ndarray | None:
        """people: cajas xyxy en píxeles del frame; se ignoran porque se mueven por su cuenta."""
        s = WORK_W / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8) if self.overlay is None else 255 - self.overlay
        for x1, y1, x2, y2 in (np.asarray(people) * s).astype(int) if people is not None else ():
            mask[max(y1, 0): y2 + 1, max(x1, 0): x2 + 1] = 0

        step = self._flow(gray) if self.prev is not None else None  # actual -> anterior
        self.cut = self.prev is not None and step is None
        self.to_ref = self.to_ref @ step if step is not None and self.to_ref is not None else None
        self._since_reloc += 1
        self.discard = 0
        if self.to_ref is not None:
            self._lost = 0
            # También al alejarse del último cuadro clave, para guardar otro mientras todavía se parecen.
            due = self._since_reloc >= RELOC_EVERY or self._overlap(
                np.linalg.inv(self._anchor.to_ref) @ self.to_ref, gray.shape) < NEW_KEY_OVERLAP
            if due and self._since_reloc % LOST_RETRY == 0:
                self._relocate(gray, mask)
            if self._since_reloc >= UNVERIFIED_MAX:
                self.to_ref, self.cut, self.discard = None, True, self._since_reloc - 1
        if self.to_ref is None:
            if self.cut or self._lost % LOST_RETRY == 0 or self._lost >= NEW_MAP_AFTER:
                self._relocate(gray, mask)
            self._lost += 1

        self.prev = gray
        self.prev_mask = mask
        if self.to_ref is None:
            return None
        self.to_ref = self.to_ref / self.to_ref[2, 2]
        scale = np.diag([s, s, 1.0])
        return np.linalg.inv(scale) @ self.to_ref @ scale

    @property
    def key_idx(self) -> int:
        """Cuadro clave respecto al que se ubicó el último frame; lo usa refine.key_corrections()."""
        return -1 if self.to_ref is None else self.keys.index(self._anchor)

    def _flow(self, gray: np.ndarray) -> np.ndarray | None:
        p0 = cv2.goodFeaturesToTrack(self.prev, 400, 0.01, 12, mask=self.prev_mask)
        if p0 is None:
            return None
        p1, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
        ok = ok.ravel() == 1
        return _ransac(p1[ok], p0[ok], MIN_INLIER_RATIO)

    def _relocate(self, gray: np.ndarray, mask: np.ndarray) -> None:
        kps, desc = self.sift.detectAndCompute(gray, mask)
        if desc is None or len(kps) < MIN_INLIERS:
            return
        pts = np.float32([k.pt for k in kps])
        found, overlap = None, 0.0
        for key in self._candidates(gray.shape):
            pairs = [m for m in self.matcher.knnMatch(desc, key.descriptors, k=2) if len(m) == 2]
            good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
            h = _ransac(pts[[m.queryIdx for m in good]], key.points[[m.trainIdx for m in good]], 0.3) if good else None
            if h is not None:
                found, overlap = key.to_ref @ h, self._overlap(h, gray.shape)
                break
        if found is not None:
            self.to_ref, self.map_id, self._anchor = found, key.map_id, key
        elif self.to_ref is None and (not self.keys or self._lost >= NEW_MAP_AFTER):
            self.to_ref, self.map_id = np.eye(3), 1 + max((k.map_id for k in self.keys), default=-1)
        else:
            return  # sin confirmar: no se guarda, porque un cuadro clave mal ubicado arrastra a los siguientes
        self._since_reloc = 0
        if overlap < NEW_KEY_OVERLAP:
            self._anchor = _Key(pts, desc, self.to_ref / self.to_ref[2, 2], self.map_id)
            self.keys.append(self._anchor)

    def _candidates(self, shape: tuple[int, int]) -> list[_Key]:
        """Los cuadros clave más cercanos a la posición estimada; todos si la posición se perdió."""
        if self.to_ref is None:
            return self.keys[::-1]
        order = sorted((k for k in self.keys if k.map_id == self.map_id), key=lambda k: -self._overlap(np.linalg.inv(k.to_ref) @ self.to_ref, shape))
        return order[:MAX_KEYS_TRIED]

    @staticmethod
    def _overlap(h: np.ndarray, shape: tuple[int, int]) -> float:
        """Fracción del frame que cae dentro del otro cuadro al proyectarlo con h."""
        hh, w = shape
        gx, gy = np.meshgrid(np.linspace(0, w, 12), np.linspace(0, hh, 8))
        q = h @ np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = q[0] / q[2], q[1] / q[2]
        return float(np.mean((q[2] * h[2, 2] > 0) & (x >= 0) & (x <= w) & (y >= 0) & (y <= hh)))
