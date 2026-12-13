"""Corrección global de los cuadros clave de CameraTracker, una vez terminado el video.

El seguimiento ubica cada cuadro clave respecto a otro anterior, así que el error crece con cada eslabón y en
paneos amplios llega a cientos de píxeles. Aquí se ajustan todos a la vez, con todas las coincidencias entre
ellos y el modelo real de la cámara: distancia focal y giro por cuadro, 4 números en lugar de los 8 de una
homografía libre.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ultimate_cv.calibration.camera import WORK_W, CameraTracker, _Key, _ransac

PAIR_POINTS = 40        # puntos por pareja de cuadros: de sobra para 4 incógnitas, y el ajuste sigue siendo rápido
MIN_PAIR_RATIO = 0.5
STUCK_PX = 10.0         # a WORK_W de ancho: un cuadro con más error típico que esto quedó atascado
MAX_REPLACE = 5
LOG_FOCAL = np.log(np.array([0.2, 50]) * WORK_W)  # fuera de esto no hay lente real y las matrices no se pueden invertir

Pair = tuple[int, int, np.ndarray, np.ndarray, np.ndarray]  # i, j, puntos en i, puntos en j, homografía i -> j


def _pairs(keys: list[_Key], center: np.ndarray) -> list[Pair]:
    matcher, rng, out = cv2.BFMatcher(cv2.NORM_L2), np.random.default_rng(0), []
    for i, j in itertools.combinations(range(len(keys)), 2):
        a, b = keys[i], keys[j]
        good = [m[0] for m in matcher.knnMatch(a.descriptors, b.descriptors, k=2)
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if not good:
            continue
        p = a.points[[m.queryIdx for m in good]] - center
        q = b.points[[m.trainIdx for m in good]] - center
        h = _ransac(p.astype(np.float32), q.astype(np.float32), MIN_PAIR_RATIO)
        if h is None:
            continue
        ok = np.flatnonzero(np.linalg.norm(_apply(h, p) - q, axis=1) < 3)
        ok = rng.permutation(ok)[:PAIR_POINTS]
        out.append((i, j, p[ok].astype(float), q[ok].astype(float), h))
    return out


def _apply(h: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:]


def _errors(to_ref: list[np.ndarray], pairs: list[Pair]) -> np.ndarray:
    return np.concatenate([np.linalg.norm(_apply(np.linalg.inv(to_ref[j]) @ to_ref[i], p) - q, axis=1)
                           for i, j, p, q, _ in pairs])


def _k(f: float) -> np.ndarray:
    return np.diag([f, f, 1.0])


def _split(m: np.ndarray) -> tuple[float, np.ndarray]:
    """Focal y giro de una matriz píxel -> dirección: sus columnas son las de un giro, salvo por la focal."""
    f = np.linalg.norm(m[:, 2]) / np.sqrt((m[:, 0] @ m[:, 0] + m[:, 1] @ m[:, 1]) / 2)
    u, _, vt = np.linalg.svd(m @ _k(f) * np.sign(np.linalg.det(m)))
    return f, u @ vt


def _propagate(n: int, pairs: list[Pair], known: dict[int, np.ndarray]) -> np.ndarray | None:
    """Focal y giro de cada cuadro (n, 4): parte de los conocidos y sigue por las parejas con más coincidencias."""
    links: dict[int, list] = {i: [] for i in range(n)}
    for i, j, p, _, h in pairs:
        links[i].append((len(p), j, h))
        links[j].append((len(p), i, np.linalg.inv(h)))
    focal = {i: np.exp(x[0]) for i, x in known.items()}
    rot, queue = {i: cv2.Rodrigues(x[1:])[0] for i, x in known.items()}, list(known)
    while queue:
        a = queue.pop(0)
        for _, b, h in sorted(links[a], key=lambda x: -x[0]):  # h: a -> b
            if b in rot:
                continue
            focal[b], turn = _split(np.linalg.inv(_k(focal[a])) @ np.linalg.inv(h))
            rot[b] = rot[a] @ turn
            queue.append(b)
    if len(rot) < n:
        return None
    return np.array([[np.log(focal[i]), *cv2.Rodrigues(rot[i])[0].ravel()] for i in range(n)])


def to_rays(params: np.ndarray) -> list[np.ndarray]:
    """Matriz píxel -> dirección de cada cuadro."""
    return [cv2.Rodrigues(r[1:])[0] @ np.linalg.inv(_k(np.exp(np.clip(r[0], *LOG_FOCAL)))) for r in params]


def _to_refs(params: np.ndarray, root: int) -> list[np.ndarray]:
    world = to_rays(params)
    back = np.linalg.inv(world[root])
    return [back @ w for w in world]


def _solve(n: int, pairs: list[Pair], root: int) -> np.ndarray | None:
    """Focal y giro de cada cuadro (n, 4), o None si no están todos conectados."""
    def residuals(x: np.ndarray) -> np.ndarray:
        refs = _to_refs(x.reshape(-1, 4), root)
        with np.errstate(all="ignore"):
            r = np.concatenate([(_apply(np.linalg.inv(refs[j]) @ refs[i], p) - q).ravel() for i, j, p, q, _ in pairs])
        return np.clip(np.nan_to_num(r, nan=1e3), -1e3, 1e3)

    starts = [x for f in np.geomspace(0.6, 8, 14) * WORK_W
              if (x := _propagate(n, pairs, {root: np.array([np.log(f), 0, 0, 0])})) is not None]
    if not starts:
        return None
    start = min(starts, key=lambda x: np.median(np.abs(residuals(x.ravel()))))
    sparsity, row = lil_matrix((sum(2 * len(p) for _, _, p, _, _ in pairs), 4 * n), dtype=int), 0
    for i, j, p, _, _ in pairs:
        for k in (i, j):
            sparsity[row: row + 2 * len(p), 4 * k: 4 * k + 4] = 1
        row += 2 * len(p)
    best, best_err = None, np.inf
    for _ in range(MAX_REPLACE):
        x = least_squares(residuals, start.ravel(), jac_sparsity=sparsity, loss="soft_l1", f_scale=1.5,
                          x_scale="jac", max_nfev=60).x.reshape(-1, 4)
        refs = _to_refs(x, root)
        err = [np.median(_errors(refs, [p])) for p in pairs]
        if np.mean(err) < best_err:
            best, best_err = x, np.mean(err)
        # Un cuadro que arranca muy lejos se queda atascado: se recoloca desde un vecino bien ajustado y se repite.
        good = {i: x[i] for i in range(n)
                if np.median([e for e, p in zip(err, pairs) if i in p[:2]]) < STUCK_PX}
        if len(good) == n or not good:
            break
        start = _propagate(n, pairs, good)
    return best


def key_corrections(tracker: CameraTracker, frame_size: tuple[int, int]) -> list[np.ndarray]:
    """Por cada cuadro clave, la matriz C tal que C @ (homografía devuelta por update()) es la corregida.

    Si un mapa no mejora (pocas vistas, o una cámara que se desplaza, como un dron) su C es la identidad.
    """
    w, h = frame_size
    s = WORK_W / w
    center = np.array([WORK_W / 2, h * s / 2])
    shift = np.array([[1, 0, -center[0]], [0, 1, -center[1]], [0, 0, 1.0]])
    to_work = np.diag([s, s, 1.0])
    out = [np.eye(3) for _ in tracker.keys]
    for map_id in {k.map_id for k in tracker.keys}:
        idx = [i for i, k in enumerate(tracker.keys) if k.map_id == map_id]
        if len(idx) < 3:
            continue
        keys = [tracker.keys[i] for i in idx]
        pairs = _pairs(keys, center)
        old = [shift @ k.to_ref @ np.linalg.inv(shift) for k in keys]
        try:
            new = _solve(len(keys), pairs, 0) if pairs else None
        except (np.linalg.LinAlgError, ValueError) as e:  # un mapa que no se deja ajustar no debe perder los demás
            print(f"Mapa {map_id}: sin corregir ({e})", flush=True)
            continue
        if new is None:
            continue
        new = _to_refs(new, 0)
        before, after = np.percentile(_errors(old, pairs), 90), np.percentile(_errors(new, pairs), 90)
        print(f"Mapa {map_id}: {len(keys)} cuadros clave, error p90 de {before / s:.1f} a {after / s:.1f} px"
              f"{'' if after < before else ' (no mejora, se deja igual)'}", flush=True)
        if after < before:
            for i, o, n in zip(idx, old, new):
                out[i] = np.linalg.inv(shift @ to_work) @ n @ np.linalg.inv(o) @ shift @ to_work
    return out
