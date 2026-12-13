"""Une vistas sueltas de una misma cámara fija en un solo mapa de direcciones (lo usa unir_mapas.py).

Una vista es (puntos, descriptores): puntos SIFT a WORK_W de ancho respecto al centro de la imagen y descriptores
normalizados en la GPU. El resultado de cada una es la matriz 3x3 que lleva sus píxeles a una dirección en el mundo.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

from ultimate_cv.calibration.camera import _ransac
from ultimate_cv.calibration.refine import PAIR_POINTS, _apply, _solve, _split, to_rays

MIN_RATIO = 0.3
MAX_RATIO = 0.8      # qué tan por debajo del segundo mejor descriptor debe estar el mejor
MIN_POINTS = 40
LINKS = 8            # parejas más fuertes por vista: con todas el ajuste tarda mucho y no mejora
MAX_VIEW_ERR = 3.0   # píxeles a WORK_W
MAX_LOCATE_ERR = 2.0
MAX_JUMP = 3.0       # píxeles del video: más que esto respecto a los pasos vecinos es una corrección del seguimiento, no un paneo
MAX_GAP = 60.0       # si al llegar a la siguiente ancla el desacuerdo es mayor, ese tramo no es fiable

View = tuple[np.ndarray, torch.Tensor]
Match = tuple[np.ndarray, np.ndarray, np.ndarray]  # puntos en a, puntos en b, homografía a -> b


def match(a: View, b: View) -> Match | None:
    top = (a[1] @ b[1].T).topk(2, dim=1)
    dist = (2 - 2 * top.values.float()).clamp(min=0).sqrt()
    good = (dist[:, 0] < MAX_RATIO * dist[:, 1]).nonzero().ravel()
    if len(good) < MIN_POINTS:
        return None
    p, q = a[0][good.cpu().numpy()], b[0][top.indices[good, 0].cpu().numpy()]
    h = _ransac(p, q, MIN_RATIO)
    if h is None:
        return None
    ok = np.linalg.norm(_apply(h, p) - q, axis=1) < 3
    return (p[ok].astype(float), q[ok].astype(float), h) if ok.sum() >= MIN_POINTS else None


def _largest_group(n: int, pairs: list) -> list[int]:
    group = list(range(n))
    for i, j, *_ in pairs:
        a, b = group[i], group[j]
        group = [a if g == b else g for g in group]
    best = max(set(group), key=group.count)
    return [i for i, g in enumerate(group) if g == best]


def fit_views(views: list[View]) -> dict[int, np.ndarray]:
    """Dirección de cada vista del grupo más grande que encaja entre sí; las demás son de otra cámara."""
    rng, pairs = np.random.default_rng(0), []
    for i, j in itertools.combinations(range(len(views)), 2):
        if (m := match(views[i], views[j])) is not None:
            pick = rng.permutation(len(m[0]))[:PAIR_POINTS]
            pairs.append((len(m[0]), (i, j, m[0][pick], m[1][pick], m[2])))
    pairs.sort(key=lambda x: -x[0])
    used, keep = [0] * len(views), []
    for _, p in pairs:
        if min(used[p[0]], used[p[1]]) < LINKS:
            keep.append(p)
            used[p[0]] += 1
            used[p[1]] += 1
    members = _largest_group(len(views), keep)
    while True:
        index = {v: k for k, v in enumerate(members)}
        own = [(index[i], index[j], p, q, h) for i, j, p, q, h in keep if i in index and j in index]
        links = np.bincount([x for i, j, *_ in own for x in (i, j)], minlength=len(members))
        params = _solve(len(members), own, int(links.argmax()))
        if params is None:
            raise ValueError("Las vistas no encajan entre sí")
        refs = to_rays(params)
        err = [np.median(np.linalg.norm(_apply(np.linalg.inv(refs[j]) @ refs[i], p) - q, axis=1)) for i, j, p, q, _ in own]
        bad = {k for k in range(len(members)) if np.median([e for e, o in zip(err, own) if k in o[:2]]) > MAX_VIEW_ERR}
        print(f"Vistas: {len(members)}, parejas: {len(own)}, error mediano {np.median(err):.2f}, peor décima {np.percentile(err, 90):.2f}, "
              f"descartadas {len(bad)}", flush=True)
        if not bad:
            return dict(zip(members, refs))
        left = {members[k] for k in range(len(members)) if k not in bad}
        keep = [p for p in keep if p[0] in left and p[1] in left]
        members = [m for m in _largest_group(len(views), keep) if m in left]


def spread(world: dict[int, np.ndarray], limit: int = 60) -> list[int]:
    """Vistas repartidas por todo el paneo y el zoom, para no comparar cada ancla con todas."""
    keys = list(world)
    feats = []
    for k in keys:
        ray = world[k] @ [0, 0, 1.0]
        edge = world[k] @ [400, 0, 1.0]
        feats.append([*(ray / np.linalg.norm(ray)), np.linalg.norm(np.cross(ray, edge)) / np.linalg.norm(ray) / np.linalg.norm(edge)])
    feats = np.array(feats)
    chosen = [0]
    dist = np.linalg.norm(feats - feats[0], axis=1)
    while len(chosen) < min(limit, len(keys)):  # siempre la más alejada de las ya elegidas
        chosen.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(feats - feats[chosen[-1]], axis=1))
    return [keys[i] for i in chosen]


def locate(matches: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray | None:
    """Matriz píxel -> dirección de un cuadro, a partir de (puntos suyos, puntos en la vista, homografía, matriz de la vista)."""
    if not matches:
        return None
    px = np.vstack([p for p, *_ in matches])
    rays = np.vstack([np.c_[q, np.ones(len(q))] @ w.T for _, q, _, w in matches])
    f, rot = _split(matches[0][3] @ matches[0][2])
    start = np.array([np.log(f), *cv2.Rodrigues(rot)[0].ravel()])

    def residuals(x: np.ndarray) -> np.ndarray:
        q = rays @ np.linalg.inv(to_rays([x])[0]).T
        with np.errstate(all="ignore"):
            return np.clip(np.nan_to_num((q[:, :2] / q[:, 2:] - px).ravel(), nan=1e3), -1e3, 1e3)

    x = least_squares(residuals, start, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=30).x
    return to_rays([x])[0] if np.median(np.abs(residuals(x))) < MAX_LOCATE_ERR else None


def _steps(to_map: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Movimiento de cada frame al anterior: tal como se siguió, y sin los saltos que daba al corregir su posición."""
    steps = np.linalg.solve(to_map[:-1], to_map[1:])
    steps /= steps[:, 2:, 2:]
    moved = steps @ middle
    moved = moved[:, :2] / moved[:, 2:] - middle[:2]
    usual = np.stack([median_filter(moved[:, i], 9, mode="nearest") for i in (0, 1)], axis=1)
    good = np.flatnonzero(np.linalg.norm(moved - usual, axis=1) < MAX_JUMP)
    if not len(good):
        return steps, steps
    at = np.arange(len(steps))
    after = np.searchsorted(good, at).clip(1, max(len(good) - 1, 1)).clip(max=len(good) - 1)
    before = (after - 1).clip(min=0)
    return steps, steps[np.where(at - good[before] <= good[after] - at, good[before], good[after])]


def fill(runs: list[tuple[int, int]], anchors: dict[int, np.ndarray], to_map: np.ndarray,
         size: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Matriz de todos los frames a partir de las anclas y del movimiento seguido entre ellas; NaN si no se puede ubicar.

    anchors: píxel del video -> dirección. También devuelve, en píxeles, cuánto se desvía cada tramo al llegar a la ancla siguiente.
    """
    rays, gaps, middle = np.full((len(to_map), 3, 3), np.nan), [], np.array([*np.asarray(size) / 2, 1.0])

    def unit(m: np.ndarray) -> np.ndarray:
        return m / np.linalg.norm(m @ middle)

    def walk(start: np.ndarray, moves) -> list[np.ndarray]:
        out = [start]
        for m in moves:
            out.append(unit(out[-1] @ m))
        return out

    for a, b in runs:
        own = [k for k in sorted(anchors) if a <= k < b]
        if not own:
            continue
        for k in own:
            rays[k] = unit(anchors[k])
        if b - a < 2:
            continue
        options = _steps(to_map[a:b], middle)
        smooth = options[1]
        rays[a: own[0] + 1] = walk(rays[own[0]], np.linalg.inv(smooth[: own[0] - a])[::-1])[::-1]
        rays[own[-1]: b] = walk(rays[own[-1]], smooth[own[-1] - a:])
        for c, d in zip(own, own[1:]):
            best = None
            for steps in options:  # quitar los saltos a veces quita también correcciones buenas: se usa lo que mejor llega
                ahead = walk(rays[c], steps[c - a: d - a])
                q = np.linalg.inv(rays[d]) @ ahead[-1] @ middle
                gap = float(np.linalg.norm(q[:2] / q[2] - middle[:2]))
                if best is None or gap < best[0]:
                    best = gap, ahead, steps
            gap, ahead, steps = best
            gaps.append(gap)
            if gap >= MAX_GAP:
                continue
            back = walk(rays[d], np.linalg.inv(steps[c - a: d - a])[::-1])[::-1]
            for k in range(c + 1, d):  # el desacuerdo se reparte entre las dos anclas
                w = (k - c) / (d - c)
                rays[k] = unit((1 - w) * ahead[k - c] + w * back[k - c])
    return rays, gaps
