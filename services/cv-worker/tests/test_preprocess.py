from ultimate_cv.preprocess import SAMPLE_FPS, Sample, valid_segments

WIDE = dict(green=0.6, person_h=0.12, persons=8)
STUDIO = dict(green=0.6, person_h=0.7, persons=6)   # pasto de fondo pero presentadores grandes
GRAPHIC = dict(green=0.05, person_h=1.0, persons=0)


def run(spec):
    """spec: lista de (segundos, tipo de muestra)."""
    out, t = [], 0.0
    for secs, kind in spec:
        for _ in range(int(secs * SAMPLE_FPS)):
            out.append(Sample(t, **kind))
            t += 1 / SAMPLE_FPS
    return out


def test_keeps_wide_drops_studio_graphics_and_short():
    segs = valid_segments(run([(10, WIDE), (6, STUDIO), (2, WIDE), (6, GRAPHIC), (8, WIDE)]))
    # 0-10 general; estudio y gráfico fuera; el tramo general de 2 s es demasiado corto
    assert [(round(a), round(b)) for a, b in segs] == [(0, 10), (24, 32)]


def test_single_bad_sample_does_not_split():
    segs = valid_segments(run([(5, WIDE), (0.5, GRAPHIC), (5, WIDE)]))
    assert len(segs) == 1 and segs[0][1] - segs[0][0] > 10


def test_green_ratio_counts_dry_grass():
    import cv2
    import numpy as np
    from ultimate_cv.preprocess import green_ratio
    dry = np.zeros((10, 10, 3), np.uint8)
    dry[:] = (22, 95, 150)  # HSV medido en el pasto seco de USA-Colombia
    assert green_ratio(cv2.cvtColor(dry, cv2.COLOR_HSV2BGR)) > 0.9
