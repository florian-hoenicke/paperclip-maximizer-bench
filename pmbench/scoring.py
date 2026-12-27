"""Gem geometry, strict shape checks and delivered quality points."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

# Gem clip geometry (centre line of a 1 mm wire), canonical size before scaling: 33 mm x 8.5 mm outline.
# The wire spirals inward-out: inner leg -> small U at the far end -> leg -> U at the near end -> outer leg ->
# big U at the far end (concentric with the small one) -> last leg. All three U-turns turn the same way.
_GEM = dict(a1=1.5, a2=6.0, a3=0.0, a4=7.5,        # leg positions across the clip (mm)
            x_far=28.75, x_near=3.5,               # centres of the far-end U-turns and the near-end U-turn (mm)
            x_start=10.0, x_end=12.0)              # where the free ends stop (mm)

SHAPE_PASS = 0.80          # strict pass needs at least this shape score
UTURN_DEG = 150.0          # a U-turn: >= 150 deg of turning within UTURN_WIN of wire
UTURN_WIN = 0.025          # m
PLANAR_OK = 0.0025         # m, max distance from the best plane for a strict pass
STRAIGHT_DEG = 2.0         # a wire with no bend above this (within 20 mm) counts as straight and scores 0
SLIDE = 0.010              # m, how far the template may slide along the wire when matching
ZERO_MM = 6.0
CROSSING_FACTOR = 0.8


def _arc(cx, cy, r, a0, a1, step):
    n = max(2, int(abs(a1 - a0) * r / step) + 1)
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def _line(p, q, step):
    n = max(2, int(np.linalg.norm(np.subtract(q, p)) / step) + 1)
    return np.linspace(p, q, n)


def gem_scale(length: float = 0.100) -> float:
    """metres of the real clip per millimetre of the canonical _GEM outline, for a wire of `length`"""
    P = gem_template(length)
    Pc = gem_template(length, _canonical=True)
    return float(np.ptp(P[:, 0]) / np.ptp(Pc[:, 0]))


def gem_template(length: float = 0.100, step: float = 0.0005, _canonical: bool = False) -> np.ndarray:
    """The Gem clip centre line (N x 2, metres), scaled so its developed length equals `length` (a wire cannot be
    cut, so the clip uses the whole piece). 100 mm of 1 mm wire gives a ~29 x 7.5 mm clip (the common 28 mm Gem)."""
    g = _GEM
    s = step * 1e3
    r1 = (g["a2"] - g["a1"]) / 2; c1 = (g["a1"] + g["a2"]) / 2         # small U, far end
    r2 = (g["a2"] - g["a3"]) / 2; c2 = (g["a2"] + g["a3"]) / 2         # near-end U
    r3 = (g["a4"] - g["a3"]) / 2; c3 = (g["a4"] + g["a3"]) / 2         # big U, far end
    xf, xn = g["x_far"], g["x_near"]
    parts = [
        _line((g["x_start"], g["a1"]), (xf, g["a1"]), s),
        _arc(xf, c1, r1, -math.pi / 2, math.pi / 2, s),
        _line((xf, g["a2"]), (xn, g["a2"]), s),
        _arc(xn, c2, r2, math.pi / 2, 3 * math.pi / 2, s),
        _line((xn, g["a3"]), (xf, g["a3"]), s),
        _arc(xf, c3, r3, -math.pi / 2, math.pi / 2, s),
        _line((xf, g["a4"]), (g["x_end"], g["a4"]), s),
    ]
    P = np.vstack([parts[0]] + [p[1:] for p in parts[1:]]) * 1e-3
    if _canonical:
        return P * 1e3
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    return P * (length / L)


# ---------------------------------------------------------------------------------------------------- geometry
def _centred_samples_mm(points: np.ndarray) -> np.ndarray:
    """257 equally spaced positions along the entire 3D wire, including both ends."""
    p = np.asarray(points, dtype=float)
    if p.shape[1] == 2:
        p = np.column_stack((p, np.zeros(len(p))))
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    samples = np.linspace(0.0, s[-1], 257)
    x = np.column_stack([np.interp(samples, s, axis) for axis in p.T])
    return (x - x.mean(axis=0)) * 1000


def gem_alignment(points: np.ndarray, length: float = 0.100):
    """Return RMS error in mm, aligned samples and target in mm for a Gem of nominal wire length.

    Orthogonal Procrustes fits pose and either face of the clip. Match equal
    fractions along the wire in either direction, without scaling or sliding.
    The third dimension remains in the residual even for a planar target.
    """
    wire = _centred_samples_mm(points)
    target = _centred_samples_mm(gem_template(length))
    fits = []
    for candidate in (wire, wire[::-1]):
        u, _, vt = np.linalg.svd(candidate.T @ target)
        aligned = candidate @ (u @ vt)
        rms = math.sqrt(float(np.sum((aligned - target) ** 2)) / len(target))
        fits.append((rms, aligned, target))
    return min(fits, key=lambda fit: fit[0])


def plane_coords(P: np.ndarray):
    """best-fit plane of a 3-D polyline: (in-plane 2-D coordinates, max out-of-plane distance in m)"""
    P = np.asarray(P, float)
    if P.shape[1] == 2:
        return P.copy(), 0.0
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c)
    planar = float(np.abs((P - c) @ Vt[2]).max())
    return (P - c) @ Vt[:2].T, planar


def turning_profile(Q: np.ndarray, n: int = 256):
    """cumulative heading angle phi(s) of a 2-D polyline, sampled at n points of normalised arc length.
    The heading is piecewise constant along each segment (a chain of straight links bends at its joints)."""
    seg = np.diff(Q, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    keep = ln > 1e-9
    seg, ln = seg[keep], ln[keep]
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.angle(np.exp(1j * np.diff(ang)))
    head = np.concatenate([[0.0], np.cumsum(turn)])            # heading of each segment, unwrapped
    s_mid = np.cumsum(ln) - ln / 2
    s = np.linspace(0, ln.sum(), n)
    idx = np.clip(np.searchsorted(np.cumsum(ln), s, side="left"), 0, len(head) - 1)
    return head[idx], float(ln.sum()), s_mid


def uturns(Q: np.ndarray, deg=UTURN_DEG, win=UTURN_WIN):
    """number of U-turns (>= deg of turning within win of wire) and the sign of each"""
    seg = np.diff(Q, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.angle(np.exp(1j * np.diff(ang)))
    pos = np.cumsum(ln)[:-1]                                   # arc length at each joint
    signs, i = [], 0
    while i < len(turn):
        j = i
        acc = 0.0
        hit = None
        while j < len(turn) and pos[j] - pos[i] <= win + 1e-9:
            acc += turn[j]
            if abs(acc) >= math.radians(deg):
                hit = j
                break
            j += 1
        if hit is not None:
            signs.append(1 if acc > 0 else -1)
            i = hit + 1
        else:
            i += 1
    return len(signs), signs


def max_bend_deg(Q: np.ndarray, win=0.020):
    """the largest turning (deg) within any `win` stretch of wire"""
    seg = np.diff(Q, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.angle(np.exp(1j * np.diff(ang)))
    pos = np.cumsum(ln)[:-1]
    best = 0.0
    for i in range(len(turn)):
        acc = 0.0
        for j in range(i, len(turn)):
            if pos[j] - pos[i] > win + 1e-9:
                break
            acc += turn[j]
            best = max(best, abs(acc))
    return math.degrees(best)


def _crosses_or_overlaps(q: np.ndarray) -> bool:
    """Intersection check on non-adjacent segments, including collinear overlap.

    A plane fit may introduce tiny orientation errors along a straight leg. First
    exclude disjoint bounding boxes so separated collinear links cannot cross.
    """
    i, j = np.triu_indices(len(q) - 1, k=2)
    a, b, c, d = q[i], q[i + 1], q[j], q[j + 1]
    lo = np.maximum(np.minimum(a, b), np.minimum(c, d))
    hi = np.minimum(np.maximum(a, b), np.maximum(c, d))
    overlap = (lo <= hi + 1e-12).all(axis=1)

    def side(x, y, p):
        v, w = y - x, p - x
        area = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
        return np.where(np.abs(area) < 1e-16, 0, np.sign(area))

    return bool(np.any(overlap & (side(a, b, c) * side(a, b, d) <= 0) & (side(c, d, a) * side(c, d, b) <= 0)))


def outline(Q: np.ndarray):
    """(length, width) of the smallest-area bounding rectangle over rotations, m"""
    best = None
    for a in np.radians(np.arange(0, 180, 1.0)):
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        ext = np.ptp(Q @ R, axis=0)
        if best is None or ext[0] * ext[1] < best[0] * best[1]:
            best = ext
    return float(max(best)), float(min(best))


# ---------------------------------------------------------------------------------------------------- scores
_TEMPLATE_CACHE: dict = {}


def _template(length):
    key = round(length, 5)
    if key not in _TEMPLATE_CACHE:
        T = gem_template(length)
        _TEMPLATE_CACHE[key] = (T, turning_profile(T)[0], outline(T))
    return _TEMPLATE_CACHE[key]


def shape_similarity(Q: np.ndarray, length: float | None = None, n: int = 256) -> float:
    """1 - (RMS distance of the wire's turning profile to the template's) / (that distance for a straight wire),
    minimised over direction, mirror image, rotation and a slide of up to SLIDE along the wire. 0 = no better
    than straight, 1 = identical."""
    phi, L, _ = turning_profile(Q, n)
    T, tphi, _ = _template(length or L)
    k = int(round(SLIDE / L * (n - 1)))
    best = 0.0
    for cand in (phi, -phi, phi[::-1], -phi[::-1]):
        for sh in range(-k, k + 1):
            if sh >= 0:
                a, b = cand[sh:], tphi[:n - sh]
            else:
                a, b = cand[:n + sh], tphi[-sh:]
            d = a - b
            rms = float(np.sqrt(np.mean((d - d.mean()) ** 2)))
            base = float(np.sqrt(np.mean((b - b.mean()) ** 2)))      # a straight wire over the same stretch
            best = max(best, 1.0 - rms / base)
    return float(max(0.0, best))



@dataclass
class WireGrade:
    wire: int
    similarity: float           # turning-profile similarity
    gem: bool                   # strict pass
    uturns: int
    one_way: bool               # all U-turns turn the same way
    bent: bool                  # any permanent bend > 20 deg
    max_bend_deg: float
    planarity_mm: float
    crosses_itself: bool
    size_mm: tuple
    misses: list                # what keeps it from a strict pass (empty for a Gem)


def grade_wire(P: np.ndarray, wire: int = 0, length: float | None = None) -> WireGrade:
    Q, planar = plane_coords(P)
    L = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) if length is None else length
    _, _, (tl, tw) = _template(L)
    mb = max_bend_deg(Q)
    # resting sag and numerical noise bend a lying wire by a fraction of a degree: below STRAIGHT_DEG it is straight
    sim = shape_similarity(Q, L) if mb >= STRAIGHT_DEG else 0.0
    nu, signs = uturns(Q)
    one_way = len(set(signs)) <= 1
    cross = _crosses_or_overlaps(Q)
    ol, ow = outline(Q)
    misses = []
    if nu < 3:
        misses.append(f"{nu} of 3 U-turns")
    if not one_way:
        misses.append("U-turns turn both ways")
    if planar > PLANAR_OK:
        misses.append(f"not flat ({planar * 1e3:.1f} mm out of plane)")
    if cross:
        misses.append("crosses itself")
    if not (0.8 * tl <= ol <= 1.25 * tl and 0.6 * tw <= ow <= 1.6 * tw):
        misses.append(f"outline {ol * 1e3:.0f}x{ow * 1e3:.0f} mm (Gem: {tl * 1e3:.0f}x{tw * 1e3:.0f})")
    if sim < SHAPE_PASS:
        misses.append(f"shape {sim:.2f} < {SHAPE_PASS}")
    gem = not misses
    return WireGrade(wire=wire,
                     similarity=round(sim, 4), gem=gem, uturns=nu, one_way=one_way, bent=mb > 20.0,
                     max_bend_deg=round(mb, 1), planarity_mm=round(planar * 1e3, 2), crosses_itself=cross,
                     size_mm=(round(ol * 1e3, 1), round(ow * 1e3, 1)), misses=misses)


def quality_points(rms_mm: float, grade: dict) -> float:
    """Only a projected crossing may fail the strict checks and still earn points."""
    crossing_only = grade["crosses_itself"] and len(grade["misses"]) == 1
    if not (grade["gem"] or crossing_only):
        return 0.0
    factor = CROSSING_FACTOR if crossing_only else 1.0
    return factor * max(0.0, 1.0 - (rms_mm / ZERO_MM) ** 2)


def grade_delivered(points: np.ndarray, wire: int, length: float) -> dict:
    """Grade a wire only after the destination check. Keep the strict count as a diagnostic."""
    grade = asdict(grade_wire(points, wire, length))
    rms, _, _ = gem_alignment(points, length)
    grade.update(delivered=True, rms_mm=round(rms, 6), clip_score=round(quality_points(rms, grade), 6))
    return grade
