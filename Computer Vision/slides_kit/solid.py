"""Real 3D for the slide kit: rotate, project, sort, shade.

The isometric boxes in the chapter figures are fixed at one angle. This module turns
the same volumes once around, so a tensor can be looked at rather than inferred, and it
does it in the deck's own palette and fonts because it draws into the same Frame.

It is ninety lines because that is all a painter's-algorithm renderer needs:

    pts = rotate(points, yaw, pitch)          a 3x3 rotation, no perspective by default
    faces = cuboid(x, y, z, dx, dy, dz)       six quads, wound so the normals point out
    draw(frame, solids, yaw, pitch, ...)      sort far-to-near, shade, fill

Perspective is available (`persp`) but off by default: for a row of tensor volumes the
parallel projection is the honest one - equal sizes stay equal.
"""
import math

from draw import INK, RULE, WHITE


def rotate(pts, yaw, pitch, roll=0.0):
    """Turn a list of (x, y, z) by yaw (around z), pitch (around x), then roll."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    out = []
    for x, y, z in pts:
        x1, y1 = x * cy - y * sy, x * sy + y * cy
        y2, z2 = y1 * cp - z * sp, y1 * sp + z * cp
        x3, z3 = x1 * cr - z2 * sr, x1 * sr + z2 * cr
        out.append((x3, y2, z3))
    return out


def project(pts, scale, ox, oy, persp=0.0):
    """Camera looks down +y. Screen x is world x, screen y is world -z."""
    out = []
    for x, y, z in pts:
        k = scale if not persp else scale / (1.0 + persp * (y + 6.0))
        out.append((ox + x * k, oy - z * k))
    return out


def cuboid(x, y, z, dx, dy, dz):
    """Eight corners and six faces, each wound counter-clockwise seen from outside."""
    c = [(x, y, z), (x + dx, y, z), (x + dx, y + dy, z), (x, y + dy, z),
         (x, y, z + dz), (x + dx, y, z + dz), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    return c, faces


def _normal(p0, p1, p2):
    ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    n = (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
    m = math.sqrt(sum(v * v for v in n)) or 1.0
    return (n[0] / m, n[1] / m, n[2] / m)


LIGHT = (-0.35, -0.55, 0.76)          # over the viewer's left shoulder


def shade(colour, n, ambient=0.62):
    lam = max(0.0, sum(a * b for a, b in zip(n, LIGHT)))
    k = ambient + (1 - ambient) * lam
    return tuple(min(255, int(round(c * k + 255 * (1 - k) * 0.12))) for c in colour)


def draw(frame, solids, yaw, pitch, scale, ox, oy, persp=0.0, outline=RULE, lw=0.8,
         cull=True):
    """solids: [(corners, faces, colour, alpha_ignored)] - drawn far to near.

    Returns the projected corners of each solid, so a caller can put a label on one.
    """
    batch, projected = [], []
    for corners, faces, colour in solids:
        turned = rotate(corners, yaw, pitch)
        flat = project(turned, scale, ox, oy, persp)
        projected.append(flat)
        for f in faces:
            p0, p1, p2 = turned[f[0]], turned[f[1]], turned[f[2]]
            n = _normal(p0, p1, p2)
            if cull and n[1] > 0:                      # facing away from the camera
                continue
            depth = sum(turned[i][1] for i in f) / len(f)
            batch.append((depth, [flat[i] for i in f], shade(colour, n)))
    for _, pts, col in sorted(batch, key=lambda b: -b[0]):
        frame.shape(pts, fill=col, outline=outline, w=lw)
    return projected


def centre_of(flat):
    xs = [p[0] for p in flat]
    ys = [p[1] for p in flat]
    return sum(xs) / len(xs), sum(ys) / len(ys)
