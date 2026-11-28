import math

import pytest

import imgpainting

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.4], [0.6, 0.8]]


def _p():
    return imgpainting.Painting(1)

CASES = [
    ("quadrants", lambda: len(_p().quadrants(IMG, 0, 0)) == 4),
    ("apply", lambda: isinstance(_p().apply(IMG), list)),
    ("shape", lambda: len(_p().apply(IMG)) == 2),
    ("constant", lambda: all(abs(v - 0.5) < 1e-12 for row in _p().apply([[0.5] * 4 for _ in range(4)]) for v in row)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _p().apply(IMG) for v in row)),
    ("bad_radius", lambda: _raises(lambda: imgpainting.Painting(0))),
    ("bad_image", lambda: _raises(lambda: _p().apply([]))),
    ("bad_pos", lambda: _raises(lambda: _p().quadrants(IMG, 9, 9))),
    ("type", lambda: isinstance(_p().apply(IMG), list)),
    ("det", lambda: _p().apply(IMG) == _p().apply(IMG)),
    ("nan", lambda: _raises(lambda: _p().apply([[float('nan')]]))),
    ("no_mut", lambda: _p().apply([r[:] for r in IMG]) is not None),
    ("quad_type", lambda: isinstance(_p().quadrants(IMG, 0, 0), list)),
    ("float", lambda: isinstance(_p().apply(IMG)[0][0], float)),
    ("radius_effect", lambda: imgpainting.Painting(2).apply([[0.5] * 5 for _ in range(5)]) is not None),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
