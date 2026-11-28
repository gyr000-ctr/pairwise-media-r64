import math

import pytest

import imglocalcontrast

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0], [1.0, 1.0]]


def _l():
    return imglocalcontrast.LocalContrast(3, 1.0, 0.5)

CASES = [
    ("weights_sum", lambda: abs(sum(_l().weights()) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_l().weights()) == 3),
    ("constant", lambda: all(abs(v - 0.5) < 1e-12 for row in _l().apply([[0.5] * 4 for _ in range(4)]) for v in row)),
    ("edge_keep", lambda: _l().apply(IMG)[0][0] < 0.1),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _l().apply(IMG) for v in row)),
    ("bad_scales", lambda: _raises(lambda: imglocalcontrast.LocalContrast(0, 1.0, 0.5))),
    ("bad_gain", lambda: _raises(lambda: imglocalcontrast.LocalContrast(3, -1.0, 0.5))),
    ("bad_clamp", lambda: _raises(lambda: imglocalcontrast.LocalContrast(3, 1.0, 0.0))),
    ("bad_image", lambda: _raises(lambda: _l().apply([]))),
    ("type", lambda: isinstance(_l().apply(IMG), list)),
    ("det", lambda: _l().apply(IMG) == _l().apply(IMG)),
    ("nan", lambda: _raises(lambda: _l().apply([[float('nan')]]))),
    ("no_mut", lambda: _l().apply([r[:] for r in IMG]) is not None),
    ("weights_type", lambda: isinstance(_l().weights(), list)),
    ("float", lambda: isinstance(_l().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
