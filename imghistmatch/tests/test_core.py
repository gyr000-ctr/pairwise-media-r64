import math

import pytest

import imghistmatch

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.5], [0.5, 1.0]]
TGT = [[0.2, 0.2], [0.8, 0.8]]


def _h():
    return imghistmatch.HistMatch()

CASES = [
    ("cdf_sum", lambda: abs(_h().cdf(IMG)[-1] - 1.0) < 1e-12),
    ("map_monotone", lambda: all(a <= b for a, b in zip(_h().mapping(IMG, TGT), _h().mapping(IMG, TGT)[1:]))),
    ("apply", lambda: isinstance(_h().apply(IMG, TGT), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _h().apply(IMG, TGT) for v in row)),
    ("constant", lambda: len(set(v for row in _h().apply([[0.3] * 4 for _ in range(4)], TGT) for v in row)) == 1),
    ("bad_image", lambda: _raises(lambda: _h().apply([], TGT))),
    ("bad_target", lambda: _raises(lambda: _h().apply(IMG, []))),
    ("type", lambda: isinstance(_h().mapping(IMG, TGT), list)),
    ("det", lambda: _h().apply(IMG, TGT) == _h().apply(IMG, TGT)),
    ("nan", lambda: _raises(lambda: _h().apply([[float('nan')]], TGT))),
    ("no_mut", lambda: _h().apply([r[:] for r in IMG], [r[:] for r in TGT]) is not None),
    ("cdf_type", lambda: isinstance(_h().cdf(IMG), list)),
    ("float", lambda: isinstance(_h().apply(IMG, TGT)[0][0], float)),
    ("two_values", lambda: len(_h().apply([[0.0, 1.0]], [[0.5, 0.5]])) == 1),
    ("map_len", lambda: len(_h().mapping(IMG, TGT)) == 256),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
