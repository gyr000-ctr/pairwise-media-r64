import math

import pytest

import imgcolorbalance

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = (0.1, 0.0, 0.0)
M = (0.0, 0.1, 0.0)
H = (0.0, 0.0, 0.1)
C = (0.3, 0.5, 0.7)


def _c():
    return imgcolorbalance.ColorBalance(S, M, H)

CASES = [
    ("weights_sum", lambda: abs(sum(_c().weights(0.5)) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_c().weights(0.5)) == 3),
    ("dark_shift", lambda: _c().weights(0.0)[0] > _c().weights(1.0)[0]),
    ("apply", lambda: isinstance(_c().apply(C), tuple)),
    ("zero", lambda: isinstance(imgcolorbalance.ColorBalance((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)).apply(C), tuple)),
    ("bad_weights", lambda: _raises(lambda: imgcolorbalance.ColorBalance((2.0, 0.0, 0.0), M, H))),
    ("bad_len", lambda: _raises(lambda: imgcolorbalance.ColorBalance((0.1,), M, H))),
    ("bad_y", lambda: _raises(lambda: _c().weights(1.5))),
    ("type", lambda: isinstance(_c().weights(0.5), list)),
    ("det", lambda: _c().apply(C) == _c().apply(C)),
    ("nan", lambda: _raises(lambda: _c().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _c().apply(C) is not None),
    ("range", lambda: all(0.0 <= v <= 1.0 for v in _c().apply(C))),
    ("smooth", lambda: max(abs(a - b) for a, b in zip(_c().weights(0.5), _c().weights(0.5001))) < 1e-2),
    ("float", lambda: isinstance(_c().weights(0.2)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
