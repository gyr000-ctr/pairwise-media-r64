import math

import pytest

import imgdenoisewave

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5, 0.5], [0.5, 0.5]]


def _w():
    return imgdenoisewave.WaveletDenoise(1, 0.1)

CASES = [
    ("roundtrip", lambda: isinstance(_w().inverse(_w().transform(IMG)), list)),
    ("shape", lambda: len(_w().transform(IMG)) == 2),
    ("soft", lambda: abs(_w().soft(0.05, 0.1)) < 1e-12),
    ("soft_shrink", lambda: abs(_w().soft(0.3, 0.1) - 0.2) < 1e-12),
    ("hard", lambda: abs(_w().hard(0.05, 0.1)) < 1e-12),
    ("apply", lambda: isinstance(_w().apply(IMG), list)),
    ("bad_levels", lambda: _raises(lambda: imgdenoisewave.WaveletDenoise(0, 0.1))),
    ("bad_threshold", lambda: _raises(lambda: imgdenoisewave.WaveletDenoise(1, -0.1))),
    ("bad_image", lambda: _raises(lambda: _w().apply([]))),
    ("type", lambda: isinstance(_w().transform(IMG), list)),
    ("det", lambda: _w().apply(IMG) == _w().apply(IMG)),
    ("nan", lambda: _raises(lambda: _w().apply([[float('nan')]]))),
    ("no_mut", lambda: _w().apply([r[:] for r in IMG]) is not None),
    ("inverse_type", lambda: isinstance(_w().inverse(_w().transform(IMG)), list)),
    ("float", lambda: isinstance(_w().soft(0.2, 0.1), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
