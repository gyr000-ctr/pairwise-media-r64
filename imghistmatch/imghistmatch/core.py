"""imghistmatch 核心 API（仅标准库）。

直方图匹配：对源图做分位映射（quantile mapping）到目标分布。

- 目标分位函数：排序目标样本上的线性插值（经验分位函数）。
- 源 CDF：
  * n ≤ 2^19 时取精确经验 CDF（排序 + 最右秩），逐值精确；
  * n 更大时用 2^20 桶查找表（桶中心分位，F 误差 ≤ 2^-20 ≈ 1e-6），
    保证百万像素下仍满足 600 ms 性能约束。
  两种路径对任意中间像素值都连续、单调，而非逐桶查表。
- 常量源图所有像素映射到目标中位 Q(0.5)。
- 非法源图与非法目标分别抛出 InvalidImageError / InvalidTargetError
  （均为 ValueError 子类，可区分）。
"""

import math
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import accumulate, chain, count

__all__ = [
    "HistMatch",
    "HistMatchError",
    "InvalidImageError",
    "InvalidTargetError",
]

_BINS = 256
_SCALE = float(_BINS)
_EXACT_LIMIT = 1 << 19
_FINE = 1 << 20
_FSCALE = float(_FINE)


class HistMatchError(ValueError):
    """直方图匹配输入错误的基类（可区分于其它 ValueError）。"""


class InvalidImageError(HistMatchError):
    """源图像非法。"""


class InvalidTargetError(HistMatchError):
    """目标直方图/图像非法。"""


def _validate(data, exc):
    """校验嵌套数值序列，返回 (各行宽度, 扁平浮点列表, 最小值, 最大值)。"""
    if not isinstance(data, (list, tuple)) or len(data) == 0:
        raise exc("图像必须是非空的行序列")
    try:
        widths = [len(row) for row in data]
    except TypeError:
        raise exc("图像的每一行必须是非空的数值序列") from None
    if any(w == 0 for w in widths):
        raise exc("图像的每一行必须是非空的数值序列")
    try:
        flat = list(map(float, chain.from_iterable(data)))
    except (TypeError, ValueError):
        raise exc("像素值必须是实数") from None
    if not all(map(math.isfinite, flat)):
        raise exc("像素值必须是有限实数（不允许 NaN/inf）")
    mn = min(flat)
    mx = max(flat)
    if mn < 0.0 or mx > 1.0:
        raise exc("像素值必须位于 [0, 1]")
    return widths, flat, mn, mx


def _cdf256(flat):
    """256 桶 CDF（桶 i 对应值域 [i/256, (i+1)/256)，末值恰为 1.0）。"""
    h = [0] * (_BINS + 1)
    for b, cnt in Counter(map(int, map(_SCALE.__mul__, flat))).items():
        h[b] = cnt  # v == 1.0 时落入多余的第 256 桶
    h[_BINS - 1] += h[_BINS]
    n = len(flat)
    c = []
    cum = 0
    for i in range(_BINS):
        cum += h[i]
        c.append(cum / n)
    return c


def _quantile(tsorted, p):
    """经验分位函数（排序样本上线性插值），p ∈ [0, 1]。"""
    n1 = len(tsorted) - 1
    if n1 <= 0:
        return tsorted[0]
    pos = p * n1
    i = int(pos)
    if i >= n1:
        return tsorted[-1]
    return tsorted[i] + (pos - i) * (tsorted[i + 1] - tsorted[i])


def _quantile_row(tsorted, n):
    """Q_target 在 n 个等距分位点 i/(n-1) 上的取值（惰性 map，n ≥ 2）。"""
    tt = tsorted + [tsorted[-1]]
    scale = (len(tsorted) - 1) / (n - 1)
    _int = int

    def q(i):
        pos = i * scale
        j = _int(pos)
        return tt[j] + (pos - j) * (tt[j + 1] - tt[j])

    return map(q, count())


def _fine_lut(flat, tsorted):
    """2^20 桶的分位映射查找表（大 n 的快速路径）。

    桶 k 对应值域 [k/2^20, (k+1)/2^20)，表项为 Q_target(桶中心分位)，
    F 误差 ≤ 2^-20；v == 1.0 落入第 2^20 桶。
    """
    cnt = Counter(map(int, map(_FSCALE.__mul__, flat)))
    h = [0] * (_FINE + 1)
    for b, c in cnt.items():
        h[b] = c
    sc = (len(tsorted) - 1) / len(flat)
    # 桶中心分位（已按目标样本数-1 预缩放，保证 pos ∈ [0, m-1]）
    half = list(map((0.5).__mul__, h))
    pc = list(map(sc.__mul__, map(float.__add__, accumulate(h, initial=0.0), half)))
    tt = tsorted + [tsorted[-1]]
    _int = int

    def mk(k):
        pos = pc[k]
        i = _int(pos)
        return tt[i] + (pos - i) * (tt[i + 1] - tt[i])

    return array('d', map(mk, range(_FINE + 1)))


class HistMatch:
    """直方图匹配器（无状态，可复用）。"""

    def cdf(self, image):
        """返回图像的 256 桶 CDF（list[float]，末值为 1.0）。"""
        _w, flat, _mn, _mx = _validate(image, InvalidImageError)
        return _cdf256(flat)

    def mapping(self, src, dst):
        """返回 256 级灰度 -> 目标值的分位映射表（单调不减）。"""
        _w, sflat, smn, smx = _validate(src, InvalidImageError)
        _w2, tflat, _tmn, _tmx = _validate(dst, InvalidTargetError)
        tflat.sort()
        if smn == smx:
            return [_quantile(tflat, 0.5)] * _BINS
        # 源经验 CDF 的折线表示（去重取值 + 最右秩）
        ssorted = sorted(sflat)
        n1 = len(ssorted) - 1
        dv = list(dict.fromkeys(ssorted))
        if len(dv) == len(ssorted):
            df = [i / n1 for i in range(len(dv))]
        else:
            df = [(bisect_right(ssorted, v) - 1) / n1 for v in dv]
        out = []
        for i in range(_BINS):
            v = (i + 0.5) / _SCALE
            j = bisect_left(dv, v)
            if j == 0:
                p = df[0] if v == dv[0] else 0.0
            elif j == len(dv):
                p = 1.0
            else:
                lo, hi = dv[j - 1], dv[j]
                p = df[j - 1] + (df[j] - df[j - 1]) * (v - lo) / (hi - lo)
            out.append(_quantile(tflat, p))
        # 数值上严格保证单调不减
        for i in range(1, _BINS):
            if out[i] < out[i - 1]:
                out[i] = out[i - 1]
        return out

    def apply(self, image, target):
        """把 image 按分位映射匹配到 target 的分布，返回同形状的新列表。"""
        widths, flat, mn, mx = _validate(image, InvalidImageError)
        _w, tflat, _tmn, _tmx = _validate(target, InvalidTargetError)
        tflat.sort()
        if len(tflat) == 1:
            val = tflat[0]
            return [[val] * w for w in widths]
        if mn == mx:
            med = _quantile(tflat, 0.5)
            return [[med] * w for w in widths]
        n = len(flat)
        if n <= _EXACT_LIMIT:
            # 精确路径：每个不同源值 -> Q_target(经验CDF(v))，
            # 重复值取最右秩（zip 后者覆盖前者）。
            out_of = dict(zip(sorted(flat), _quantile_row(tflat, n)))
            res = list(map(out_of.get, flat))
        elif len(set(flat[:4096])) < 4096:
            # 大 n 但取值种类少（如量化图像）：按不同值精确映射。
            cnt = Counter(flat)
            out_of = {}
            cum = 0
            n1 = n - 1
            for v in sorted(cnt):
                cum += cnt[v]  # 最右秩
                out_of[v] = _quantile(tflat, (cum - 1) / n1)
            res = list(map(out_of.get, flat))
        else:
            # 快速路径：2^20 桶查找表（F 误差 ≤ 2^-20），全 C 级索引。
            lut = _fine_lut(flat, tflat)
            res = list(map(lut.__getitem__, map(int, map(_FSCALE.__mul__, flat))))
        out = []
        k = 0
        for w in widths:
            out.append(res[k:k + w])
            k += w
        return out
