"""小波域去噪（软阈值）。

仅使用 Python 标准库实现：

* 可分离的二维正交 Haar 小波正/逆变换（行、列两趟，支持任意尺寸，
  多层 Mallat 布局，低频子带位于左上角）。
* 软阈值 ``sign(x) * max(|x| - t, 0)`` 与硬阈值 ``x if |x| > t else 0``。
* ``apply``：先做多层分解，对全部细节子带做软阈值，保留最后一级
  低频子带，再逆变换回图像。

边界与任意尺寸
--------------
一维变换把样本两两配对；若长度为奇数，末尾样本不参与配对，作为额外
的低频系数原样保存，因此任何尺寸都能在浮点精度内精确重建（往返误差
量级约 1e-15，远小于 1e-9 的要求）。
"""

import math

_INV_SQRT2 = 0.5 ** 0.5  # 1 / sqrt(2)


# ---------------------------------------------------------------------------
# 异常类型
# ---------------------------------------------------------------------------

class DenoiseError(ValueError):
    """本模块所有参数/输入错误的基类（同时是 ValueError）。"""


class ThresholdError(DenoiseError):
    """阈值非法（负数、NaN、无穷或非数值）。"""


class LevelError(DenoiseError):
    """分解层数非法。"""


class ImageError(DenoiseError):
    """图像 / 系数非法（空、非矩形、含 NaN/Inf、非数值等）。"""


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

def _check_threshold(value, name="threshold"):
    """校验阈值：必须是有限、非负的实数（拒绝 bool / NaN / Inf）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ThresholdError("%s must be a finite non-negative number" % name)
    value = float(value)
    if not math.isfinite(value):
        raise ThresholdError("%s must be finite" % name)
    if value < 0.0:
        raise ThresholdError("%s must be non-negative" % name)
    return value


def _check_levels(levels):
    """校验分解层数：必须是 >= 1 的整数。"""
    if isinstance(levels, bool) or not isinstance(levels, int):
        raise LevelError("levels must be an integer >= 1")
    if levels < 1:
        raise LevelError("levels must be an integer >= 1")
    return levels


def _check_value(value):
    """校验阈值函数的输入为有限实数。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DenoiseError("value must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise DenoiseError("value must be finite")
    return value


def _as_image(data, name="image"):
    """把二维嵌套序列转换为新的浮点列表，并校验形状与数值。

    返回 (rows, cols, nested_list)。不修改输入。
    """
    if not isinstance(data, (list, tuple)):
        raise ImageError("%s must be a non-empty 2-D sequence" % name)
    if len(data) == 0:
        raise ImageError("%s must be a non-empty 2-D sequence" % name)

    first = data[0]
    if not isinstance(first, (list, tuple)):
        raise ImageError("%s must contain rows (2-D)" % name)
    cols = len(first)
    if cols == 0:
        raise ImageError("%s must be a non-empty 2-D sequence" % name)

    out = []
    for row in data:
        if not isinstance(row, (list, tuple)):
            raise ImageError("%s must contain rows (2-D)" % name)
        if len(row) != cols:
            raise ImageError("%s must be rectangular" % name)
        try:
            converted = [float(v) for v in row]
        except (TypeError, ValueError):
            raise ImageError("%s must contain real numbers" % name)
        # nan / inf 一律视为非法输入。
        if not all(map(math.isfinite, converted)):
            raise ImageError("%s must contain only finite numbers" % name)
        out.append(converted)

    return len(out), cols, out


# ---------------------------------------------------------------------------
# 一维 Haar 变换（原地改写前 n 个元素）
# ---------------------------------------------------------------------------

def _forward_1d(row, n):
    """对 row 的前 n 个元素做正交归一化 Haar 正变换。"""
    if n < 2:
        return
    k = n >> 1                     # 配对数
    even = row[0:2 * k:2]
    odd = row[1:2 * k:2]
    lo = [(a + b) * _INV_SQRT2 for a, b in zip(even, odd)]
    hi = [(b - a) * _INV_SQRT2 for a, b in zip(even, odd)]
    if n & 1:                      # 奇数长度：末尾样本原样存入低频
        lo.append(row[n - 1])
    row[:n] = lo + hi


def _inverse_1d(row, n):
    """对 row 的前 n 个元素做 Haar 逆变换（_forward_1d 的精确逆）。"""
    if n < 2:
        return
    k = n >> 1
    m = k + (n & 1)                # 低频段长度
    lo = row[:m]
    hi = row[m:n]
    # lo = (even + odd) / sqrt2, hi = (odd - even) / sqrt2
    # => even = (lo - hi) / sqrt2, odd = (lo + hi) / sqrt2
    even = [(a - b) * _INV_SQRT2 for a, b in zip(lo, hi)]
    odd = [(a + b) * _INV_SQRT2 for a, b in zip(lo, hi)]
    out = [0.0] * n
    out[0:2 * k:2] = even
    out[1:2 * k:2] = odd
    if n & 1:
        out[n - 1] = lo[k]
    row[:n] = out


# ---------------------------------------------------------------------------
# 二维可分离变换（行变换 + 列变换，均为原地）
# ---------------------------------------------------------------------------

def _forward_2d(arr, rows, cols, levels):
    """原地二维多层正变换。"""
    r0, c0 = rows, cols
    for _ in range(levels):
        if c0 >= 2:
            for r in range(r0):
                _forward_1d(arr[r], c0)
        if r0 >= 2:
            block = [row[:c0] for row in arr[:r0]]
            transposed = [list(col) for col in zip(*block)]
            for c in range(c0):
                _forward_1d(transposed[c], r0)
            for r, col in enumerate(zip(*transposed)):
                arr[r][:c0] = col
        r0 = (r0 + 1) >> 1
        c0 = (c0 + 1) >> 1


def _inverse_2d(arr, rows, cols, levels):
    """原地二维多层逆变换。"""
    sizes = []                     # 每一级作用前的区域尺寸
    r0, c0 = rows, cols
    for _ in range(levels):
        sizes.append((r0, c0))
        r0 = (r0 + 1) >> 1
        c0 = (c0 + 1) >> 1

    for r0, c0 in reversed(sizes):
        if r0 >= 2:
            block = [row[:c0] for row in arr[:r0]]
            transposed = [list(col) for col in zip(*block)]
            for c in range(c0):
                _inverse_1d(transposed[c], r0)
            for r, col in enumerate(zip(*transposed)):
                arr[r][:c0] = col
        if c0 >= 2:
            for r in range(r0):
                _inverse_1d(arr[r], c0)


# ---------------------------------------------------------------------------
# 阈值函数
# ---------------------------------------------------------------------------

def soft_threshold(value, threshold):
    """软阈值解析式：sign(x) * max(|x| - t, 0)。"""
    if value > threshold:
        return float(value - threshold)
    if value < -threshold:
        return float(value + threshold)
    return 0.0


def hard_threshold(value, threshold):
    """硬阈值解析式：|x| > t 时保留 x，否则置零。"""
    if value > threshold or value < -threshold:
        return float(value)
    return 0.0


class WaveletDenoise(object):
    """可分离小波域（软阈值）去噪器。"""

    def __init__(self, levels, threshold):
        """levels：分解层数（>=1 的整数）；threshold：阈值（>=0 的有限实数）。"""
        self.levels = _check_levels(levels)
        self.threshold = _check_threshold(threshold)

    # -- 阈值函数（实例方法，threshold 省略时用构造时的配置） ------------
    def soft(self, value, threshold=None):
        """软阈值：sign(x) * max(|x| - t, 0)。"""
        t = self.threshold if threshold is None else _check_threshold(
            threshold, "threshold")
        return soft_threshold(_check_value(value), t)

    def hard(self, value, threshold=None):
        """硬阈值：|x| > t 时返回 x，否则返回 0。"""
        t = self.threshold if threshold is None else _check_threshold(
            threshold, "threshold")
        return hard_threshold(_check_value(value), t)

    # -- 变换 --------------------------------------------------------------
    def transform(self, image):
        """二维可分离小波正变换，返回 Mallat 布局的系数（新列表）。"""
        rows, cols, arr = _as_image(image)
        _forward_2d(arr, rows, cols, self.levels)
        return arr

    def inverse(self, coeffs):
        """二维可分离小波逆变换，返回图像（新列表）。"""
        rows, cols, arr = _as_image(coeffs, "coeffs")
        _inverse_2d(arr, rows, cols, self.levels)
        return arr

    # -- 去噪 --------------------------------------------------------------
    def apply(self, image):
        """小波域软阈值去噪，返回新图像（不修改输入）。"""
        rows, cols, arr = _as_image(image)
        _forward_2d(arr, rows, cols, self.levels)

        # 最后一级低频子带（左上角 r_ll x c_ll），保持不动。
        r_ll, c_ll = rows, cols
        for _ in range(self.levels):
            r_ll = (r_ll + 1) >> 1
            c_ll = (c_ll + 1) >> 1

        t = self.threshold
        cfs = arr
        for r in range(rows):
            row = cfs[r]
            if r < r_ll:
                # 低频行：仅对右侧细节做阈值。
                row = row[:c_ll] + [
                    v - t if v > t else (v + t if v < -t else 0.0)
                    for v in row[c_ll:]
                ]
            else:
                row = [
                    v - t if v > t else (v + t if v < -t else 0.0)
                    for v in row
                ]
            cfs[r] = row

        _inverse_2d(cfs, rows, cols, self.levels)
        return cfs

    # 语义化别名
    denoise = apply


# 模块级阈值函数（便于直接 `imgdenoisewave.soft(x, t)` 调用）
def soft(value, threshold):
    return soft_threshold(_check_value(value), _check_threshold(threshold))


def hard(value, threshold):
    return hard_threshold(_check_value(value), _check_threshold(threshold))
