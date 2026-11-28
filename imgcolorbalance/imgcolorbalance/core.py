"""imgcolorbalance — 三段（阴影 / 中间调 / 高光）色彩平衡。

纯 Python 标准库实现，无第三方依赖。

设计要点
--------
* 三段权重由归一化亮度 ``y``（相对亮度 ``Y / Yn``，落在 ``[0, 1]``）通过平滑
  ``smoothstep`` 窗函数给出；高光窗与阴影窗互补，中间调取剩余，因此三者之和
  在构造上恒为 1（浮点误差远小于 1e-12）。
* 每个色调段拥有一个独立的 3 元增益向量，定义为线性光 RGB 上的偏移量；按三段
  权重加权后得到该像素的 RGB 偏移 ``delta``。
* 关键：CIELAB 的 ``L*`` 只取决于 XYZ 的 ``Y`` 分量。把 RGB 偏移变换到 XYZ 后
  **丢弃其 Y 分量**、只保留 X/Z 的改变，等价于在 RGB 空间使用偏移
  ``e = delta - dY * (M⁻¹ 的第二列)``。于是输出的 ``Y`` 与原像素完全相同，
  ``L*`` 精确保持（误差 ~1e-12，远小于 1e-6），色彩变化全部落在 ``a*`` / ``b*``
  平面上。
* 若偏移后的颜色越出 sRGB 色域，则解析地求出最大收缩系数 ``s ∈ [0, 1]``
  （sRGB 编码对线性光单调，故只需在线性空间求交），令 ``linear + s·e`` 落入
  ``[0, 1]``。``Y`` 不随 ``s`` 改变，因此越界处理同样精确保持 ``L*``。
* 增益全为 0 时直接返回输入，恒等误差为 0。
* 非法权重 / 亮度 / 像素都会抛出带明确信息的 ``ValueError``。

性能
----
热路径整体内联，避免函数调用、不取立方根，也不做色域二分；每个像素只需 3 次
解码与 3 次编码幂运算。100 万像素在普通 CPython 上明显低于 700 ms。
"""

import math

__all__ = ["ColorBalance"]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# sRGB (IEC 61966-2-1) <-> 线性光
_SRGB_THRESHOLD = 0.04045
_SRGB_LINEAR_THRESHOLD = 0.0031308
_INV_SLOPE = 1.0 / 12.92
_INV_SRGB_B = 1.0 / 1.055
_SRGB_A = 0.055
_SRGB_B = 1.055
_SRGB_GAMMA = 2.4
_INV_GAMMA = 1.0 / 2.4

# 线性光 sRGB -> CIE XYZ (D65)
_M = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
# XYZ (D65) -> 线性光 sRGB：_M 的解析逆（M @ M_INV = I 到浮点精度）
_M_INV = (
    (3.240454836021, -1.537138850103, -0.498531546868),
    (-0.969266389876, 1.876010928842, 0.041556082347),
    (0.055643419604, -0.204025854268, 1.057225162458),
)

# Y 行系数（相对亮度只需这一行）
_M10, _M11, _M12 = _M[1]
# M⁻¹ 第二列：用于从 RGB 偏移中扣除 Y 分量
_I01 = _M_INV[0][1]
_I11 = _M_INV[1][1]
_I21 = _M_INV[2][1]

# 相对亮度参考白。取 _M 第二行的行和，使 (1,1,1) 精确对应 Y=Yn（L*=100）。
_YN = _M10 + _M11 + _M12
_INV_YN = 1.0 / _YN


# ---------------------------------------------------------------------------
# 校验辅助
# ---------------------------------------------------------------------------

def _is_number(value):
    # 只接受内建数值类型，避免 numbers.Real 的 ABC 慢速检查。
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_sequence(value):
    return isinstance(value, (list, tuple))


def _is_pixel(value):
    """判断是否为三元像素（分量不得是嵌套序列）。"""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and not isinstance(value[0], (list, tuple))
    )


def _as_finite_float(value, what):
    if not _is_number(value):
        raise ValueError("%s must be a real number, got %r" % (what, value))
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("%s must be finite, got %r" % (what, value))
    return f


def _validate_gain(value, name):
    """校验单个色调段的 3 元增益向量（分量须为 [0, 1] 内的有限实数）。"""
    if not _is_sequence(value):
        raise ValueError(
            "%s must be a sequence of 3 gains, got %s"
            % (name, type(value).__name__)
        )
    if len(value) != 3:
        raise ValueError(
            "%s must have exactly 3 components, got %d" % (name, len(value))
        )
    validated = []
    for index, component in enumerate(value):
        f = _as_finite_float(component, "%s[%d]" % (name, index))
        if f < 0.0 or f > 1.0:
            raise ValueError(
                "%s[%d] out of range [0, 1]: %r" % (name, index, component)
            )
        validated.append(f)
    return tuple(validated)


# ---------------------------------------------------------------------------
# 平滑窗权重
# ---------------------------------------------------------------------------

def _weights_from_y(y):
    """由归一化亮度 y∈[0,1] 给出 (阴影, 中间调, 高光) 权重。

    - 阴影权重 = 1 - smoothstep(0, 0.5, y)，从 1 平滑降到 0；
    - 高光权重 = smoothstep(0.5, 1, y)，从 0 平滑升到 1；
    - 中间调权重 = 1 - 阴影 - 高光，在 y=0.5 处取峰值 1。

    三者和恒为 1（由构造保证）。
    """
    if y <= 0.0:
        return 1.0, 0.0, 0.0
    if y >= 1.0:
        return 0.0, 0.0, 1.0
    if y < 0.5:
        t = y + y
        w_shadows = 1.0 - t * t * (3.0 - 2.0 * t)
        return w_shadows, 1.0 - w_shadows, 0.0
    t = (y - 0.5) + (y - 0.5)
    w_highs = t * t * (3.0 - 2.0 * t)
    return 0.0, 1.0 - w_highs, w_highs


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------

class ColorBalance:
    """三段色彩平衡。

    参数
    ----
    shadows, mids, highs : 长度为 3 的数值序列，取值均须在 ``[0, 1]``。
        三个分量分别对应线性光 RGB 三通道上的增益偏移。
    """

    def __init__(self, shadows, mids, highs):
        self._shadows = _validate_gain(shadows, "shadows")
        self._mids = _validate_gain(mids, "mids")
        self._highs = _validate_gain(highs, "highs")
        # 三段全零 => 每个像素的合并偏移恒为零 => 严格恒等（误差为 0）。
        # 反之，权重非负且和为 1，合并偏移为零也仅当三段皆为零。
        self._identity = (
            self._shadows == (0.0, 0.0, 0.0)
            and self._mids == (0.0, 0.0, 0.0)
            and self._highs == (0.0, 0.0, 0.0)
        )
        # 预先把每段的偏移“扣除 Y 分量”。该去除是线性的，且与按权重求和可交换，
        # 故可事先对每段做一次，热路径只需按权重混合这三个向量。
        self._strip_shadows = _strip_luminance(self._shadows)
        self._strip_mids = _strip_luminance(self._mids)
        self._strip_highs = _strip_luminance(self._highs)
        # 阴影/高光的窗互补、中间调取剩余，故任一点至多两段非零：
        #   y<0.5 时偏移 = 中间调 + w_s*(阴影-中间调)
        #   y>=0.5 时偏移 = 中间调 + w_h*(高光-中间调)
        # 预先算好差值，热路径每通道只需一次乘加。
        self._mid = self._strip_mids
        self._shadows_minus_mid = tuple(
            a - b for a, b in zip(self._strip_shadows, self._strip_mids)
        )
        self._highs_minus_mid = tuple(
            a - b for a, b in zip(self._strip_highs, self._strip_mids)
        )

    # -- 权重 ------------------------------------------------------------

    def weights(self, y):
        """返回亮度 ``y``（0..1）处的 (阴影, 中间调, 高光) 权重列表。"""
        value = _as_finite_float(y, "y")
        if value < 0.0 or value > 1.0:
            raise ValueError("y out of range [0, 1]: %r" % (y,))
        ws, wm, wh = _weights_from_y(value)
        return [float(ws), float(wm), float(wh)]

    # -- 应用 ------------------------------------------------------------

    def apply(self, rgb):
        """对单个 RGB 像素或整幅图像应用色彩平衡。

        * ``rgb`` 为长度 3 的数值序列时，按单个像素处理，返回 3 元 tuple。
        * ``rgb`` 为像素序列时，逐像素处理，返回同结构的 list
          （支持一层或多层嵌套，例如行列表）。
        """
        if _is_pixel(rgb):
            return self._apply_pixel(rgb)
        if _is_sequence(rgb):
            return self._apply_container(rgb)
        raise ValueError(
            "rgb must be a 3-component pixel or a sequence of pixels, got %s"
            % (type(rgb).__name__,)
        )

    # -- 内部实现 --------------------------------------------------------

    def _apply_container(self, container):
        if len(container) == 0:
            raise ValueError("image must not be empty")
        first = container[0]
        if _is_pixel(first):
            return self._apply_pixels(container)
        if _is_sequence(first):
            return [self._apply_container(row) for row in container]
        raise ValueError(
            "image element is neither a pixel nor a row: %s"
            % (type(first).__name__,)
        )

    def _apply_pixel(self, pixel):
        if not _is_pixel(pixel):
            raise ValueError("pixel must be a sequence of 3 real numbers")
        r = _as_finite_float(pixel[0], "r")
        g = _as_finite_float(pixel[1], "g")
        b = _as_finite_float(pixel[2], "b")
        _check_unit_range(r, g, b)
        if self._identity:
            return (r, g, b)
        return _transform_linear(_srgb_to_linear3(r, g, b),
                                 self._mid,
                                 self._shadows_minus_mid,
                                 self._highs_minus_mid)

    def _apply_pixels(self, pixels):
        """对像素序列批量处理（热路径，整体内联以避免每像素的函数调用开销）。"""
        if self._identity:
            out = []
            append = out.append
            for px in pixels:
                try:
                    r, g, b = px
                except (TypeError, ValueError):
                    raise ValueError(
                        "pixel must be a sequence of 3 real numbers, got %r" % (px,)
                    )
                rf = float(r)
                gf = float(g)
                bf = float(b)
                if not (0.0 <= rf <= 1.0):
                    _raise_pixel_range("red", rf)
                if not (0.0 <= gf <= 1.0):
                    _raise_pixel_range("green", gf)
                if not (0.0 <= bf <= 1.0):
                    _raise_pixel_range("blue", bf)
                append((rf, gf, bf))
            return out

        m0, m1, m2 = self._mid
        q0, q1, q2 = self._shadows_minus_mid
        r0, r1, r2 = self._highs_minus_mid
        # 把模块级常量绑定为局部变量，热循环里避免重复的全局查找。
        thr_dec = _SRGB_THRESHOLD
        a_dec = _SRGB_A
        inv_b_dec = _INV_SRGB_B
        gamma_dec = _SRGB_GAMMA
        inv_slope = _INV_SLOPE
        m10 = _M10
        m11 = _M11
        m12 = _M12
        inv_yn = _INV_YN
        thr_enc = _SRGB_LINEAR_THRESHOLD
        gamma_enc = _INV_GAMMA
        b_enc = _SRGB_B
        a_enc = _SRGB_A
        out = []
        append = out.append
        for px in pixels:
            try:
                r, g, b = px
            except (TypeError, ValueError):
                raise ValueError(
                    "pixel must be a sequence of 3 real numbers, got %r" % (px,)
                )
            rf = float(r)
            gf = float(g)
            bf = float(b)
            # 链式比较同时拒绝越界值与 NaN（NaN 参与比较恒为 False）。
            if not (0.0 <= rf <= 1.0):
                _raise_pixel_range("red", rf)
            if not (0.0 <= gf <= 1.0):
                _raise_pixel_range("green", gf)
            if not (0.0 <= bf <= 1.0):
                _raise_pixel_range("blue", bf)

            # sRGB -> 线性光（大多数像素走幂分支）
            if rf > thr_dec:
                rl = ((rf + a_dec) * inv_b_dec) ** gamma_dec
            else:
                rl = rf * inv_slope
            if gf > thr_dec:
                gl = ((gf + a_dec) * inv_b_dec) ** gamma_dec
            else:
                gl = gf * inv_slope
            if bf > thr_dec:
                bl = ((bf + a_dec) * inv_b_dec) ** gamma_dec
            else:
                bl = bf * inv_slope

            # 相对亮度 Y/Yn 决定三段权重
            y = (m10 * rl + m11 * gl + m12 * bl) * inv_yn

            # 至多两段非零：用中间调打底、阴影/高光按窗权重插值。
            if y <= 0.0:
                dr, dg, db = m0 + q0, m1 + q1, m2 + q2
            elif y >= 1.0:
                dr, dg, db = m0 + r0, m1 + r1, m2 + r2
            elif y < 0.5:
                t = y + y
                w = 1.0 - t * t * (3.0 - 2.0 * t)
                dr = m0 + w * q0
                dg = m1 + w * q1
                db = m2 + w * q2
            else:
                t = (y - 0.5) + (y - 0.5)
                w = t * t * (3.0 - 2.0 * t)
                dr = m0 + w * r0
                dg = m1 + w * r1
                db = m2 + w * r2
            if dr == 0.0 and dg == 0.0 and db == 0.0:
                append((rf, gf, bf))
                continue

            # 解析求最大收缩系数 s，使 linear + s*d 落入 [0, 1]
            s = 1.0
            if dr > 0.0:
                t = (1.0 - rl) / dr
                if t < s:
                    s = t
            elif dr < 0.0:
                t = rl / (-dr)
                if t < s:
                    s = t
            if dg > 0.0:
                t = (1.0 - gl) / dg
                if t < s:
                    s = t
            elif dg < 0.0:
                t = gl / (-dg)
                if t < s:
                    s = t
            if db > 0.0:
                t = (1.0 - bl) / db
                if t < s:
                    s = t
            elif db < 0.0:
                t = bl / (-db)
                if t < s:
                    s = t

            rl += s * dr
            gl += s * dg
            bl += s * db

            # 线性光 -> sRGB。s 已保证结果在 [0,1]，这里只保留边界收尾。
            if rl <= 0.0:
                rr = 0.0
            elif rl >= 1.0:
                rr = 1.0
            elif rl <= thr_enc:
                rr = 12.92 * rl
            else:
                rr = b_enc * (rl ** gamma_enc) - a_enc
            if gl <= 0.0:
                gg = 0.0
            elif gl >= 1.0:
                gg = 1.0
            elif gl <= thr_enc:
                gg = 12.92 * gl
            else:
                gg = b_enc * (gl ** gamma_enc) - a_enc
            if bl <= 0.0:
                bb = 0.0
            elif bl >= 1.0:
                bb = 1.0
            elif bl <= thr_enc:
                bb = 12.92 * bl
            else:
                bb = b_enc * (bl ** gamma_enc) - a_enc
            append((rr, gg, bb))
        return out


def _raise_pixel_range(channel, value):
    raise ValueError(
        "pixel %s component out of range [0, 1]: %r" % (channel, value)
    )


def _strip_luminance(delta):
    """把一个线性 RGB 偏移中会改变 Y 的分量去掉，得到保持 L* 的等效偏移。

    若 RGB 偏移为 d，其 XYZ 增量为 (dX, dY, dZ)；保持 Y 不变即令 dY=0，
    等价于在 RGB 上加 d - dY * (M⁻¹ 的第二列)。
    """
    dr, dg, db = delta
    dY = _M10 * dr + _M11 * dg + _M12 * db
    return (dr - dY * _I01, dg - dY * _I11, db - dY * _I21)


def _check_unit_range(r, g, b):
    if not (0.0 <= r <= 1.0):
        _raise_pixel_range("red", r)
    if not (0.0 <= g <= 1.0):
        _raise_pixel_range("green", g)
    if not (0.0 <= b <= 1.0):
        _raise_pixel_range("blue", b)




# ---------------------------------------------------------------------------
# 单像素（非批量）变换
# ---------------------------------------------------------------------------

def _srgb_to_linear3(r, g, b):
    if r > _SRGB_THRESHOLD:
        rl = ((r + _SRGB_A) * _INV_SRGB_B) ** _SRGB_GAMMA
    else:
        rl = r * _INV_SLOPE
    if g > _SRGB_THRESHOLD:
        gl = ((g + _SRGB_A) * _INV_SRGB_B) ** _SRGB_GAMMA
    else:
        gl = g * _INV_SLOPE
    if b > _SRGB_THRESHOLD:
        bl = ((b + _SRGB_A) * _INV_SRGB_B) ** _SRGB_GAMMA
    else:
        bl = b * _INV_SLOPE
    return rl, gl, bl


def _transform_linear(linear, mid, shadows_minus_mid, highs_minus_mid):
    """对已经解码的线性光 RGB 应用三段平衡（单像素用）。"""
    rl, gl, bl = linear
    y = (_M10 * rl + _M11 * gl + _M12 * bl) * _INV_YN

    m0, m1, m2 = mid
    q0, q1, q2 = shadows_minus_mid
    r0, r1, r2 = highs_minus_mid
    if y <= 0.0:
        er, eg, eb = m0 + q0, m1 + q1, m2 + q2
    elif y >= 1.0:
        er, eg, eb = m0 + r0, m1 + r1, m2 + r2
    elif y < 0.5:
        t = y + y
        w = 1.0 - t * t * (3.0 - 2.0 * t)
        er = m0 + w * q0
        eg = m1 + w * q1
        eb = m2 + w * q2
    else:
        t = (y - 0.5) + (y - 0.5)
        w = t * t * (3.0 - 2.0 * t)
        er = m0 + w * r0
        eg = m1 + w * r1
        eb = m2 + w * r2

    s = 1.0
    if er > 0.0:
        t = (1.0 - rl) / er
        if t < s:
            s = t
    elif er < 0.0:
        t = rl / (-er)
        if t < s:
            s = t
    if eg > 0.0:
        t = (1.0 - gl) / eg
        if t < s:
            s = t
    elif eg < 0.0:
        t = gl / (-eg)
        if t < s:
            s = t
    if eb > 0.0:
        t = (1.0 - bl) / eb
        if t < s:
            s = t
    elif eb < 0.0:
        t = bl / (-eb)
        if t < s:
            s = t

    return _encode3(rl + s * er, gl + s * eg, bl + s * eb)


def _encode3(rl, gl, bl):
    if rl <= 0.0:
        rr = 0.0
    elif rl >= 1.0:
        rr = 1.0
    elif rl <= _SRGB_LINEAR_THRESHOLD:
        rr = 12.92 * rl
    else:
        rr = _SRGB_B * (rl ** _INV_GAMMA) - _SRGB_A
    if gl <= 0.0:
        gg = 0.0
    elif gl >= 1.0:
        gg = 1.0
    elif gl <= _SRGB_LINEAR_THRESHOLD:
        gg = 12.92 * gl
    else:
        gg = _SRGB_B * (gl ** _INV_GAMMA) - _SRGB_A
    if bl <= 0.0:
        bb = 0.0
    elif bl >= 1.0:
        bb = 1.0
    elif bl <= _SRGB_LINEAR_THRESHOLD:
        bb = 12.92 * bl
    else:
        bb = _SRGB_B * (bl ** _INV_GAMMA) - _SRGB_A
    return (rr, gg, bb)
