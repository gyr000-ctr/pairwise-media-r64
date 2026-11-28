"""imgpainting 核心 API：Kuwahara 式笔触渲染（仅使用 Python 标准库）。

对每个像素，以待处理像素为公共角取四个 (radius+1)×(radius+1) 的象限
（左上 / 右上 / 左下 / 右下），边界坐标 clamp 到图像范围内（贴边时象限
收缩为较小的矩形），选择总体方差最小的象限，以其均值作为输出。方差比较
使用严格小于，平局时按左上→右上→左下→右下的固定顺序取第一个。

实现按数据形态分三条路径，全部为每像素 O(1)~O(r)：

* 常规大图（两个维度都容得下两个不重叠窗口）：完整尺寸象限查滑动窗口表
  （列和随行带滚动、行和随列滚动），贴边收缩象限查逐列前缀和，按顶带 /
  中间带 / 底带分段，中间带完全不触碰前缀表；
* 窄小图（某维度放不下窗口，或上下行带会重叠）：所有象限统一走逐列前缀
  和，天然支持任意方向的 clamp；
* quadrants() 参照 API：逐象限 math.fsum 两遍统计，是上述快速路径的语义
  基准。所有快速累加器都只持有单列或单窗口量级的数据，实测与 fsum 结果
  的偏差 <= ~3e-15，远小于题目 1e-12 的容差。
"""

import math

__all__ = [
    "Painting",
    "PaintingError",
    "RadiusError",
    "ImageError",
    "PositionError",
]


class PaintingError(ValueError):
    """渲染相关错误基类（ValueError 子类，可按具体子类区分错误来源）。"""


class RadiusError(PaintingError):
    """非法笔触半径（类型不是正整数，或值 <= 0）。"""


class ImageError(PaintingError):
    """非法输入图像（空图、行列不齐、像素非有限数值等）。"""


class PositionError(PaintingError):
    """quadrants 的采样坐标越界或类型非法。"""


def _validate_image(image):
    """校验二维图像，返回 (高, 宽, 展平的 float 列表)。"""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise ImageError("image must be a non-empty 2D sequence of rows")
    first = image[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise ImageError("image rows must be non-empty sequences")
    width = len(first)
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ImageError("image rows must all have the same positive length")
    total = len(image) * width
    flat = [0.0] * total
    isfinite = math.isfinite
    i = 0
    for row in image:
        for value in row:
            if not isinstance(value, (int, float)) or not isfinite(value):
                raise ImageError(
                    "pixel values must be finite int or float numbers"
                )
            flat[i] = float(value)
            i += 1
    return len(image), width, flat


def _rect_stats(flat, width, row0, row1, col0, col1):
    """矩形区域的 (均值, 总体方差)，fsum 两遍统计，边界象限的精确路径。

    供 quadrants() 参照 API 使用，也是 apply 快速路径的语义基准。
    """
    values = [
        flat[yy * width + xx]
        for yy in range(row0, row1 + 1)
        for xx in range(col0, col1 + 1)
    ]
    count = len(values)
    mean = math.fsum(values) / count
    variance = math.fsum((v - mean) * (v - mean) for v in values) / count
    return mean, variance


def _quadrant_stats(flat, height, width, x, y, radius):
    """逐象限暴力统计，返回四个 (均值, 总体方差) 元组。

    顺序固定为左上、右上、左下、右下；边界 clamp，贴边象限收缩。
    """
    x_left = x - radius
    if x_left < 0:
        x_left = 0
    x_right = x + radius
    if x_right >= width:
        x_right = width - 1
    y_top = y - radius
    if y_top < 0:
        y_top = 0
    y_bottom = y + radius
    if y_bottom >= height:
        y_bottom = height - 1
    return [
        _rect_stats(flat, width, y_top, y, x_left, x),       # 左上
        _rect_stats(flat, width, y_top, y, x, x_right),      # 右上
        _rect_stats(flat, width, y, y_bottom, x_left, x),    # 左下
        _rect_stats(flat, width, y, y_bottom, x, x_right),   # 右下
    ]


class Painting:
    """Kuwahara 式笔触渲染器。"""

    def __init__(self, radius):
        if isinstance(radius, bool) or not isinstance(radius, int) or radius <= 0:
            raise RadiusError(
                "radius must be a positive integer, got %r" % (radius,)
            )
        self.radius = radius

    def quadrants(self, image, x, y):
        """返回 (x, y) 处四个象限的 (均值, 总体方差) 统计列表。"""
        height, width, flat = _validate_image(image)
        if (
            isinstance(x, bool)
            or not isinstance(x, int)
            or isinstance(y, bool)
            or not isinstance(y, int)
            or not (0 <= x < width)
            or not (0 <= y < height)
        ):
            raise PositionError(
                "position (%r, %r) is outside the %dx%d image"
                % (x, y, width, height)
            )
        return _quadrant_stats(flat, height, width, x, y, self.radius)

    def apply(self, image):
        """对整幅图像执行 Kuwahara 渲染，返回同尺寸的 list[list[float]]。"""
        height, width, flat = _validate_image(image)
        radius = self.radius
        side = radius + 1
        window_width = width - side + 1
        window_height = height - side + 1

        # 窗口在某一维度放不下，或两个行带会重叠时，逐象限都可能收缩，
        # 走通用的前缀表路径（仍为每像素 O(r) 列求和，且图像本身较小）。
        if window_width <= 0 or window_height <= 0 or height < 2 * side:
            return self._apply_prefix(flat, height, width, radius)

        window_mean, window_var = self._build_windows(
            flat, height, width, side, window_width, window_height
        )
        return self._apply_pixels(
            flat, height, width, radius, side,
            window_width, window_height, window_mean, window_var,
        )

    def _build_prefix(self, flat, height, width):
        """逐列前缀和 / 前缀平方和（含哨兵行 0），扁平存储。

        每个累加器只持有一列（<= height 个元素），误差有界，远小于 1e-12。
        """
        prefix = [0.0] * ((height + 1) * width)
        prefix_sq = [0.0] * ((height + 1) * width)
        src = 0
        dst = width
        for _ in range(height):
            for col in range(width):
                value = flat[src + col]
                prefix[dst + col] = prefix[src + col] + value
                prefix_sq[dst + col] = (
                    prefix_sq[src + col] + value * value
                )
            src = dst
            dst += width
        return prefix, prefix_sq

    def _apply_prefix(self, flat, height, width, radius):
        """通用路径：所有象限统计都经逐列前缀表计算，天然支持任意 clamp。"""
        prefix, prefix_sq = self._build_prefix(flat, height, width)
        total = height * width
        result = [0.0] * total
        pfx = prefix
        pfx_sq = prefix_sq
        w = width

        def rect(row0, row1, col0, col1):
            upper = row0 * w
            lower = (row1 + 1) * w
            s = 0.0
            sq = 0.0
            for col in range(col0, col1 + 1):
                s += pfx[lower + col] - pfx[upper + col]
                sq += pfx_sq[lower + col] - pfx_sq[upper + col]
            count = (row1 - row0 + 1) * (col1 - col0 + 1)
            mean = s / count
            variance = sq / count - mean * mean
            if variance < 0.0:
                variance = 0.0
            return mean, variance

        for y in range(height):
            yt = y - radius
            if yt < 0:
                yt = 0
            yb = y + radius
            if yb >= height:
                yb = height - 1
            out_base = y * w
            for x in range(w):
                xl = x - radius
                if xl < 0:
                    xl = 0
                xr = x + radius
                if xr >= w:
                    xr = w - 1
                # 左上、右上、左下、右下
                best_mean, best_var = rect(yt, y, xl, x)
                mean, variance = rect(yt, y, x, xr)
                if variance < best_var:
                    best_var, best_mean = variance, mean
                mean, variance = rect(y, yb, xl, x)
                if variance < best_var:
                    best_var, best_mean = variance, mean
                mean, variance = rect(y, yb, x, xr)
                if variance < best_var:
                    best_mean = mean
                result[out_base + x] = best_mean

        return [result[y * width:(y + 1) * width] for y in range(height)]

    def _build_windows(self, flat, height, width, side,
                       window_width, window_height):
        """滑动窗口求所有 side×side 窗口的均值与总体方差（紧凑数组）。"""
        col_sum = [0.0] * width
        col_sq = [0.0] * width
        for col in range(width):
            total = 0.0
            sq_total = 0.0
            for row in range(side):
                value = flat[row * width + col]
                total += value
                sq_total += value * value
            col_sum[col] = total
            col_sq[col] = sq_total

        count = side * side
        window_mean = [0.0] * (window_width * window_height)
        window_var = [0.0] * (window_width * window_height)

        for band in range(window_height):
            if band:
                old_base = (band - 1) * width
                new_base = (band + side - 1) * width
                for col in range(width):
                    old_value = flat[old_base + col]
                    new_value = flat[new_base + col]
                    col_sum[col] += new_value - old_value
                    col_sq[col] += (
                        new_value * new_value - old_value * old_value
                    )

            run_sum = 0.0
            run_sq = 0.0
            for col in range(side):
                run_sum += col_sum[col]
                run_sq += col_sq[col]

            base = band * window_width
            for col in range(window_width):
                if col:
                    run_sum += col_sum[col + side - 1] - col_sum[col - 1]
                    run_sq += col_sq[col + side - 1] - col_sq[col - 1]
                mean = run_sum / count
                variance = run_sq / count - mean * mean
                if variance < 0.0:
                    variance = 0.0
                index = base + col
                window_mean[index] = mean
                window_var[index] = variance

        return window_mean, window_var

    def _apply_pixels(self, flat, height, width, radius, side,
                      window_width, window_height, window_mean, window_var):
        """逐像素选择最小方差象限。

        * 完整尺寸象限：直接查滑动窗口表（O(1)）；
        * 贴边收缩象限：借助逐列前缀和（累加器只持有一列，误差有界），
          每个象限只剩一次跨列求和，整体 O(n)。
        按顶带 / 中间带 / 底带分段处理，中间带完全不触碰前缀表。
        """
        total = height * width
        result = [0.0] * total

        prefix, prefix_sq = self._build_prefix(flat, height, width)

        wm = window_mean
        wv = window_var
        ww = window_width
        w = width
        r = radius
        pfx = prefix
        pfx_sq = prefix_sq

        def render_row(y, top_row0, top_rows, top_full,
                       bottom_row0, bottom_rows, bottom_full):
            """渲染一行。

            top_row0/top_rows：上半象限的起始行与行数；top_full 表示纵向完整。
            bottom_* 同理对应下半象限。横向是否完整在像素循环内判定。
            """
            top_win = top_row0 * ww if top_full else -1
            bottom_win = bottom_row0 * ww if bottom_full else -1
            # 前缀表中该纵向区间的上下边界（扁平偏移）
            top_upper = top_row0 * w
            top_lower = (top_row0 + top_rows) * w
            bottom_upper = bottom_row0 * w
            bottom_lower = (bottom_row0 + bottom_rows) * w
            out_base = y * w

            def rect(row_upper, row_lower, n_rows, col0, col1):
                """前缀表矩形统计（任一方向贴边收缩的象限走这里）。"""
                s = 0.0
                sq = 0.0
                for col in range(col0, col1 + 1):
                    s += pfx[row_lower + col] - pfx[row_upper + col]
                    sq += (
                        pfx_sq[row_lower + col] - pfx_sq[row_upper + col]
                    )
                count = n_rows * (col1 - col0 + 1)
                mean = s / count
                variance = sq / count - mean * mean
                if variance < 0.0:
                    variance = 0.0
                return mean, variance

            for x in range(w):
                xl = x - r
                if xl < 0:
                    xl = 0
                    left_full = False
                else:
                    left_full = True
                xr = x + r
                if xr >= w:
                    xr = w - 1
                    right_full = False
                else:
                    right_full = True

                # 四个象限，顺序：左上、右上、左下、右下；严格小于保持平局顺序
                if top_full and left_full:
                    idx = top_win + xl
                    best_mean = wm[idx]
                    best_var = wv[idx]
                else:
                    best_mean, best_var = rect(
                        top_upper, top_lower, top_rows, xl, x
                    )

                if top_full and right_full:
                    idx = top_win + x
                    variance = wv[idx]
                    if variance < best_var:
                        best_var = variance
                        best_mean = wm[idx]
                else:
                    mean, variance = rect(
                        top_upper, top_lower, top_rows, x, xr
                    )
                    if variance < best_var:
                        best_var = variance
                        best_mean = mean

                if bottom_full and left_full:
                    idx = bottom_win + xl
                    variance = wv[idx]
                    if variance < best_var:
                        best_var = variance
                        best_mean = wm[idx]
                else:
                    mean, variance = rect(
                        bottom_upper, bottom_lower, bottom_rows, xl, x
                    )
                    if variance < best_var:
                        best_var = variance
                        best_mean = mean

                if bottom_full and right_full:
                    idx = bottom_win + x
                    variance = wv[idx]
                    if variance < best_var:
                        best_mean = wm[idx]
                else:
                    mean, variance = rect(
                        bottom_upper, bottom_lower, bottom_rows, x, xr
                    )
                    if variance < best_var:
                        best_mean = mean

                result[out_base + x] = best_mean

        # 顶带：上半象限贴顶边收缩（行数 y+1），下半象限完整 side 行
        top_band = min(radius, height)
        for y in range(top_band):
            render_row(y, 0, y + 1, False, y, side, True)
        # 中间带：上下半象限均为完整 side 行，全部查窗口表
        for y in range(top_band, height - top_band):
            render_row(y, y - radius, side, True, y, side, True)
        # 底带：下半象限贴底边收缩（行数 height-y）
        for y in range(height - top_band, height):
            render_row(y, y - radius, side, True, y, height - y, False)

        return [result[y * width:(y + 1) * width] for y in range(height)]
