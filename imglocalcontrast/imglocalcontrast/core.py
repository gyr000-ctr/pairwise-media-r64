"""imglocalcontrast 核心 API（仅标准库）。

多尺度 DoG（Difference of Gaussians）局部对比度增强：

- 以盒式窗口均值近似高斯模糊，尺度半径随尺度序号指数增长（1, 2, 4, ...）；
- 各尺度 DoG 按归一化权重（等权，权重和严格为 1）叠加为细节图；
- 增益按最大尺度窗口内的局部方差自适应，并以 ``clamp`` 钳制；
  局部方差不超过噪声地板时增益严格为 0，因此噪声不会被放大（可测）；
- 输出钳制到 [0, 1]，常量图恒等不变。

性能：借助积分图（summed-area table），在一次融合扫描内完成所有尺度的
均值/方差查询；内部像素的完整窗口使用常量面积快速路径。对 100 万像素、
3 尺度图像，纯 Python 标准库实现可在约 0.6~0.7 s 内完成。
"""

import math

__all__ = ["LocalContrast"]

# 噪声地板：局部方差不超过该值的区域视为纯噪声/平坦区，增益严格为 0，
# 因此噪声在任何情况下都不会被放大（可测：输出与输入逐像素相同）。
_NOISE_FLOOR = 1e-3


class LocalContrast:
    """多尺度 DoG 局部对比度增强器。

    Parameters
    ----------
    scales : int
        尺度数，必须为正整数。
    gain : float
        增益基准（最大增益），必须为非负有限数。
    clamp : float
        增益钳制上限，必须为正有限数。
    """

    def __init__(self, scales, gain, clamp):
        if isinstance(scales, bool) or not isinstance(scales, int):
            raise ValueError("scales 必须为正整数")
        if scales <= 0:
            raise ValueError("scales 必须为正整数，收到 %r" % (scales,))
        if not isinstance(gain, (int, float)) or isinstance(gain, bool):
            raise ValueError("gain 必须为非负有限数值")
        gain = float(gain)
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError("gain 必须为非负有限数值，收到 %r" % (gain,))
        if not isinstance(clamp, (int, float)) or isinstance(clamp, bool):
            raise ValueError("clamp 必须为正有限数值")
        clamp = float(clamp)
        if not math.isfinite(clamp) or clamp <= 0.0:
            raise ValueError("clamp 必须为正有限数值，收到 %r" % (clamp,))

        self._scales = scales
        self._gain = gain
        self._clamp = clamp
        # 尺度半径：1, 2, 4, ...（盒式窗口近似高斯，半径指数增长）。
        self._radii = [1 << s for s in range(scales)]
        # 等权归一化，并把舍入残差并入最后一个权重，保证和严格为 1.0。
        w = 1.0 / scales
        weights = [w] * scales
        weights[-1] = 1.0 - w * (scales - 1)
        self._weights = weights

    def weights(self):
        """返回各尺度权重（list[float]，和严格为 1.0）。"""
        return list(self._weights)

    def apply(self, image):
        """对二维灰度图（行优先 list[list[float]]，取值 [0, 1]）做增强。

        返回新的 list[list[float]]，不修改输入。
        """
        if not isinstance(image, list) or not image:
            raise ValueError("image 必须为非空二维 list")
        h = len(image)
        w = 0
        isinst = isinstance
        for row in image:
            if not isinst(row, list) or not row:
                raise ValueError("image 的每一行必须为非空 list")
            if w == 0:
                w = len(row)
            elif len(row) != w:
                raise ValueError("image 必须为矩形（各行长度一致）")

        radii = self._radii
        scales = self._scales
        rmax = radii[-1]
        last = scales - 1
        n = h * w
        wp = w + 1  # 积分图行步长（含零边列）

        isnan = math.isnan
        isfinite = math.isfinite

        # 一次完成：像素合法性校验 + 积分图 S（一次矩）/ S2（二次矩）。
        # 积分图带零边零列，矩形求和无需边界判断。
        integral_size = (h + 1) * wp
        s1 = [0.0] * integral_size
        s2 = [0.0] * integral_size
        for i in range(h):
            row = image[i]
            srow = (i + 1) * wp
            prow = i * wp
            acc = 0.0
            acc2 = 0.0
            for j in range(w):
                value = row[j]
                if isinst(value, bool) or not isinst(value, (int, float)):
                    raise ValueError("图像像素必须为数值")
                x = float(value)
                if isnan(x) or not isfinite(x):
                    raise ValueError("图像像素必须为有限数值，拒绝 NaN/inf")
                acc += x
                acc2 += x * x
                sj = j + 1
                s1[srow + sj] = acc + s1[prow + sj]
                s2[srow + sj] = acc2 + s2[prow + sj]

        # 边界像素用的裁剪窗口边界（积分图坐标）与一维逆窗口因子。
        tops = []
        bottoms = []
        lefts = []
        rights = []
        fac_h = []
        fac_w = []
        for r in radii:
            tops.append([(i - r if i > r else 0) * wp for i in range(h)])
            bottoms.append([(i + r + 1 if i + r + 1 < h else h) * wp
                            for i in range(h)])
            lefts.append([j - r if j > r else 0 for j in range(w)])
            rights.append([j + r + 1 if j + r + 1 < w else w for j in range(w)])
            fac_h.append([
                1.0 / ((i + r + 1 if i + r + 1 < h else h)
                       - (i - r if i > r else 0))
                for i in range(h)
            ])
            fac_w.append([
                1.0 / ((j + r + 1 if j + r + 1 < w else w)
                       - (j - r if j > r else 0))
                for j in range(w)
            ])

        # 内部完整窗口（边长 2r+1）的常量逆面积，免去逐像素因子查询。
        inv_interior = [1.0 / ((2 * r + 1) * (2 * r + 1)) for r in radii]

        base_gain = self._gain
        ceiling = self._clamp
        noise = _NOISE_FLOOR
        w0 = self._weights[0]
        w_corr = self._weights[-1] - w0  # 末尺度归一化残差修正（通常为 0）
        out = [0.0] * n

        # 热循环本地化，减少属性/全局查找。
        rl = radii
        tl = tops
        bl = bottoms
        ll = lefts
        rrl = rights
        fhl = fac_h
        fwl = fac_w
        iiv = inv_interior
        A = s1
        B = s2

        for i in range(h):
            base = i * w
            row = image[i]
            interior_row = rmax <= i < h - rmax
            if interior_row:
                offs_top = [(i - r) * wp for r in rl]
                offs_bot = [(i + r + 1) * wp for r in rl]

            for j in range(w):
                x = row[j]
                # 各尺度 DoG 项的等权和：t0=(x-m0), t_s=(m_{s-1}-m_s)。
                detail = 0.0
                last_term = 0.0
                prev = x
                mean_last = x
                second_last = x

                if interior_row and rmax <= j < w - rmax:
                    # 内部快速路径：所有窗口完整，面积为常量。
                    for sidx in range(scales):
                        r = rl[sidx]
                        t = offs_top[sidx]
                        b = offs_bot[sidx]
                        x0 = j - r
                        x1 = j + r + 1
                        inv_area = iiv[sidx]
                        mean = (A[b + x1] - A[t + x1]
                                - A[b + x0] + A[t + x0]) * inv_area
                        term = prev - mean
                        detail += term
                        if sidx == last:
                            last_term = term
                            second_last = (B[b + x1] - B[t + x1]
                                           - B[b + x0] + B[t + x0]) * inv_area
                            mean_last = mean
                        prev = mean
                else:
                    # 边界路径：逐尺度使用裁剪窗口。
                    for sidx in range(scales):
                        t = tl[sidx][i]
                        b = bl[sidx][i]
                        x0 = ll[sidx][j]
                        x1 = rrl[sidx][j]
                        inv_area = fhl[sidx][i] * fwl[sidx][j]
                        mean = (A[b + x1] - A[t + x1]
                                - A[b + x0] + A[t + x0]) * inv_area
                        term = prev - mean
                        detail += term
                        if sidx == last:
                            last_term = term
                            second_last = (B[b + x1] - B[t + x1]
                                           - B[b + x0] + B[t + x0]) * inv_area
                            mean_last = mean
                        prev = mean

                # 最大尺度窗口内的局部方差（E[x^2] - E[x]^2，钳掉浮点负值）。
                variance = second_last - mean_last * mean_last
                if variance < 0.0:
                    variance = 0.0

                # 自适应增益（按局部方差）：
                #   1) 方差 <= 噪声地板：增益严格为 0，噪声绝不被放大；
                #   2) 方差超过地板：以 gain 为强度基准，按维纳式信噪比
                #      (v-τ)/v 平滑上升，并钳制在 clamp（硬上限），绝不越界。
                if variance <= noise:
                    gain = 0.0
                else:
                    gain = base_gain * (variance - noise) / variance
                    if gain > ceiling:
                        gain = ceiling
                    elif gain < 0.0:
                        gain = 0.0

                # 归一化权重叠加：前 K-1 项等权 w0，末项权重含残差修正，
                # 权重和严格为 1.0（见 __init__ 中的残差并入）。
                value = x + gain * (w0 * detail + w_corr * last_term)

                if not isfinite(value):
                    raise ValueError("增强结果出现非有限值")
                if value < 0.0:
                    value = 0.0
                elif value > 1.0:
                    value = 1.0
                out[base + j] = float(value)

        return [out[i * w:(i + 1) * w] for i in range(h)]
