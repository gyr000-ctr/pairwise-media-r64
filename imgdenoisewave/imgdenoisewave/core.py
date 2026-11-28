"""imgdenoisewave 核心 API（初始未实现，仅标准库）。"""


class WaveletDenoise:
    def __init__(self, levels, threshold):
        """构造"""
        raise NotImplementedError

    def transform(self, image):
        """正变换"""
        raise NotImplementedError

    def inverse(self, coeffs):
        """逆变换"""
        raise NotImplementedError

    def apply(self, image):
        """去噪"""
        raise NotImplementedError
