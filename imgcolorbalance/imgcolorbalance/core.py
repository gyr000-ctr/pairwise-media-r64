"""imgcolorbalance 核心 API（初始未实现，仅标准库）。"""


class ColorBalance:
    def __init__(self, shadows, mids, highs):
        """构造"""
        raise NotImplementedError

    def weights(self, y):
        """三段权重"""
        raise NotImplementedError

    def apply(self, rgb):
        """应用"""
        raise NotImplementedError
