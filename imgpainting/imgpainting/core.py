"""imgpainting 核心 API（初始未实现，仅标准库）。"""


class Painting:
    def __init__(self, radius):
        """构造"""
        raise NotImplementedError

    def quadrants(self, image, x, y):
        """四象限统计"""
        raise NotImplementedError

    def apply(self, image):
        """渲染"""
        raise NotImplementedError
