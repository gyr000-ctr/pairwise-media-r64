"""imglocalcontrast 核心 API（初始未实现，仅标准库）。"""


class LocalContrast:
    def __init__(self, scales, gain, clamp):
        """构造"""
        raise NotImplementedError

    def weights(self):
        """尺度权重"""
        raise NotImplementedError

    def apply(self, image):
        """增强"""
        raise NotImplementedError
