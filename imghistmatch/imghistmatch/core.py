"""imghistmatch 核心 API（初始未实现，仅标准库）。"""


class HistMatch:
    def cdf(self, image):
        """CDF"""
        raise NotImplementedError

    def mapping(self, src, dst):
        """映射表"""
        raise NotImplementedError

    def apply(self, image, target):
        """匹配"""
        raise NotImplementedError
