# imghistmatch

## 题面（可直接粘贴）

直方图匹配（到目标分布）。约束：匹配后 CDF 与目标 CDF 的逆差 ≤1e-6；映射单调不减（≤1e-12）；必须用分位映射而不是逐桶查表（中间值也要正确）；常量图映射到目标中位（≤1e-6）；100 万像素不超过 600 ms；非法目标直方图可区分报错。 工作目录为仓库内的 imghistmatch/。 验收：cd imghistmatch && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghistmatch && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
