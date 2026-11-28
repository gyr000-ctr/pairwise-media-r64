# imgpainting

## 题面（可直接粘贴）

笔触渲染（Kuwahara 式）。约束：每个像素取四象限中方差最小者的均值，与逐象限暴力对照 ≤1e-12；笔触半径可配且边界 clamp；常量图不变（≤1e-12）；输出与输入的直方图相关性 ≥0.9；100 万像素不超过 900 ms；非法半径可区分报错。 工作目录为仓库内的 imgpainting/。 验收：cd imgpainting && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpainting && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
