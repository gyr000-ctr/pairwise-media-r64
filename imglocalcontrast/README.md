# imglocalcontrast

## 题面（可直接粘贴）

局部对比度增强（多尺度 + 限制增益）。约束：按多尺度 DoG 叠加且各尺度权重和为 1（≤1e-12）；增益必须按局部方差自适应且钳制（不得放大噪声，可测）；常量图不变（≤1e-12）；阶跃边两侧差保持 ≥80% 原始差；100 万像素不超过 800 ms；非法尺度数可区分报错。 工作目录为仓库内的 imglocalcontrast/。 验收：cd imglocalcontrast && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imglocalcontrast && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
