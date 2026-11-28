# imgcolorbalance

## 题面（可直接粘贴）

色彩平衡（阴影/中间调/高光三段权重）。约束：三段权重由亮度按平滑窗函数给出且和为 1（≤1e-12）；每段增益独立且作用在 Lab 的 a/b 轴（保持 L，≤1e-6）；强度 0 恒等（≤1e-12）；必须在亮度上单调过渡无突变（相邻差有上界）；100 万像素不超过 700 ms；非法权重可区分报错。 工作目录为仓库内的 imgcolorbalance/。 验收：cd imgcolorbalance && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcolorbalance && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
