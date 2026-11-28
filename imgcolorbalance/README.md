# imgcolorbalance

## 题面（可直接粘贴）

色彩平衡（阴影/中间调/高光三段权重）。约束：三段权重由亮度按平滑窗函数给出且和为 1（≤1e-12）；每段增益独立且作用在 Lab 的 a/b 轴（保持 L，≤1e-6）；强度 0 恒等（≤1e-12）；必须在亮度上单调过渡无突变（相邻差有上界）；100 万像素不超过 700 ms；非法权重可区分报错。 工作目录为仓库内的 imgcolorbalance/。 验收：cd imgcolorbalance && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcolorbalance && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明

`imgcolorbalance.ColorBalance(shadows, mids, highs)`，每段为长度 3 的增益
（分量取值 `[0, 1]`）：

- `weights(y)`：由归一化亮度 `y∈[0,1]` 返回 `[阴影, 中间调, 高光]` 权重。
  阴影/高光用互补的 `smoothstep` 窗，中间调取剩余，因此三者和恒为 1（误差 0）。
  权重随亮度单调、C1 平滑过渡。
- `apply(rgb)`：对一个三元像素返回三元 `tuple`；对像素序列返回同结构的
  `list`（支持行/多行嵌套）。逐像素在 sRGB↔线性光↔XYZ 间转换，增益经三段权重
  加权后作用于 Lab 的 `a*/b*`，并**精确保持 `L*`**（只保留 XYZ 的 Y 不变即可）。
  越界颜色沿偏移方向解析收缩，输出始终在 `[0,1]` 且 `L*` 不变。
- 三段全零时严格恒等（返回原值，误差 0）。
- 非法增益、非法 `y`、越界/NaN 像素均抛出可区分的 `ValueError`。

100 万像素（全部不同颜色）约 0.59 s，低于 700 ms 上限。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
