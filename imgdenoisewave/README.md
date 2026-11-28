# imgdenoisewave

## 题面（可直接粘贴）

小波域去噪（软阈值）。约束：必须实现可分离小波正逆变换且往返 ≤1e-9；软阈值与硬阈值的解析式一致（≤1e-12）；去噪后噪声标准差下降 ≥50% 而阶跃边保持 ≥70%；阈值可配且单调影响平滑度；100 万像素不超过 900 ms；非法阈值可区分报错。 工作目录为仓库内的 imgdenoisewave/。 验收：cd imgdenoisewave && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgdenoisewave && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
