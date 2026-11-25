# pairwise-curling-sweep-curl

## 领域

游戏、图形与多媒体

## 主题

冰壶滑行扫冰

## 说明

扫冰面积积分、旋转随速度更新、共享痕迹写保护。

初始状态下 `gameplay/curling_sweep.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
