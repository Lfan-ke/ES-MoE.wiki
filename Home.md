面向 Ultralytics YOLO 的专家稀疏 MoE 块：一个块、三个调用，路由的负载均衡损失真的进优化器。

| | |
|:--:|:--:|
| 安装 | `pip install esmoe`（[PyPI](https://pypi.org/project/esmoe/)，当前 0.1.4） |
| 文档 | [文档站](https://lfan-ke.github.io/ES-MoE/)（中英双语） |
| 实验记录 | [results/](https://github.com/Lfan-ke/ES-MoE/tree/main/results)（每轮一条 JSON） |
| 权重 | [`checkpoints` 分支](https://github.com/Lfan-ke/ES-MoE/tree/checkpoints)（36 个 `best.pt`，Git LFS） |
| 进展 | [[周报]] |

    import esmoe

    model = esmoe.equip("yolo11n.yaml", weight=0.01)
    model.train(data="coco8.yaml", epochs=3, imgsz=320)

## 进展快照（2026-09-04）

协议矩阵跑满：四代主干 × 三臂 × 三 seed 共 36 轮（VisDrone 全量、800px、120 epoch、同 seed 配对），按预登记判读线逐格判定：

| 主干 | 默认嫁接 | rewire |
|:--:|:--:|:--:|
| YOLOv8n | 有效 +0.0025（2/3） | 有效 +0.0036（3/3） |
| YOLO11n | 有效 +0.0013（2/3） | 有效 +0.0004（2/3） |
| YOLO12n | 无效 −0.0018（0/3） | 持平 +0.0001（2/3） |
| YOLO26n | 无效 −0.0034（0/3） | 无效 −0.0005（1/3） |

默认嫁接的效应随主干代际单调衰减，`rewire` 在 12n、26n 把一致损失拉回持平；路由在四代上同构塌缩、无尺度分工。判定全文与预测对账见[判读线](https://lfan-ke.github.io/ES-MoE/JUDGMENT/)。
