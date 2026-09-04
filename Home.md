给 Ultralytics YOLO 装上专家稀疏 MoE 块的即插即用工具包：一个块、三个调用，路由的负载均衡损失真的进优化器，不改 Ultralytics、不用 fork。

    pip install esmoe

    import esmoe

    model = esmoe.equip("yolo11n.yaml", weight=0.01)
    model.train(data="coco8.yaml", epochs=3, imgsz=320)

块把每张图交给不同感受野的卷积专家里的 top-k 个（核 3/5/7/9），路由器按图打分加权求和；`equip` 一次完成注册、嫁接、建模、接损失。四代主干（YOLOv8 / 11 / 12 / 26）与 YOLO-Master 适配版都能装、都能训，精度效应按预登记判读线逐格判定——结论与数字见[判读线](https://lfan-ke.github.io/ES-MoE/JUDGMENT/)，完整教程与 API 见[文档站](https://lfan-ke.github.io/ES-MoE/)（中英双语）。

## 本 wiki

| 页 | 内容 |
|:--:|:--:|
| [[复现手册]] | 从零一步步重跑协议矩阵，或从公开权重免训练复算每个数字 |
| [[数据留存]] | 犀牛鸟课题期间协议矩阵的全部配对数据、分档与路由记录 |

进展同步在 [Issue #5](https://github.com/Lfan-ke/ES-MoE/issues/5)。
