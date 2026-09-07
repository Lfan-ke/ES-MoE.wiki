<p align="center">
  <a href="https://pypi.org/project/esmoe/"><img alt="PyPI" src="https://img.shields.io/pypi/v/esmoe?logo=pypi&logoColor=3776AB&label=&color=FFD43B"></a>
  <a href="https://pypi.org/project/esmoe/"><img alt="Python" src="https://img.shields.io/badge/3.10+-3776AB?logo=python&logoColor=white"></a>
  <a href="https://lfan-ke.github.io/ES-MoE/"><img alt="Docs" src="https://img.shields.io/badge/Docs-006DE0?logo=materialformkdocs&logoColor=white"></a>
  <a href="https://colab.research.google.com/github/Lfan-ke/ES-MoE/blob/main/notebooks/quickstart.ipynb"><img alt="Colab" src="https://img.shields.io/badge/Colab-F9AB00?logo=googlecolab&logoColor=white"></a>
  <a href="https://github.com/Lfan-ke/ES-MoE/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/AGPL--3.0-A42E2B?logo=gnu&logoColor=white"></a>
</p>

给 Ultralytics YOLO 装上专家稀疏 MoE 块的即插即用工具包：路由的负载均衡损失真的进优化器，不改 Ultralytics、不用 fork。

    pip install esmoe

    import esmoe

    model = esmoe.equip("yolo11n.yaml", weight=0.01)
    model.train(data="coco8.yaml", epochs=3, imgsz=320)

块把每张图交给不同感受野的卷积专家里的 top-k 个（核 3/5/7/9），路由器按图打分加权求和。YOLOv5 / v8 / v9 / v10 / 11 / 12 / 26 与 YOLO-Master 适配版都能装、都能训。

## 主要结论

![同 seed 配对的 mAP50 差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/effect.zh.svg)

两条臂都装了 ES-MoE 块，差别只在接线：**默认**沿用重编号，下游仍读块前的张量；**改接**把下游指向块的输出。默认接法的效应随主干代际单调衰减，从 YOLOv5n 的正值降到 YOLO26n 的负值。

三个 seed 不支持显著性检验（3/3 胜时 p = 0.125），因此「有效」只表述为方向一致的小幅改善。逐格判定见[判读线](https://lfan-ke.github.io/ES-MoE/JUDGMENT/)，交互版见[效应图](https://lfan-ke.github.io/ES-MoE/charts/)。

## 本 wiki

| 页 | 内容 |
|:--:|:--:|
| [[复现手册]] | 重跑协议矩阵，或从公开权重免训练复算 |
| [[数据留存]] | 课题期间的配对数据、分档与路由记录 |

教程与 API 见[文档站](https://lfan-ke.github.io/ES-MoE/)，进展见 [Issue #5](https://github.com/Lfan-ke/ES-MoE/issues/5)。
