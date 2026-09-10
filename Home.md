<p align="center">
  <a href="https://pypi.org/project/esmoe/"><img alt="PyPI" src="https://img.shields.io/pypi/v/esmoe?logo=pypi&logoColor=3776AB&label=&color=FFD43B"></a>
  <a href="https://pypi.org/project/esmoe/"><img alt="Python" src="https://img.shields.io/badge/3.10+-3776AB?logo=python&logoColor=white"></a>
  <a href="https://lfan-ke.github.io/ES-MoE/"><img alt="Docs" src="https://img.shields.io/badge/Docs-006DE0?logo=materialformkdocs&logoColor=white"></a>
  <a href="https://colab.research.google.com/github/Lfan-ke/ES-MoE/blob/main/notebooks/quickstart.ipynb"><img alt="Colab" src="https://img.shields.io/badge/Colab-F9AB00?logo=googlecolab&logoColor=white"></a>
  <a href="https://github.com/Lfan-ke/ES-MoE/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/AGPL--3.0-A42E2B?logo=gnu&logoColor=white"></a>
</p>

给 Ultralytics YOLO 装专家稀疏 MoE 块的即插即用工具包。路由的负载均衡损失进优化器，不改 Ultralytics、不用 fork。

    pip install esmoe

    import esmoe

    model = esmoe.equip("yolo11n.yaml", weight=0.01)
    model.train(data="coco8.yaml", epochs=3, imgsz=320)

块按图选 top-k 个不同感受野的卷积专家（核 3/5/7/9），路由器打分加权求和。YOLOv5 / v8 / v9 / v10 / 11 / 12 / 26 与 YOLO-Master 适配版都能装、能训。

## 主要结论

![同 seed 配对的 mAP50 差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/effect.zh.svg)

两臂都装 ES-MoE，差别只在接线：**默认**沿用重编号，下游仍读块前张量；**改接**把下游指向块输出。默认接法的符号按**主干末端的结构**分组才是齐的——SPPF 系为正，末端换成注意力块后贴零，E2E 头转负；按版本号排并不单调，原「随代际单调衰减」的说法已撤回。

三个 seed 不支持显著性检验（3/3 胜时 p = 0.125），且**同配置跑两遍的差别与效应同量级**（曦云 C500 上 120 epoch 平均差 0.0045、最大 0.0130，五对），因此结论只到方向一层，不到幅度一层。

对照臂另有两条：上游块内部的两个默认（输出归一化、训练期跑满专家）在 v5n 上都是 3/3 为正，上游的四块布局在 v10n 与 v5n 上都是负的——v5n 正是单块增益最大的一代，换成四块后翻了符号；而 58 个运行上，分派集中度与配对差值的相关只有 **r = +0.160**——**路由塌缩与精度在这批数据上不相干**。

![对照臂配对差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/alignment.zh.svg)逐格判定见[判读线](https://lfan-ke.github.io/ES-MoE/JUDGMENT/)，交互版见[效果图](https://lfan-ke.github.io/ES-MoE/charts/)。

## 页面

| 页 | 内容 |
|:--:|:--:|
| [[复现手册]] | 重跑协议矩阵，或从公开权重免训练复算 |
| [[数据留存]] | 相关数据、分档与路由记录 |

[文档](https://lfan-ke.github.io/ES-MoE/)
