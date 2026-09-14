<p align="center">
  <a href="https://pypi.org/project/esmoe/"><img alt="Python" src="https://img.shields.io/badge/3.10+-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pypi.org/project/esmoe/"><img alt="PyPI" src="https://img.shields.io/pypi/v/esmoe?logo=pypi&logoColor=3776AB&label=&color=FFD43B"></a>
  <a href="https://lfan-ke.github.io/ES-MoE/"><img alt="Docs" src="https://img.shields.io/badge/Docs-006DE0?logo=materialformkdocs&logoColor=white"></a>
  <a href="https://colab.research.google.com/github/Lfan-ke/ES-MoE/blob/main/notebooks/quickstart.ipynb"><img alt="Colab" src="https://img.shields.io/badge/Colab-F9AB00?logo=googlecolab&logoColor=white"></a>
  <a href="https://deepwiki.com/Lfan-ke/ES-MoE"><img alt="DeepWiki" src="https://img.shields.io/badge/DeepWiki-131A2B?logo=bookstack&logoColor=white"></a>
  <a href="https://github.com/Lfan-ke/ES-MoE/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/AGPL--3.0-A42E2B?logo=gnu&logoColor=white"></a>
</p>

给 Ultralytics YOLO 接入专家稀疏 MoE 块的即插即用工具包。路由的负载均衡损失进优化器，不改 Ultralytics、不用 fork。

    pip install esmoe

    import esmoe

    model = esmoe.equip("yolo11n.yaml", weight=0.01)
    model.train(data="coco8.yaml", epochs=3, imgsz=320)

块按图选 top-k 个不同感受野的卷积专家（核 3/5/7/9），路由器打分加权求和。YOLOv5 / v8 / v9 / v10 / 11 / 12 / 26 与 YOLO-Master 适配版都能嫁接、能训。

## 数据与协议

VisDrone2019-DET：训练集 6,471 张、34.3 万个框，验证集 548 张，框边长中位数缩到 800 像素后约 14 像素。协议是 imgsz 800、120 epoch、batch 32、从零训练，31 格中 29 格至少三个 seed，同一 seed 的各臂在同一张卡上训练。满协议运行共 142 次、600 卡时。

数据集统计、实验流程图与全部交互式图表见文档站的[实验](https://lfan-ke.github.io/ES-MoE/experiments/)；块的结构、训练与推理的区别、与 YOLO-Master 的逐项对照见[ES-MoE 与 YOLO](https://lfan-ke.github.io/ES-MoE/design/)。

## 主要结论

![同 seed 配对的 mAP50 差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/effect-zh.svg)

两臂都嫁接 ES-MoE，差别只在接线：**默认**沿用重编号，下游仍读块前张量；**改接**把下游指向块输出。默认接法的符号要按**主干末端的结构**分组才一致：SPPF 系为正，末端换成注意力块后贴零，E2E 头转负；按版本号排并不单调。

三个 seed 不支持显著性检验（3/3 胜时 p = 0.125），且**同配置跑两遍的差别与效应同量级**（曦云 C500 上 120 epoch 平均差 0.0045、最大 0.0130，五对；全程 FP32 的五对为 0.0038、0.0103），因此结论只到方向一层，不到幅度一层。

对照臂另有几条。上游块内部的两个默认（输出归一化、训练期跑满专家）在 v5n 上都是 3/3 为正，跑满专家在 v10n 上持平（+0.0001，1/3）。上游的四块布局在 v10n 与 v5n 上都是 0/3；在 v10n 上把每块权重降到四分之一、辅助损失总量对齐单块后仍是 0/3：在本包默认配方下，差在块数，不在平衡压力。分派集中度不预测精度（81 个运行上 **r = +0.044**）；平衡项防的是**专家死掉**：去掉它，6 个检查点全部死掉两个专家，权重 0.01 的 Switch 项 66 个检查点一个没有。论文与上游的目标读按 top-K 重归一后的门控，对子集外的专家梯度恒为零，6 个检查点里 5 个有死专家。

![对照臂配对差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/alignment-zh.svg)

逐格判定见[判读线](https://lfan-ke.github.io/ES-MoE/JUDGMENT/)，交互版见[效果图](https://lfan-ke.github.io/ES-MoE/charts/)。

## 与 YOLO-Master 同配置对照

同一个模型、同一份协议，在上游分支与官方 Ultralytics 加本包上各训一遍，三个 seed、每个 seed 的四臂同卡，跑了两轮。

第七轮按各框架默认精度训练：块在两个框架里作用一致（差之差 −0.0004，等效），四块布局在两个框架里都有效（+0.0122 与 +0.0126，各 3/3），这与本包默认配方下四块全负相反，所以第五、六轮的四块结论只在 `recipe="esmoe"` 下成立。两个实现整体相比（A − B −0.0069）跨在判读线之间，记为无法判定，且混着一项精度差：上游训练器在第 1 个 epoch 就关掉混合精度。

第八轮四臂全程 FP32，摘掉这项混杂：差之差 +0.0009，仍等效；两侧加块按判读线都有效（上游 +0.0104、本包 +0.0095，各 3/3，mAP50-95 也都为正），本包一侧的区间跨零，按噪声底三档记为无法判定；A − B 翻为 +0.0046，仍无法判定。FP32 下同卡重复运行五对，平均差 0.0038、最大 0.0103，与混合精度同一量级，两套噪声底给出的档位相同。详见 [[同配置对照]]。

## 页面

| 页 | 内容 |
|:--:|:--:|
| [[复现手册]] | 重跑协议矩阵，或从公开权重免训练复算 |
| [[数据留存]] | 相关数据、分档与路由记录 |
| [[同配置对照]] | 与 YOLO-Master 在同一协议下的四臂对照 |
| [实验](https://lfan-ke.github.io/ES-MoE/experiments/) | 文档站：数据集、协议、流程与交互式图表 |
| [ES-MoE 与 YOLO](https://lfan-ke.github.io/ES-MoE/design/) | 文档站：块的结构与 YOLO-Master 逐项对照 |

[文档](https://lfan-ke.github.io/ES-MoE/)
