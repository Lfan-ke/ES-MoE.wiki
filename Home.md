<p align="center">
  <a href="https://pypi.org/project/esmoe/"><img alt="Python" src="https://img.shields.io/badge/3.12+-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pypi.org/project/esmoe/"><img alt="PyPI" src="https://img.shields.io/pypi/v/esmoe?logo=pypi&logoColor=white&label=&color=3775A9"></a>
  <a href="https://lfan-ke.github.io/ES-MoE/"><img alt="Docs" src="https://img.shields.io/badge/Docs-006DE0?logo=materialformkdocs&logoColor=white"></a>
  <a href="https://colab.research.google.com/github/Lfan-ke/ES-MoE/blob/main/notebooks/quickstart.ipynb"><img alt="Colab" src="https://img.shields.io/badge/Colab-4285F4?logo=googlecolab&logoColor=white"></a>
  <a href="https://deepwiki.com/Lfan-ke/ES-MoE"><img alt="DeepWiki" src="https://img.shields.io/badge/DeepWiki-0F1B33?logo=bookstack&logoColor=white"></a>
  <a href="https://github.com/Lfan-ke/ES-MoE/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/AGPL--3.0-0F1B33?logo=gnu&logoColor=white"></a>
</p>

一个专家稀疏 MoE 块。torch、TensorFlow、Jax、Flax 各有原生实现，Keras 3 另有一份跨后端的实现，Ultralytics YOLO 一个调用接进去。路由器的平衡项计入训练损失、参与反向传播；不修改 Ultralytics，也不依赖分支。

```bash
uv add esmoe              # 块本身，只依赖 torch
uv add esmoe[tensorflow]  # TensorFlow 原生后端
uv add esmoe[jax]         # Jax 原生后端
uv add esmoe[flax]        # Flax 后端（flax.nnx）
uv add esmoe[keras]       # Keras 3 后端
uv add esmoe[yolo]        # Ultralytics 集成
```

```python
import esmoe
from torch import nn

net = nn.Sequential(nn.Conv2d(3, 64, 3, 2, 1), esmoe.ESMoE(kernels=[3, 5, 7], top_k=1))

model = esmoe.equip("yolo11n.yaml", weight=0.01)
model.train(data="coco8.yaml", epochs=3, imgsz=320)
```

路由器按整张图打分，从若干卷积专家中选出 k 个，输出为所选专家的加权和。`kernels` 决定每个专家的感受野与专家个数，`top_k` 决定几选几。YOLOv5、v8、v9、v10、11、12、26 七代官方主干与 YOLO-Master 分支均可嫁接并训练。

## 页面

| 页 | 内容 |
|:--:|:--:|
| [[复现手册]] | 重跑协议矩阵，或从公开权重免训练复算 |
| [[数据留存]] | 配对表、面积分档与路由记录 |
| [[同配置对照]] | 与 YOLO-Master 在同一协议下的四臂对照 |
| [Torch 集成](https://lfan-ke.github.io/ES-MoE/torch/) | 文档站：两个旋钮、辅助损失、往现成模型里插块 |
| [TensorFlow 集成](https://lfan-ke.github.io/ES-MoE/tensorflow/) | 文档站：tf.Module 上的原生实现 |
| [Jax 集成](https://lfan-ke.github.io/ES-MoE/jax/) | 文档站：init 与 apply 的纯函数实现 |
| [Flax 集成](https://lfan-ke.github.io/ES-MoE/flax/) | 文档站：nnx.Module，配 nnx.jit 与 nnx.grad |
| [Keras3 集成](https://lfan-ke.github.io/ES-MoE/keras/) | 文档站：跨 tensorflow / jax / torch 的一份实现 |
| [试玩](https://lfan-ke.github.io/ES-MoE/demo/) | 文档站：上传图片，在浏览器里跑模型并看逐块的专家选择 |
| [实验](https://lfan-ke.github.io/ES-MoE/experiments/) | 文档站：数据集、协议、流程与 25 张交互图 |
| [ES-MoE 与 YOLO](https://lfan-ke.github.io/ES-MoE/design/) | 文档站：块的结构，与 YOLO-Master、论文逐项对照 |

## 数据与协议

数据集为 VisDrone2019-DET：训练集 6,471 张、34.3 万个标注框，验证集 548 张；缩放到 800 像素后，框边长中位数约 14 像素。协议为 imgsz 800、120 epoch、batch 32、从零训练；31 格中 29 格有三个及以上 seed，同一 seed 的各臂在同一张卡上训练。满协议运行共 142 次、600 卡时。

数据集与运行分布见[实验 · 图 1–5](https://lfan-ke.github.io/ES-MoE/experiments/#fig-1)，一次实验经过的脚本见[图 6](https://lfan-ke.github.io/ES-MoE/experiments/#fig-6)。

## 主要结论

![同 seed 配对的 mAP50 差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/effect-zh.svg)

两臂都嫁接 ES-MoE，区别只在接线：**默认**接法沿用重编号，下游仍读块前的张量；**改接**把下游指向块的输出。

- **默认接法的符号随主干末端的结构分组。** SPPF 系为正，末端换成注意力块后贴零，区域注意力（12n）与 E2E 头（26n）为负；按版本号排列并不单调。（[图 9](https://lfan-ke.github.io/ES-MoE/experiments/#fig-9)）
- **结论只到方向，不到幅度。** 三个 seed 不支持显著性检验（3/3 为正时 p = 0.125）；同配置重复训练的差与效应同量级：曦云 C500 上混合精度五对平均 0.0045、最大 0.0130，全程 FP32 五对平均 0.0038、最大 0.0103。（[图 18](https://lfan-ke.github.io/ES-MoE/experiments/#fig-18)）

![对照臂配对差值](https://raw.githubusercontent.com/Lfan-ke/ES-MoE/main/docs/assets/alignment-zh.svg)

- **上游块内的两个默认设置在 v5n 上有效。** 输出归一化与训练期跑满专家均 3/3 为正；跑满专家在 v10n 上持平（+0.0001，1/3）。（[图 11](https://lfan-ke.github.io/ES-MoE/experiments/#fig-11)）
- **本包默认配方下，四块布局为负，差在块数。** v10n 与 v5n 上均 0/3；在 v10n 上把每块平衡项的权重降到四分之一、使总量与单块相同，仍为 0/3。换用上游整套配方后，同样的四块在两个框架里都为正。（[图 11](https://lfan-ke.github.io/ES-MoE/experiments/#fig-11)、[图 13](https://lfan-ke.github.io/ES-MoE/experiments/#fig-13)）
- **分派集中度不预测精度。** 81 个运行上 r = +0.044。（[图 19](https://lfan-ke.github.io/ES-MoE/experiments/#fig-19)）
- **平衡项防止出现死专家。** 去掉平衡项，6 个检查点都有两个死专家；权重 0.01 的 Switch 项在 66 个检查点里没有死专家。论文与上游的目标读按 top-k 重归一后的门控，对 top-k 之外的专家没有梯度，6 个检查点里 5 个出现死专家（[图 20](https://lfan-ke.github.io/ES-MoE/experiments/#fig-20)）；其中读门控的 GShard 压力与 Switch 同量级，死专家不是压力不够（[图 21](https://lfan-ke.github.io/ES-MoE/experiments/#fig-21)）。

逐格判定见[判读线](https://lfan-ke.github.io/ES-MoE/JUDGMENT/)，逐 seed 的交互图见[效果图](https://lfan-ke.github.io/ES-MoE/charts/)。

## 与 YOLO-Master 同配置对照

同一个模型、同一份协议，分别在上游分支与官方 Ultralytics 加本包上训练；三个 seed，每个 seed 的四臂同卡，共两轮。A、A0 是上游分支上的加块与去块，B、C 是官方 Ultralytics 上的本包加块与去块。

| 差（mAP50） | 第七轮（默认精度） | 第八轮（FP32） |
|:--:|:--:|:--:|
| A − A0 | +0.0122（3/3） | +0.0104（3/3） |
| B − C | +0.0126（3/3） | +0.0095（3/3） |
| (A − A0) − (B − C) | −0.0004（2/3） | +0.0009（2/3） |
| A − B | −0.0069（0/3） | +0.0046（2/3） |

两轮里，两侧加块按判读线都有效，块在两个框架里的作用都等效，两个实现整体相比（A − B）都无法判定。第七轮的 A − B 混有一项精度差：上游训练器在第 1 个 epoch 就关闭混合精度；第八轮四臂全程 FP32，排除了这项差异。第八轮 B − C 的 95% 区间跨零，按噪声底三档记为无法判定。

逐 seed 的数据见 [[同配置对照]]，图见[实验 · 图 12–17](https://lfan-ke.github.io/ES-MoE/experiments/#fig-12)。
