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
| [Torch 集成](https://lfan-ke.github.io/ES-MoE/torch/) | 文档站：两个旋钮、辅助损失、往现成模型里插块 |
| [TensorFlow 集成](https://lfan-ke.github.io/ES-MoE/tensorflow/) | 文档站：tf.Module 上的原生实现 |
| [Jax 集成](https://lfan-ke.github.io/ES-MoE/jax/) | 文档站：init 与 apply 的纯函数实现 |
| [Flax 集成](https://lfan-ke.github.io/ES-MoE/flax/) | 文档站：nnx.Module，配 nnx.jit 与 nnx.grad |
| [Keras3 集成](https://lfan-ke.github.io/ES-MoE/keras/) | 文档站：跨 tensorflow / jax / torch 的一份实现 |
| [试玩](https://lfan-ke.github.io/ES-MoE/demo/) | 文档站：上传图片，在浏览器里跑模型并看逐块的专家选择 |
| [实验](https://lfan-ke.github.io/ES-MoE/experiments/) | 文档站：默认配置怎么选出来的，每个结论配一张图 |
| [设计](https://lfan-ke.github.io/ES-MoE/design/) | 文档站：块内部怎么算，包分几层，加一个后端要写什么 |
| [API](https://lfan-ke.github.io/ES-MoE/API/) | 文档站：全部参数与入口 |

## 证据

默认配置、逐 seed 的配对差与判读线都在文档站的[实验](https://lfan-ke.github.io/ES-MoE/experiments/)一页，图与数字一一对应。本维基只留三份归档：

| 页 | 内容 |
|:--:|:--:|
| [[复现手册]] | 重跑协议矩阵，或从公开权重免训练复算 |
| [[数据留存]] | 配对表、面积分档与路由记录 |
| [[同配置对照]] | 与 YOLO-Master 在同一协议下的四臂对照 |
