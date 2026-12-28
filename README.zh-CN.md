# 长安的一天

[English](README.md) · [走进长安](https://a-day-in-changan.pages.dev) · [看影片](https://github.com/flowith-ai/a-day-in-changan/releases/download/v1.0.0/a-day-in-changan.mp4) · [在 Flowith 上打开](https://flowith.io/community/a-day-in-changan)

![清晨从西北方向看整座长安](docs/dawn.jpg)

**一镜到底 · 84 平方公里 · 238,786 座房子 · 4,023 个人和牲口 · 全部用代码建，在一台笔记本上用 Blender 渲染**

公元 750 年前后，长安很可能是世界上最大的城。木头房子早就没了，留下来的是地下的街道格局，上世纪五六十年代考古工作者一段一段量过，还有当时住在城里的人写下的字。

这个项目把这座城按原尺寸放了回去。影片是一次不断的飞行，从天刚亮到日暮：晨鼓响，城门开，镜头越过城墙，下午三点落进西市的街上，最后几声暮鼓里再升起来，看城门关上。片子放完，城还开着，可以走进去。

| 里坊 | 西市 | 日暮 |
| --- | --- | --- |
| ![大街旁一排排的坊](docs/wards.jpg) | ![西市的一条街](docs/street.jpg) | ![傍晚的城](docs/dusk.jpg) |

## 走进去

**[打开这座城](https://a-day-in-changan.pages.dev)**

影片放到哪里都能停。镜头慢下来，你就站在那儿。可以四面看，可以从一个坊飞到另一个坊，也可以沿着西市的街往前走，经过骆驼和胡饼炉。写个名字，它会挂到街边的幌子上，跟着布的褶子走。

手机浏览器就能开，不用装东西。

## 在 Flowith 上打开

**[在 Flowith 上打开这个项目](https://flowith.io/community/a-day-in-changan)**

智能体、模型、素材和算力都在 Flowith 的一张画布上。这个项目由许多很不一样的活拼成：读考古报告、写几何、剪声音、一帧一帧查片子。放在一张画布上，它们彼此挨着，几个智能体可以同时干，每件活用最合适的模型。影片、城的尺寸、每一处的依据和源码都在里面。看到什么都可以问，也可以说说你接下来想建什么。

## 自己渲染

需要 [Blender 5.3](https://www.blender.org/download/)、Python 3.9 或更新、FFmpeg，约 12 GB 磁盘和 32 GB 内存。成片是在 Apple M5 Max 上渲的。

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python3 fetch.py city
tools/bl.sh scene/film.py still 2440 960 64 live=data/crowd.npz sun=route skyaz=246
.venv/bin/python tools/still.py still 2440
```

倒数第二行渲第 2440 帧，下午的十字街口。最后一行像冲洗照片一样把它调出来，存成 `out/still_02440.jpg`。载入整座城要一两分钟，之后全高清平均一帧九秒。

整部片分三段渲，每段一片天，互相重叠，最后一起调：

```sh
tools/bl.sh scene/film.py ga 0-647 1920 64 blur=.4 sun=route live=data/crowd.npz skyaz=94 sky=qwantani_sunrise_puresky cloud=0
tools/bl.sh scene/film.py gb 568-3602 1920 64 blur=.4 sun=route live=data/crowd.npz skyaz=246 hook=patch
tools/bl.sh scene/film.py gc 3523-4159 1920 64 blur=.4 sun=route live=data/crowd.npz skyaz=266 sky=kloppenheim_06_puresky cloud=0
.venv/bin/python tools/develop.py
```

断了再跑一次就接着来。光、雾和曝光都在渲完之后定，想把下午调成傍晚，改 [tools/grade.py](tools/grade.py) 就行，不用重渲。

想在城里任何地方拍一张全景，在 [walk/points.json](walk/points.json) 里加一个点，再跑 [scene/panorama.py](scene/panorama.py)。

## 这座城怎么来的

| 部分 | 做什么 |
| --- | --- |
| [城的尺寸](city/plan.py) | 城墙、里坊、城门、宫殿和两市，单位是米，依据 1978 年发表的勘测。[plan.json](city/plan.json) 是纯数据，单独拿去用也行，这是[图](docs/plan.png) |
| [排布](scene/city.py) | 按唐代人写下的规矩，把尺寸变成 238,786 座房子、717,650 段墙和 155,065 棵树 |
| [房子](lib/arch.py) | 唐代的铺子、殿和楼，从柱、斗拱、瓦一件件生成 |
| [西市](scene/market.py) | 东北角十字街口，做到能走近看：车辙、水沟、摊子、货、布棚 |
| [人](lib/kit_people.py) | 十九个人。衣服按唐代的平裁法裁片，穿到会动的身上解算 |
| [牲口](lib/kit_animals.py) | 双峰驼、牛、驴，带驮架、挽具和一根根长出来的毛 |
| [人流](scene/flow.py) | 整部片里每个人的路线一次排好，脚不打滑，人不穿人，也不会在画面里凭空冒出来 |
| [镜头](scene/route.py) | 一条从天上到眼前再回去的路 |
| [光](tools/grade.py) | 太阳、天光、雾分开渲，再像照片一样合起来。清晨、白天、日暮是一条连续的曝光 |
| [声音](sound/mix.py) | 实地录音摆到画面里的位置上。鼓的回声由这座城自己的墙算出来 |
| [走进去](walk/) | 带深度的全景，加一个用 [three.js](https://threejs.org/) 在它们之间走动的网页 |

Blender 文件里的物体和材质用中文名，代码按名字找它们。[对照表在这里](docs/scene-names.md)。

只拿用得上的那部分就好。城的尺寸、造房子、解布料、排人流，每一块都能单独用。

## 哪些有依据，哪些是推断

城的大小、大街的宽度、两市和它们的街道、水沟、铺子，按发表过的考古材料做。屋顶式样、铺面、层高、谁站在哪、鼓的音色是推断。房子的座数也是推断，按坊的大小排满得来。

[依据页](docs/evidence.zh-CN.md)逐条写了出处。如果你知道得更准，请开一个 issue。研究这段历史的人愿意指正，对这个项目最有用。

片尾的字幕和幕后画面不在这个仓库里。

## 权利

软件用 [MIT 许可](LICENSE)。城的数据和我们自己做的模型用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。影片和声音另有条款。使用时请保留[素材出处](CREDITS.md)。
