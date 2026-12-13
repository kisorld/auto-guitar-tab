# 第三方组件与素材

本项目代码沿用仓库根目录的 [MIT 许可](LICENSE)。独立组件遵循各自附带的许可和使用条件。发行包保留第三方声明。

## 发行包中的组件

| 组件 | 来源 | 随附文件 |
| --- | --- | --- |
| alphaTab 1.3.0 及其合成器 | [该版本源码](https://github.com/CoderLine/alphaTab/tree/44729cbb367cfd884634b366662d6c1a95b7b9a0) 和 [上游归属说明](https://next.alphatab.net/docs/attribution) | [版权头与源码地址](web/vendor/alphatab/LICENSE.header)、[MPL 2.0](web/vendor/alphatab/LICENSE) |
| Bravura 乐谱字体 | [Steinberg Bravura](https://github.com/steinbergmedia/bravura) | [SIL Open Font License](web/vendor/alphatab/font/Bravura-OFL.txt) |

原仓库内的 alphaTab 脚本与字体继续原样使用。离线 HTML 内嵌渲染脚本、WOFF2 字体、音源与许可文本，并在页面底部提供查阅入口。

## 音源和示例

原仓库的两份录音音源没有附上可独立确认的再分发说明。源码工作区保留原始 SF2，开发者使用原始录音导出的网页也会含有相应音源。公开分发时请先核实其使用条件。

`scripts/build_release.py` 不读取上述录音文件。它用 [合成脚本](scripts/make_soundfonts.py) 生成同名的钢弦和尼龙弦 SoundFont，供发行 ZIP 与独立示例 HTML 使用。算法以谐波、衰减、拨弦瞬态和共鸣模拟琴弦，未引入外部录音。文件格式参考 [SoundFont 2.04 规范](https://www.polyphone.io/doc/files/sf_specifications_v2.04.pdf)。

`web/examples.py` 定义了三段练习和一段程序合成的示例录音。首页插画见 [生成记录](docs/ARTWORK.md)。

## 安装时获取的依赖

安装包不附带 Python 环境、PyTorch、Demucs 权重或 FFmpeg 二进制。安装时会下载项目依赖，具体版本见根目录的 requirements 文件。主要组件包括 [PyTorch](https://pytorch.org/)、[Demucs](https://github.com/facebookresearch/demucs)、[Basic Pitch](https://github.com/spotify/basic-pitch)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)、[librosa](https://github.com/librosa/librosa)、[imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg)、[FastAPI](https://github.com/fastapi/fastapi) 与 [Jinja](https://github.com/pallets/jinja)。

如需另行分发包含依赖或模型的整机镜像，请逐项核对相应的许可和模型使用条件。导入和分享音乐时也请确认有权使用相关内容。
