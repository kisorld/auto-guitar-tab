# Auto Guitar Tab · 吉他自动扒谱工具（纯 CPU 优化版）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![CPU Optimized](https://img.shields.io/badge/Inference-Pure%20CPU-success.svg)](#核心特性与-cpu-优化)

输入任意一段音乐音频（**流行弹唱歌曲、无吉他的钢琴曲/电子乐、纯人声清唱、或原声木吉他独奏**），自动生成包含 **小节和弦走向 + 六线谱（TAB）/五线谱 + 变调夹（Capo）与开放指法建议 + 右手分解/扫弦编排** 的吉他谱，支持在浏览器中直接交互看谱、切换木吉他实录音源与慢速跟练试听。

---

## ✨ 功能亮点

- **流行弹唱与独奏双模式编排**
  - **日常吉他弹唱谱（`lead`）**：自动识别歌曲段落（前奏旋律 + 主歌低把位分解和弦 + 副歌民谣上下扫弦），提取人声主旋律与伴奏和弦，输出左手常用和弦按法图与右手节奏型练习建议。
  - **原版吉他声部扒谱（`guitar`）**：针对纯木吉他指弹/独奏音频，采用复音转录还原吉他声部。
  - **智能自动判断（`auto`）**：根据分离后的人声与吉他轨能量占比自动选择最合适的出谱模式。
- **智能调性与变调夹（Capo）推导**
  - 融合独立 Bass 轨根音增强与 Viterbi 小节和弦平滑解码，抑制弱拍杂音乱跳。
  - 自动计算最佳变调夹品位（如 `Eb` 调自动推荐 `Capo 3` 按 `C` 调指法、`Ab` 调推荐 `Capo 1` 按 `G` 调指法），并使用动态规划（DP）约束手掌跨度与把位平滑移动。
- **开箱即用的网页端与离线独立看谱 HTML**
  - 内置 FastAPI 网页端与 alphaTab 乐谱渲染引擎，预置钢弦民谣木吉他与古典尼龙弦两套高保真 SoundFont 音源，支持 `0.5x ~ 1.15x` 变速跟练、六线谱/五线谱切换与分轨独奏。
  - 每次扒谱自动生成独立的 `tab_viewer.html`、`chord_sheet.txt`（纯文本和弦弹唱谱）、`output.atex`（alphaTex）与 `score.json`（统一中间层数据）。

---

## 🚀 快速开始

### 环境要求

- **操作系统**：Windows 10 / 11（PowerShell 一键脚本），或 Linux / macOS（手动创建虚拟环境）
- **Python**：Python `3.11`（推荐通过官方安装包安装，确保 `py -3.11` 可用）
- **硬件**：无需独立显卡（纯 CPU 即可运行，推荐 16GB 内存）

### 1. 克隆仓库并初始化环境

在 PowerShell 中运行以下命令，脚本会自动创建隔离的双虚拟环境（避免 Demucs 与 Basic Pitch 依赖冲突）并配置本地 `FFmpeg`：

```powershell
git clone https://github.com/kisorld/auto-guitar-tab.git
cd auto-guitar-tab
.\setup.ps1
```

> **Linux / macOS 或手动安装**：可分别创建 `.venv-sep` 与 `.venv-amt` 两个 Python 3.11 虚拟环境，对应安装 `requirements-sep.txt` 与 `requirements-amt.txt`，并确保系统 `PATH` 中包含 `ffmpeg`。

### 2. 启动网页版（推荐）

```powershell
.\start_web.ps1
```

启动后浏览器会自动打开 `http://127.0.0.1:8000`，拖入 `MP3 / WAV / FLAC / M4A` 音频即可在线扒谱、看谱与变速试听。

### 3. 命令行一键出谱

```powershell
# 快速预览模式（先截取前 60 秒验证效果，纯 CPU 约 35~50 秒出谱）
.\run.ps1 "你的音乐.mp3" -Preview

# 完整全曲扒谱（支持 -Mode auto / lead / guitar）
.\run.ps1 "你的音乐.mp3" -Mode lead

# 纯单把吉他清录干声（跳过 Demucs 音源分离，几秒内出谱）
.\run.ps1 "吉他独奏.wav" -SkipSeparation
```

每次运行完成后，结果保存在 `jobs/<任务ID>/` 目录下：
- `tab_viewer.html`：独立看谱与试听网页（可直接双击在浏览器中打开）
- `chord_sheet.txt`：带段落划分、和弦按法与右手节奏口诀的纯文本弹唱谱
- `output.atex`：alphaTex 吉他谱源文件
- `score.json`：统一乐谱中间层 JSON 数据

---

## ⚡ 核心特性与 CPU 优化

1. **轻量 CPU 版 PyTorch + Basic Pitch ONNX Runtime**：无需 NVIDIA 显卡，避免数 GB 的 CUDA 依赖。
2. **Demucs 6 轨分离参数与线程调优**：采用 `htdemucs_6s` 分离 `vocals / guitar / bass / piano / drums / other`，默认限制 8 线程、`overlap=0.1`、`shifts=1`、`segment=7`，兼顾分离速度、内存占用与系统流畅度（均可在 [`config.yaml`](config.yaml) 中按需调整）。
3. **S1 音源分离与 S2 节拍检测并行调度**：节拍与强拍对齐在音源分离的同时并行完成，不额外增加等待时间。
4. **音频指纹缓存（`cache/`）**：同一首歌调整编排模式或参数二次生成时自动跳过音源分离，十余秒即可重新出谱。

---

## 🗂️ 项目结构与扩展架构

```text
auto-guitar-tab/
├── pipeline.py              # S0~S8 总调度流水线与独立 HTML 看谱器生成
├── config.yaml              # CPU 线程、音源分离、和弦平滑与吉他指法参数配置
├── utils_io.py              # 音频转码、FFmpeg 自动定位与中文路径安全读写
├── stages/
│   ├── sep/                 # S1 Demucs 6轨分离 & S2 节拍/强拍相位对齐
│   └── amt/                 # S3~S6 预处理、pYIN/Basic Pitch 转录、Viterbi 和弦识别与中间层构建
├── arrangers/
│   ├── base.py              # 乐器编排抽象基类 BaseArranger
│   └── guitar.py            # S7 变调夹选择、动态规划指法分配与弹唱/指弹多轨编排
├── exporters/
│   └── alphatex.py          # S8 alphaTex 乐谱与和弦图导出器
├── web/
│   ├── server.py            # FastAPI 后台服务与任务队列接口
│   ├── index.html           # 网页端交互界面与 alphaTab 同步播放器
│   ├── soundfonts/          # 内置钢弦民谣与古典尼龙弦木吉他 SoundFont 音源
│   └── vendor/              # alphaTab 前端引擎与 WebAudio 原声木吉他母带总线
├── tests/                   # 核心算法单元测试与合成测试音频生成器
├── setup.ps1                # Windows PowerShell 一键环境安装脚本
├── start_web.ps1            # 一键启动网页服务脚本
└── run.ps1                  # 命令行快速扒谱脚本
```

### 后续扩展示例
- **新增钢琴谱 / 简谱编排**：在 `arrangers/` 下继承 `BaseArranger` 实现处理 `score.json` 的新编排器。
- **新增 MusicXML / Guitar Pro 导出**：在 `exporters/` 下添加对应格式导出模块。
- **运行单元测试**：
  ```powershell
  .\.venv-amt\Scripts\pytest.exe
  ```

---

## 🙏 致谢与第三方开源组件

本项目基于以下优秀的开源项目构建：
- [Demucs](https://github.com/facebookresearch/demucs) — 多轨音乐音源分离
- [Basic Pitch](https://github.com/spotify/basic-pitch) — 轻量多音高音乐转录（ONNX Runtime）
- [librosa](https://github.com/librosa/librosa) — 音频特征、色度与 pYIN 基频分析
- [Beat This!](https://github.com/CPJKU/beat_this) — 音乐节拍与强拍检测
- [alphaTab](https://github.com/CoderLine/alphaTab) — 浏览器端六线谱/五线谱渲染与 SoundFont 合成器
- [FastAPI](https://github.com/fastapi/fastapi) — Web 服务端框架

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。
