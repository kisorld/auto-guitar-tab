# 2.1.0 本机版发行说明

## 交付物

| 文件 | 适用场景 |
| --- | --- |
| `dist/Auto-Guitar-Tab-2.1.0.zip` | Windows 本机版。含源码、双击启动器、程序合成音源、前端、安装和验收脚本 |
| `dist/Auto-Guitar-Tab-2.1.0-demo.html` | 可直接离线播放的《山间晨光》，无需启动本地服务 |
| `dist/SHA256SUMS.txt` | 以上两个文件的 SHA-256 摘要 |

ZIP 需要 64 位 Python 3.11 和首次联网安装。没有内嵌虚拟环境、用户数据或模型权重。正式对外发布前，由仓库维护者确定发布渠道、发布标签及素材使用范围。避免把整个开发工作区压缩分发。

## 安装与自检

```powershell
py -3.11 --version
.\setup.ps1 -Dev
py -3.11 scripts/bootstrap.py --check
.\start_web.ps1 -NoBrowser
```

安装器先创建 `.venv-amt` 与 `.venv-sep`，支持 uv 与标准 pip。模型推理和 FFmpeg 检查通过后才创建 `.venv-amt/.agt-ready`。正常用户不需要 `-Dev`。手动下载的默认模型应放在 `.models/demucs/`，保持原名，重新运行安装脚本即可校验并生成配置。

- 默认模型为 [htdemucs_6s 权重](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th)，文件名 `5c90dfd2-34c22ccb.th`。
- SHA-256 为 `34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd`。校验失败时先将本地损坏文件移出模型目录，再重试安装。
- 基准环境为 64 位 Windows、Python 3.11.9、CPU 版 torch 与 torchaudio 2.5.1、Demucs 4.1.0、Basic Pitch 0.4.0、ONNX Runtime 1.32.0、librosa 0.11.0。可选 Beat This! 只在已安装且有模型时使用。
- 通过 `requirements-onnx.txt` 单独安装 Basic Pitch。其 Python 3.11 元数据会要求 TensorFlow，本项目显式选择包内 ONNX 模型和 CPU 执行器。因此 AMT 环境运行 `pip check` 可能提示缺少 TensorFlow。安装器实际执行一次 88 音高维度推理，另行载入分离模型，不需要安装 TensorFlow。
- 依赖 resampy 仍引用 `pkg_resources`，audioread 仍引用部分已弃用的 Python 模块。固定 setuptools 和 Python 版本保留兼容性。升级时需要一起重跑音频测试。

## 从源码验收

常规测试只需 `.venv-amt` 的应用和开发依赖。完整测试另需分离环境和默认模型。Node.js 24 用来运行仓库内的真实 alphaTab 解析与合成检查。Chrome 或 Playwright Chromium 用来运行实际浏览器测试，均无需登录浏览器账号。

```powershell
$py = ".\.venv-amt\Scripts\python.exe"
& $py -m ruff check .
node --check web/static/app.js
node --check web/static/player.js
node --check tests/check_playback.cjs
$env:AGT_TEST_AUDIO = "1"
& $py -m pytest -q
& $py scripts/build_release.py
& $py tests/browser_smoke.py --channel chrome --engine --demo dist/Auto-Guitar-Tab-2.1.0-demo.html
Get-FileHash dist/*.zip,dist/*.html -Algorithm SHA256
```

没有安装 Chrome 时，先执行 `& $py -m playwright install chromium`，再从浏览器测试命令中去掉 `--channel chrome`。常规开发可省略 `AGT_TEST_AUDIO` 和 `--engine`。命令行端到端音频测试在未设置该变量时会跳过。网站访问、库恢复和删除使用临时测试目录，不会向正式曲谱库写入任务。

仓库附带 [CI 配置](../.github/workflows/ci.yml)，使用 [checkout](https://github.com/actions/checkout)、[setup-python](https://github.com/actions/setup-python) 和 [setup-node](https://github.com/actions/setup-node)。Windows 与 Linux 常规任务检查源码、测试和构建，手动触发时另跑完整 CPU 测试。CI 不创建 GitHub Release。以下结果来自本地 Windows 验收，不代表远程 CI 已执行。

## 回归样本

本轮在 Windows 运行完整测试，76 项通过。另有 4 条来自 resampy 和 audioread 的弃用警告。浏览器验收、安装与独立启动检查另行执行。

《山间晨光》来自网页的「试用示例音频」，其余四段由 `tests/generate_test_songs.py` 合成。五段均从解码开始运行到 alphaTex，前三段另跑一次验证缓存。第四段经过 MP3 编码，包含 0.34 秒起始留白、拨弦时差和结尾静音。第五段检查 22 次切分起音、双音、扫弦与休止。另检查缺失音轨的重建、旧节拍缓存的更新和离线 HTML。

| 合成输入 | 实测路径 | BPM | 原调和指法 | 小节与和弦 |
| --- | --- | ---: | --- | --- |
| 木吉他分解和弦 | 跳过分离，独奏 | 120 | C 大调，免夹 | 4 小节，C · Am · F · G |
| 无吉他的高音旋律与降 E 伴奏 | 完整分离，弹唱 | 120 | 降 E 大调，夹 3 品按 C | 4 小节，C · Am · F · G |
| 山间晨光示例录音 | 跳过分离，独奏 | 88 | C 大调，免夹 | 4 小节，C · Am · F · G |
| 节奏稍有波动的分解和弦 MP3 | 跳过分离，独奏 | 89.6 | D 大调，夹 2 品按 C | 4 小节，C · G · Am · F |
| 切分伴奏 | 跳过分离，弹唱 | 96 | C 大调，免夹 | 4 小节，C · Am · F · G |

这些结果验证特定输入的节拍、小节和指法，不足以估计复杂歌曲的平均准确率。180 段实录的分曲风对照和复测命令见[伴奏识别和评估方法](ARCHITECTURE.md#伴奏识别和评估方法)。首页直接打开的《山间晨光》是 8 小节练习谱，上传示例只截取同一主题的 4 小节，二者长度不同。

在本次 Windows 验收机上，新解压环境首次通过 CLI 处理 8.5 秒的降 E 混音约用 76 秒。模型和依赖已预热时，另一次完整分离约用 19 秒。在同一进程命中分离与节拍缓存时，重做这段编配约用 0.5 秒。耗时随硬件、模型初始化和音频长度变化，不能据此线性推算整首歌曲的等待时间。

## 发行检查清单

- 检查 API、工作区授权、并发容量、取消与重试、崩溃恢复、一次性恢复文件、数据库版本和端口保护。覆盖四种真实音频格式，以及伪造后缀、超限、损坏和静音文件。
- 浏览器检查 320 至 1440 像素宽度、页面前进后退、上传后离开并返回、跨浏览器 404、筛选收藏、恢复与删除。用同一浏览器同时访问两个端口和不同数据目录，恢复其中一套后重新打开另一套曲谱。检查音色、速度、音轨、谱面、单小节循环、离线播放和打印。
- 以真实渲染器检查小节数量、每轨每小节时值、两种音色的非静音输出。打印样张检查中文标题、谱号、弦号、末小节和跨页边界。
- 构建时逐个读取允许的应用文件，重新合成两种音源。检查归档内容、重复路径、CRC 与 SF2 头。包外仅保留发行 ZIP、独立示例与校验清单。
- 解压到独立目录，检查 `start.cmd`、`setup.ps1`、`run.ps1`、`start_web.ps1` 和健康接口。不要复用其他电脑复制来的虚拟环境。

## 升级、备份与回退

升级前在每个需要保留的浏览器保存恢复文件，停止服务后完整复制 `AGT_DATA_DIR`。数据库和对应的 `workspaces` 要一起保留。如果存在 SQLite 的 WAL 和共享内存文件，应和主库一起备份。CLI 的 `jobs/` 需要另行备份。

新旧版放在不同的程序目录。可先将备份复制到测试目录，设置 `AGT_DATA_DIR` 指向该副本后验证。浏览器凭据按环境和数据路径区分，在新路径下需用备份前保存的文件恢复曲谱库。确认能打开原曲谱、下载、生成新任务后再切换正式数据。回退时停止新服务，重新使用旧程序与升级前尚未迁移的备份。不要用旧程序覆盖更高版本的数据库。

## 已知边界

- 本机应用只有浏览器凭据和本机目录隔离。没有公网账户登录、分布式任务调度或磁盘加密。
- 长录音会占用较多内存与缓存空间。取消任务在安全检查点生效，部分 CPU 推理步骤需要先完成。
- 首次安装需要访问 Python 包源、PyTorch CPU 软件源及模型地址。更换模型、可选插件和不同系统的兼容性需单独验证。
- 发行包使用合成音色。原始录音素材的说明与第三方声明详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
