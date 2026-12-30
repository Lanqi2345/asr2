# 听迹 · 音频篡改检测

随着音频编辑技术的发展，人们可以通过删除、替换、插入等方式修改录音内容，从而改变说话人原本的表达含义。即使整段录音均由真人语音构成，也可能存在断章取义、观点篡改等问题。

系统默认使用深度融合检测，也可以切换声学特征检测和 WBD。可直接选择仓库附带的 20 条示例，也可上传自己的录音。

## 1. 获取代码并安装环境

**第一次试用，完成第 1、2 节即可。** 使用内置示例进行声学特征检测无需下载数据集。WBD 权重和实验结果未随仓库提供。

| 目标 | 需要的资源 | 章节 |
|---|---|---|
| 上传自己的录音，运行声学特征检测 | 仓库自带的 `scripts/detectors.json` | 1–2 |
| 使用默认的深度融合检测或 WBD | 作者发布的 WBD 检查点 | 3 |
| 使用 20 条内置示例 | 仓库中的 `examples/` | 2 |
| 下载完整 ADD 2023 Track 2 测试集（可选） | 官方分卷文件 | 4 |
| 查看实验入口和评分规则 | 对应实验的数据划分、参数和缓存 | 5 |

以下以 Windows、[Miniconda](https://www.anaconda.com/download/success) 和 [Git](https://git-scm.com/downloads/win) 为例。打开 Anaconda PowerShell Prompt，在想存放项目的目录执行以下命令。

```powershell
git clone https://github.com/Lanqi2345/asr2.git
Set-Location .\asr2
```

已有源码时，跳过克隆，直接进入项目根目录，例如 `Set-Location 'D:\Project\asr2'`。下文所有命令都从包含 `scripts/`、`web/` 和 `requirements-web.txt` 的目录运行。

```powershell
conda create -n asr2-hi python=3.11 -y
conda activate asr2-hi
python -m pip install -r requirements-web.txt
conda install -c conda-forge ffmpeg -y
ffmpeg -version
```

已有环境可跳过创建。FFmpeg 用于解码部分压缩音频。网页推理支持 CPU，PyTorch 检测到可用的 CUDA 设备时会自动使用 GPU。无需单独安装前端或训练模型。

## 2. 启动网页并完成第一次检测

以后每次在项目根目录启动，只需运行以下两行。

```powershell
conda activate asr2-hi
python scripts/server.py
```

看到 `Uvicorn running on http://127.0.0.1:8000` 后，打开 [听迹本地页面](http://127.0.0.1:8000)。保持终端开启，结束时按 `Ctrl+C`。继续安装模型或准备数据时，可先停止服务。

1. 从示例列表中任选一条录音，或选择“上传音频”，上传一段至少 2 秒、采样率不低于 8 kHz 的 WAV 录音。
2. **尚未下载权重时，将默认的“深度融合检测”切换为“声学特征检测”。**
3. 点击“开始检测”，确认页面显示录音风险等级和波形。

网页支持 WAV、MP3、M4A、FLAC、OGG、AAC、Opus 和 WMA。单个文件不超过 200 MB，时长不超过 5 分钟，所有声道合计最多 3200 万个采样值。多声道录音选取能量最大的声道。

## 3. 下载 WBD 权重并启用深度融合

1. 打开 [WBD 作者仓库的 Pre-trained checkpoints](https://github.com/caizexin/speechbrain_PartialFake#pre-trained-checkpoints)，点击 Google Drive，或[直接打开权重下载页](https://drive.google.com/file/d/1Ung_DQMikwBmFxokmSrPq7lSnohctRNm/view?usp=share_link)。下载完整检查点包。上游训练教程里的 `wav2vec2-base-960h` 单独使用无法运行本项目的 WBD。
2. 解压后将包含各个 `CKPT+epoch_*` 的 `checkpoints` 文件夹放入 `models/wbd/`。已有可运行的项目副本时，也可以直接复制整个 `models/wbd/`。以其中一组为例，目录应如下所示。

```text
models/wbd/checkpoints/
├── CKPT+epoch_54/
│   ├── CKPT.yaml
│   ├── front.ckpt
│   ├── back.ckpt
│   └── wav2vec.ckpt
└── …其他同级检查点目录
```

3. 在 `asr2-hi` 环境中检查模型选择结果。

```powershell
python -c "import sys, pathlib; sys.path.insert(0, 'scripts'); from features_wbd import checkpoint_dirs; print([p.name for p in checkpoint_dirs(pathlib.Path('models/wbd'))])"
```

程序按 `CKPT.yaml` 中的 EER 从低到高选五组。本项目现有权重选中 epoch 54、130、62、133、60（同分时顺序以程序为准）。保留完整目录和 `.gitattributes`，模型签名还包含 `scripts/features_wbd.py` 的文件字节，需保留 LF 换行。

4. 重新启动网页，用同一条录音分别执行 WBD 和深度融合检测。首次检测会加载模型并与 `scripts/detectors.json` 的签名核对。两种方法均返回风险等级即验证通过。仅启动服务不会加载权重。

### 检查全部示例

`examples/local/` 和 `examples/add/` 各包含 10 条 WAV。网页直接读取这两个目录，标注和校验信息保存在 `scripts/demo_samples.json`。请保留原文件名和音频内容。演示时可勾选“隐藏示例名称与类型”，检测后点击“查看标注”。

安装 WBD 权重后，可在 `asr2-hi` 环境运行以下命令，用三种方法检查全部 20 条录音。无需启动网页服务。

```powershell
python scripts/check_demo.py
```

输出包含真实位置、录音等级、命中数和标记时间，命中容差为 ±50 毫秒。全部通过时显示“20 条录音、60 项检测核对完成。”

## 4. 下载完整 ADD 2023 Track 2 测试集（可选）

网页演示和上述检查均可跳过本节。`examples/add/` 中的 10 条 WAV 原样选自 Jiangyan Yi 和 Chu Yuan Zhang 发布的 [ADD 2023 Challenge Track 2 Evaluation Dataset](https://doi.org/10.5281/zenodo.12176904)，沿用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 许可。使用数据集时请按发布页要求引用 Yi 等人的论文 *ADD 2023: the Second Audio Deepfake Detection Challenge*。

从 [Zenodo 官方发布页](https://zenodo.org/records/12176904) 下载全部三个分卷 `track2-test.tar.gz.00`、`.01`、`.02`（共约 5.2 GB，许可为 CC BY-NC-ND 4.0）。先创建目录，将分卷原名保存到 `raw`，并预留合并包和解压文件的空间。

```powershell
$add = 'data/external/add2023'
New-Item -ItemType Directory -Force -Path "$add/raw", "$add/extracted"
```

下载完成后，核对下列命令打印的 MD5 与发布页一致，再按编号以二进制方式合并、解压。已有完整包时跳过合并。

```powershell
Get-FileHash "$add/raw/track2-test.tar.gz.0?" -Algorithm MD5
$out = [System.IO.File]::Open((Join-Path (Get-Location) "$add/track2-test.tar.gz"), 'CreateNew', 'Write')
try {
    foreach ($suffix in '00','01','02') {
        $part = Get-Item "$add/raw/track2-test.tar.gz.$suffix" -ErrorAction Stop
        $stream = $part.OpenRead()
        try { $stream.CopyTo($out) } finally { $stream.Dispose() }
    }
} finally { $out.Dispose() }
tar -xzf "$add/track2-test.tar.gz" -C "$add/extracted"
Test-Path "$add/extracted/Track2/test/label.txt"
Test-Path "$add/extracted/Track2/test/wav/ADD2023_T2_E_00038698.wav"
```

两个检查都应返回 `True`。完整测试集用于实验，不会改变网页的 20 条固定示例。

## 5. 判定与实验

声学特征检测按五项特征的分类得分判断，深度融合检测在 WBD 峰值附近用 LPC 精定位后结合五项声学特征和 WBD 峰值评分。两者的录音分取最高候选分。WBD 的录音分取最高四帧的平均值，局部风险按单帧评分显示，因此两个等级可能不同。局部等级沿用录音阈值，仅供复听参考，未经单独校准。

系统双阈值来自 ADD 验证集。低阈值对应召回率至少 95% 的目标，高阈值对应误报率不超过 5% 的目标。分数达到低阈值进入中风险，达到高阈值进入高风险。这些目标不保证在其他录音环境中成立。

`scripts/compare_add_only.py five` 是单阈值对比实验，需要已有 ADD 数据划分和特征缓存。实验输出不会自动替换正式参数。`run_unified.py predict` 和 `run_wbd.py predict` 与网页共用检测策略。`run_unified.py evaluate`、`run_wbd.py legacy-predict` 和 `compare_fusion_f1.py` 用于复现早期实验。

网页依赖见 `requirements-web.txt`。需要完整实验依赖时，在单独的 Python 3.11 环境运行 `python -m pip install -r requirements.txt`。其中包含 GitHub 下载项。仅下载 ADD 分卷无法复现全部历史实验，例如 `scripts/study_add23.py` 还读取 `data/external/add2023/manifest.csv`。该清单及历史缓存未随 Git 发布，复现原实验需另行获取。

## 6. 常见问题

| 现象 | 处理方法 |
|---|---|
| 终端无法识别 `conda` | 从开始菜单打开 Anaconda PowerShell Prompt |
| 找不到 `scripts/server.py` | 确认当前目录包含 `scripts/`、`web/` 和 `requirements-web.txt` |
| 出现 `ModuleNotFoundError` | 激活 `asr2-hi` 后重新执行 `python -m pip install -r requirements-web.txt` |
| 端口 8000 已被占用 | 若已有本项目服务，直接打开本地页面。也可在项目根目录执行 `python -m uvicorn server:app --app-dir scripts --host 127.0.0.1 --port 8001`，再访问 [备用地址](http://127.0.0.1:8001) |
| 提示 WBD 权重缺失或不匹配 | 检查权重目录和第 3 节的签名要求。暂时没有权重时请选择声学特征检测 |
