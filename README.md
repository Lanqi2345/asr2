# 基于多尺度声学特征融合与自然突变抑制的音频剪接检测及定位

本项目是适合大学期末展示的 **CPU 本地研究原型**。提供 A–E 五种方法、来源分组数据合成、独立随机森林训练、五页 Streamlit 界面和可导出的独立集评价。没有语音识别、云端 API、大模型或自动降噪。

**参考方法的简化实现，不是所引论文的严格复现。所有结果称为“疑似剪接”，不能作为篡改事实的证明。模拟信号只验证代码流程，不能用于真实检测性能的结论。**

本项目现已增量加入 **40 条真实 M4A + 人工 Ground Truth 工作流**：统一 PCM16 解码、本地中文强制对齐、M1–M5 语义剪接、采样级标签、逐条试听审核及联合主题分组交叉验证。实际 20 条正常语音已对齐成功，100 条剪接候选已生成；正式实验只使用审核通过的候选。启动后默认进入精简审核界面，操作见 [界面使用说明](docs/界面使用说明.md)。处理原理与记录见 [真实数据工作流](docs/真实数据工作流.md) 和 [真实数据测试记录](docs/真实数据测试记录.md)。下文模拟演示入口保留用于历史软件回归，不用于替代真实实验。

## Windows / Conda 启动

在 Anaconda Prompt 中执行：

```bat
cd /d D:\Project\asr2
conda env create -f environment.yml
conda activate audio-splicing
python -m streamlit run app.py
```

若环境已经创建，只需激活并启动；浏览器打开 `http://localhost:8501`。也可在已初始化 Conda 的终端执行 `run.bat`。环境为 Python 3.11；依赖清单在 `requirements.txt`，所有项目依赖安装在该 Conda 环境。已有环境更新依赖用 `python -m pip install -r requirements.txt`，不要在 base 或系统 Python 中安装。

## 无录音时的完整演示

```bat
conda activate audio-splicing
python cli.py demo --full
python -m streamlit run app.py
```

该命令生成 12 个独立模拟来源组、连续负样本与模拟自然突变、六类剪接操作，训练并分别保存 D/E（默认各 200 棵树），在模拟独立测试集实际运行 A–E，导出 `results/demo/`。界面也可在“数据集管理”勾选模拟来源，依次生成来源、合成数据，再在“模型训练”训练 D/E。

模拟来源是调幅谐波/噪声测试信号，不是人类语音；模拟事件不等同于真实关门、咳嗽等。模拟数据的任何数值都不代表论文结果或真实性能。重新生成清单后应重新训练模型。旧音频位于独立生成目录，避免覆盖正在使用的文件。

## 准备真实数据

原始连续录音放在以下位置，不要预先裁片或人为剪接：

```text
data/raw/normal/              常规连续录音（含正常停顿）
data/raw/natural_events/      未经剪接的自然突变困难负样本
data/raw/cross_environment/   不同环境的连续来源
data/raw/cross_device/        不同设备的连续来源
data/raw/metadata.csv         录音来源元数据
```

推荐 20–30 位以上说话人，每位在多环境、多设备录音，并为各说话人单独采集自然事件。最低要求至少 3 个独立来源组，但这么少无法支持可信结论。每段建议 20–60 秒，合成来源至少 2.5 秒。WAV/FLAC 优先；尽可能支持 MP3，但依赖本机 libsndfile 的解码能力，失败时请使用 WAV。

复制 `data/raw/metadata.example.csv` 为 `metadata.csv` 并填写。`relative_path` 用相对于 raw 的正斜杠路径；同一说话人、同一原始录音不能通过改名当作新来源。没有元数据时来源按内容散列分组，环境和设备未知，不会生成伪称跨设备/跨环境的配对；自然事件目录中缺少事件类型的条目记为 unspecified，仍只作为 E 的困难负样本。

## 生成数据、训练、比较和评价

```bat
python cli.py build --count 300 --seed 42
python cli.py train --algorithms D E --trees 200
python cli.py evaluate --algorithms A B C D E --split val --tolerance 0.2
```

先在验证集决定固定阈值、权重、合并间隔等，冻结实验设置后再执行：

```bat
python cli.py evaluate --algorithms A B C D E --split test --tolerance 0.2 --frozen
```

CLI 默认固定值位于 `config.py`，不自动搜索或估计当前音频的门限。界面的参数面板可进行验证集探索，正式测试前必须冻结参数；每份评估 JSON 都记录完整配置、数据清单指纹和定位容差。修改特征定义应同时升级 `SCHEMA_VERSION` 并重新训练。

“算法对比”页可上传同一录音，勾选 A–E；没有真实标签时只显示预测与耗时，不计算准确率。上传音频可手工填写真实时间（已知正常可填空标签）。分数分别为噪声差 dB、融合距离、RF 正类得分，不能直接横向视为真实篡改概率。

“实验评估”页展示点级 Precision/Recall/F1、音频级准确率/混淆矩阵、正常录音误报率、每分钟误报、定位 MAE、耗时和分类型结果。定位容差可选 ±0.1/0.2/0.5 s，匹配为一对一。MAE 仅统计成功匹配点，未匹配时为空。结果存于 `results/test/` 或 `results/val/`，包括汇总、逐文件、分组 CSV 与完整 JSON。

## 界面操作

1. 音频检测：上传/选取音频 → 选算法与固定参数 → 检测 → 联动时间轴波形、梅尔图、噪声曲线、阈值和红色疑似点 → 点前后各 2 s 回听 → 导出 CSV/JSON。
2. 算法对比：同一录音多算法独立纵轴对比；黄色为标签，红色为预测。
3. 数据集管理：扫描元数据、查看分布、选择合成类型和数量、生成及播放带标签数据。
4. 模型训练：D/E 分别训练保存；显示候选类别数和特征重要性。未训练时不伪造结果。
5. 实验评估：独立集合、固定配置、一对一匹配、分类与定位分开报告。

## 测试

```bat
python -m pytest -q
python cli.py demo --full
```

单元/集成测试覆盖读取/重采样/保留能量、全静音与极短录音、特征有限值与时间轴、六类剪接采样坐标标签、来源/说话人泄漏、模型训练保存重载、五算法切换、缺模型提示、模糊标签、非极大值抑制、一对一最大匹配、评价导出和五页 Streamlit AppTest。实际执行记录见 `docs/测试记录.md`。

模拟端到端完成后，还可执行 `python scripts/verify_demo_ui.py` 自动操作界面，核验五方法检测按钮、带标签多算法对比和五方法评估导出。当前环境的精确依赖版本已保存为 `requirements-lock.txt`，需要重建相同依赖时在 Python 3.11 Conda 环境中安装该清单。

## 目录与实现

`src/preprocessing.py` 音频读写；`feature_extraction.py` 帧级特征；`noise_estimation.py` 低能量帧噪声近似；`multiscale.py` 多尺度差异；`detectors/core.py` A–E 统一接口；`dataset_builder.py` 来源分组与合成；`train.py` RF 训练；`evaluate.py` 独立集指标；`visualization.py` Plotly 图表；`views/` 五页界面；`cli.py` 无界面流程。

不从待测音频拟合标准化器。A 用 dB 差，B/C 用预先指定的物理参考单位；D/E 的 StandardScaler 仅用基础训练集拟合，困难负样本不改变该 scaler。默认阈值是未经真实验证集标定的工程起点，不能据此承诺检测效果。

## 常见问题

- 找不到 conda：使用 Anaconda Prompt，或执行安装目录的 `Scripts\conda.exe`；当前机器位置为 `D:\miniconda3`。PowerShell 可先 `conda init powershell` 后重启终端。
- 安装超时：检查代理、网络和镜像配置；不要混用其他项目环境。环境创建成功但依赖失败时，激活后重新 `python -m pip install -r requirements.txt`。
- 模型尚未训练：先生成带剪接的 train 数据并训练 D/E；A/B/C 不需要模型。
- 模型与清单、步长或尺度不匹配：用当前清单和固定配置重新训练；不要混用不同实验模型。
- 跨环境/设备合成数量不足：各 split 内需至少两种已知环境/设备来源，否则明确跳过，记录于清单 warnings。实际数量以清单为准。
- E 缺少困难负样本：补充未经剪接自然事件录音，不要将拼接事件音效当作真实负样本。
- 静音/短录音无报警：合法结果；短到不足两侧各两帧时不会生成候选点，不能据此证明音频真实。
- 大文件变慢：本原型在内存提取特征，长文件和大量来源建议先分实验批次，保持来源不跨集合。默认上传上限 200 MB。
- 分数高但属于正常说话人/环境切换：声学不一致不等于人为操作，需要真实困难负样本和上下文核查。相同环境下平滑剪接、很短片段和压缩后处理可能漏检。

研究与数据规范详见 `docs/数据集采集指南.md`、`docs/算法原理.md`、`docs/实验设计.md` 和 `docs/项目答辩说明.md`。
