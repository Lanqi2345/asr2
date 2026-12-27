# 第一步：检查原始录音与文稿

当前只保留 `check_dataset.py`，从资料完整性检查开始。

你的输入：

```text
data/
  raw/
    normal/            原始正常录音
    natural_events/    原始自然突变录音
  labels/
    ground_truth.csv   人工核对的文稿表
```

在项目目录运行：

```bat
conda activate audio-splicing
python check_dataset.py
```

脚本使用 Python 标准库，无需安装新的 Python 依赖。

它只检查文件与文稿是否匹配、重复/缺失记录、文件命名和说话人/主题/环境是否一致、目标文稿是否存在，以及 A/B 是否配对。CSV 支持 UTF-8、UTF-8-SIG 和 GB18030。

找到本机 FFprobe 时，会额外探测音频流、时长、采样率和声道信息；找不到时会明确提示该项未检查。媒体信息可读不等于完成整段解码。

脚本不修改录音或 CSV，不解码、不切句、不生成剪接样本、不训练，也不写入新的数据文件。

旧代码已删除。已有音频、标签、模型文件与历史结果作为资料保留，但本步骤只读取 `data/raw/` 和 `ground_truth.csv`。

运行后查看终端输出；有问题时会逐条列出。先完成这一步，再决定下一步。
