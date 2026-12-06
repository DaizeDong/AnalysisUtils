# 用 AnalysisUtils 记录 PyTorch 模型评估数据

在 PyTorch 评估循环中，可以把模型权重记录一次，再按批次记录输入和输出。调用 `save_analysis_cache()` 后，权重和逐批记录分别写入 `.pt` 文件，本次运行的配置写入 JSON。

[English](README.md) | 简体中文

## 安装

克隆仓库时带上子模块，再以可编辑模式安装。

```bash
git clone --recursive https://github.com/DaizeDong/AnalysisUtils.git
cd AnalysisUtils
pip install numpy tqdm
pip install -e . --no-build-isolation
```

## 用法

1. 启动脚本前，将 `ANALYSIS_TYPE` 设为 `weights,inputs,outputs`，并用 `ANALYSIS_SAVE_DIR` 指定输出目录。
2. 在评估循环开始前把权重放进 `ANALYSIS_CACHE_STATIC`。每处理一个批次，就给 `ANALYSIS_CACHE_DYNAMIC` 追加一条记录，存下需要的输入和输出。
3. 循环结束后调用 `save_analysis_cache()`。输出目录下的 `static/`、`dynamic/` 和 `info/` 分别保存权重、逐批记录和运行配置。

[查看完整的 PyTorch 示例](README.md#modified-code)
