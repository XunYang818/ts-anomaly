# SWaT 工业时间序列异常检测

用水处理系统的 51 路信号逐秒识别异常。测试集有 140,341 个有效时间点，其中 5,305 个标为异常。全部预测为正常也有 96.22% 的准确率，因此我们同时比较逐点召回率、每起攻击的覆盖率和正常时段的误报。

LSTM-AE 在三次运行中都命中了 10 起攻击中的 9 起，平均逐点召回率为 38.10%。以[第 41 次攻击](docs/detection/figures/case_41.png)为例，种子 42 的模型在第 3 秒首次报警，随后大部分时间得分低于阈值，最终只命中 1,675 个异常点中的 10 个。

![四种模型的测试集指标](docs/detection/figures/01_metrics.png)

## 实验与结果

| 实验 | 内容 | 数据与复现 |
|---|---|---|
| [数据准备与基线](docs/数据准备与基线.md) | 工作表标签与攻击日志核对、时间划分、标准化、逻辑回归 | [划分与验证指标](docs/baseline/) |
| [异常检测与长尾分析](docs/异常检测与长尾分析.md) | XGBoost、孤立森林、LSTM-AE，比较采样比例、工况漂移和报警延迟 | [结果表](docs/detection/) · [图表](docs/detection/figures/) · [复现](docs/异常检测复现.md) |
| [小样本与开放集](docs/小样本与开放集.md) | 限制标注事件数，按设备类别留出未知攻击，比较拒识半径 | [基础特征](docs/generalization/base/) · [消融特征](docs/generalization/delta/) · [复现](docs/小样本与开放集复现.md) |

## 核对已有结果

在仓库根目录执行以下命令。测试只用 Python 标准库，根据随附的混淆矩阵和事件明细复算指标，无需原始工作簿。

```powershell
python -B -m unittest discover -s tests -p "test*snapshot.py"
```

## 从原始数据运行

按[工作簿清单](docs/数据准备与基线.md)将三个 Excel 文件放入 `data/raw/`。首次运行可在 PowerShell 中依次执行以下命令。已有环境时直接激活，已有 `outputs/baseline/splits.json` 时可复用划分，跳过数据准备。

```powershell
conda env create -f environment.yml
conda activate ts-anomaly
python -B -m unittest discover -s tests
python -B prepare_data.py --raw-dir data/raw --output-dir outputs/baseline
foreach ($step in 'train','freeze','test','report','history','audit','extra') {
    python -B run_detection.py $step
    if ($LASTEXITCODE -ne 0) { throw "运行失败 $step" }
}
python -B run_generalization.py all --variant base
python -B run_generalization.py all --variant delta
```

复跑时用 `SWAT_OUT` 指定新的异常检测输出目录，小样本与开放集实验用 `--out` 指定新目录。两类实验默认都读取 `outputs/baseline/`，可用 `SWAT_SOURCE` 切换数据划分目录。

## 工程结构

- [swat_data.py](swat_data.py) 读取工作簿并处理标签和时间戳。[prepare_data.py](prepare_data.py) 保存划分、训练基线并绘图。
- [evaluation.py](evaluation.py) 计算逐点指标、连续异常段和日志事件的命中与延迟。
- [run_detection.py](run_detection.py) 调用 [detection/](detection/) 完成训练、阈值选择、评估与对照实验。
- [run_generalization.py](run_generalization.py) 调用 [generalization/](generalization/) 运行小样本分类和开放集拒识。
- [tests/](tests/) 包含算法测试和结果复核。随附的分析、统计表和图表在 [docs/](docs/)。本地运行生成的模型与逐秒分数保存在 `outputs/`。
