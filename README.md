# SWaT 工业时间序列异常检测

用 SWaT 水处理系统的 51 路传感器和执行器信号逐秒检测异常。项目比较两种有监督模型（逻辑回归、XGBoost）和两种无监督模型（孤立森林、LSTM 自编码器），并考察标注稀缺和未知攻击对检测的影响。

## 主要结果

测试集的 140,341 个有效时间点中只有 5,305 个异常。即使全部判为正常，准确率也有 **96.22%**。因此我们同时统计异常点的召回率、每起攻击的覆盖率和正常时段的误报。

![四种模型在相同测试时间点上的分类、事件覆盖与误报表现](docs/detection/figures/01_metrics.png)

逻辑回归精确率最高（88.58%），只检出 10 起攻击中的 4 起。LSTM-AE 三次都检出 **9 起**，平均逐点召回率为 **38.10%**。一次攻击只要命中一秒就算检出，例如[第 41 次攻击](docs/detection/figures/case_41.png)中，种子 42 的 LSTM-AE 在第 3 秒首次报警，却只命中了 1,675 个异常点中的 10 个。

## 快速开始

在仓库根目录运行以下命令，仅用 Python 标准库即可从随附表格复算主要指标，无需原始数据或模型权重。

```powershell
python -B -m unittest discover -s tests -p "test*snapshot.py"
```

完整复现需要三份 SWaT 工作簿和 [Miniforge 环境](environment.yml)。按[数据与环境](docs/实验复现.md#数据与环境)生成时间划分后，可分别运行主实验和扩展实验。模型和逐秒预测默认保存在 `outputs/`。

## 实验与结果

| 专题 | 研究问题 | 复现步骤 |
|---|---|---|
| [数据准备与基线](docs/数据准备与基线.md) | 如何核对逐秒标签与攻击日志，避免划分截断事件？ | [数据准备](docs/实验复现.md#数据准备与基线) |
| [异常检测与长尾分析](docs/异常检测与长尾分析.md) | 长异常段如何影响模型排名？连续三秒确认能减少多少误报？ | [主实验](docs/实验复现.md#异常检测) |
| [小样本与开放集](docs/小样本与开放集.md) | 只有少量标注事件时能检出哪些攻击？模型能否识别未知类别？ | [扩展实验](docs/实验复现.md#小样本与开放集) |

## 项目结构

- [prepare_data.py](prepare_data.py) 和 [swat_data.py](swat_data.py) 读取工作簿、划分数据并训练逻辑回归基线。
- [evaluation.py](evaluation.py) 计算逐点指标、连续异常段和日志事件的命中与延迟。
- [run_detection.py](run_detection.py) 调用 [detection/](detection/) 训练模型、锁定阈值、评估并绘图。
- [run_generalization.py](run_generalization.py) 调用 [generalization/](generalization/) 运行小样本和开放集实验。
- [tests/](tests/) 包含算法测试和结果核验。[docs/](docs/) 收录实验说明、统计表和图表。
