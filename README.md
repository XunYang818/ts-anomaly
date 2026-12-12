# SWaT 工业时间序列异常检测

[第二阶段实验分析](docs/第二阶段实验分析.md) · [从 GitHub 核对结果或复现实验](docs/第二阶段复现.md) · [逐次结果与图表](docs/stage2/)

## 第一阶段｜数据准备与流程验证

第一轮使用 SWaT 的 51 个信号训练逐点二分类基线。流程从原始 Excel 生成数据核对记录、可复用的时间划分、验证集指标和图表。

### 复现

将 `SWaTdataset.zip` 中的下列文件解压到仓库内的 `data/raw/`，保留文件名。

| 压缩包内路径 | 用途 |
| --- | --- |
| `SWaTdataset/data/SWaT_Dataset_Normal_v1.xlsx` | 正常运行记录 |
| `SWaTdataset/data/SWaT_Dataset_Attack_v0.xlsx` | 攻击阶段记录，含正常与异常样本 |
| `SWaTdataset/List_of_attacks_Final.xlsx` | 标注时段核对与逐次攻击评估 |

在仓库根目录用 Miniforge 运行：

```powershell
conda env create -f environment.yml
conda activate ts-anomaly
python -B run_stage1.py --raw-dir data/raw --output-dir outputs/stage1
```

每次运行使用新的输出目录。`splits.json` 在所有产物写完后生成，可用于识别完整的运行。

第一阶段快速回归检查使用 `python -B -m unittest discover -s tests -p test_stage1.py`，无需读取原始工作表。

### 数据与划分

两个工作表共 944,919 行，字段包含时间戳、51 个数值信号和逐点标签。按信号名前缀区分 25 个传感器读数和 26 个执行器状态。清理字段名的前导空格，将 37 处 `A ttack` 统一为 `Attack`，标签编码为 `Normal=0`、`Attack=1`。数据无缺失单元格和重复时间戳，保留原始时间戳。攻击阶段的 449,919 行中，395,298 行标为正常。2015-12-31 21:00:37 至 21:01:57 有 81 秒采样缺口，位于验证集。

日志核对使用有起止时间的 36 条记录，其中 5 条 1 月 2 日记录的年份按采集范围从 2015 校正为 2016。日志区间按秒包含两端，共覆盖 53,885 个 `Attack` 点。另有 736 个 `Attack` 点落在这些区间之外。建模以数据表逐点标签为准。

按记录时间划分，边界落在异常段之间，并核对了日志区间。异常段按连续 `Attack` 行计数。下表起止均为实际样本时间。

| 集合 | 起止时间 | 样本数 | 异常数 | 异常占比 | 异常段 |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练 | 2015-12-22 16:30:00 至 2015-12-30 11:59:59 | 675,000 | 10,312 | 1.53% | 20 |
| 验证 | 2015-12-30 12:00:00 至 2015-12-31 23:59:59 | 129,519 | 39,004 | 30.11% | 5 |
| 测试 | 2016-01-01 00:00:00 至 2016-01-02 14:59:59 | 140,400 | 5,305 | 3.78% | 10 |

### 基线与输出

使用 `StandardScaler` 和类别加权的逻辑回归，两步均只在训练集拟合。输入为每一时刻的 51 个信号，分类阈值固定为 0.5。第一轮只评估验证集，测试集用于后续统一评估。

验证集以 `Attack` 为正类，逐点 Accuracy 为 **83.87%**，Precision 为 **67.68%**，Recall 为 **88.90%**。正常样本的误报率为 **18.30%**，最长连续误报为 34 分 06 秒，采样缺口会中断计时。

| 真实标签 | 预测 Normal | 预测 Attack |
| --- | ---: | ---: |
| Normal | 73,955 | 16,560 |
| Attack | 4,331 | 34,673 |

**异常段与攻击事件。** 5 个连续异常段的逐段 Recall 等权平均为 **76.91%**。第 27、28 次攻击首尾相接，合为一段。按日志编号分别统计，6 次攻击检出 4 次（**66.67%**），第 27、31 次完全漏检，各次 Recall 等权平均为 **64.82%**。区间内至少命中一个 `Attack` 点即算检出。评估时段内缺少样本或异常标签的事件不计入分母，编号和原因见 `logged_attacks.excluded`。

**首次命中与新报警。** 第 26、30 次攻击开始前已在报警，首个异常点均命中。若要求连续两秒的预测从正常变为异常且命中异常点，首次新报警分别出现在攻击开始后 23 分 42 秒和 18 分 56 秒。两种延迟分别记录为 `first_detection_seconds` 和 `first_new_alarm_seconds`，未发生时为 `null`。起点前一秒的报警状态见 `alarm_active_before_start`，缺少该秒记录时为 `null`。

**长异常段的影响。** 最长段含 35,900 个点，占验证集异常点的 **92.04%**，首次检出距段首 31 分 32 秒。保持模型和预测不变，仅在统计时排除该段，Precision 降至 **14.02%**，Recall 为 **87.02%**。这一对照用于检查指标对异常分布的敏感性。

- `data_audit.json` 记录工作表、源文件哈希、字段核对和日志对比。
- `splits.json` 记录划分边界、统计和文件哈希。`train.npz`、`validation.npz`、`test.npz` 保存 `timestamps`（秒精度）、`signals`（未标准化）、`feature_names` 和 `labels`，可用 `numpy.load` 读取。
- `validation_metrics.json` 保存逐点指标、混淆矩阵、异常段（`label_runs`）、日志事件（`logged_attacks`）及排除最长段的对照结果（`without_longest_label_run`）。`validation_predictions.csv` 保存验证集逐点真实标签、预测标签及模型分数。
- `signal_examples.png` 展示验证集异常时段附近的四个信号，`class_distribution.png` 展示三组的样本数及异常占比。

在同一 Miniforge 环境从原始工作表独立运行两次，全部输出文件的 SHA-256 一致。

## 第二阶段｜统一比较与扩展分析

见 [第二阶段实验分析](docs/第二阶段实验分析.md) 和 [复现指南](docs/第二阶段复现.md)。第二阶段在相同时间划分上比较逻辑回归、XGBoost、Isolation Forest 和 LSTM Autoencoder。报告附三种随机种子、误报与检测延迟、长尾敏感性、逐事件覆盖率和失效案例。阶段二使用单独的 `environment-stage2.yml`，可直接运行两个阶段。上方为第一阶段的原始记录。
