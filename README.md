# 基于 CAN 信号的车道保持异常检测

**Detecting Lane Keeping Assist Anomalies from CAN Signals** · English report, Tables 1–7

只使用当前帧的 CAN 信号判断车道保持辅助系统是否异常。RBF-SVM 保留路径的局部变化，XGBoost 提取分段趋势和相对几何关系。动态门控按路径起点与横向控制残差在帧内的变化调整权重。

在 473 个测试帧中，固定权重融合的异常类 F1 为 89.01%，双变量门控为 91.37%，误报 9 帧，漏报 8 帧。减少的 5 次漏报来自同一段记录。剔除该记录后，两者 F1 分别为 91.01% 和 90.50%。按记录分组的验证结果见表 6，增益随样本划分变化。

## 直接查看已保存的实验

只需 Python 3.11 标准库。以下命令只读取仓库中的汇总结果，不访问课程文件，也不训练模型。

```shell
python check.py
python audit.py
```

| 英文报告 | 公开的汇总数据和示例 | 对应代码 |
|---|---|---|
| §1、表 1，标签与样本筛选 | [report.json](evidence/report.json) 的 train、test 和 lane_check | [features.py](features.py) 和独立的 [lane_check.py](lane_check.py) |
| §2.2，小组基线 | [lr.csv](evidence/lr.csv) 含两种逻辑回归各折的 C 和混淆矩阵。report.json 的 background 是小组在同一批合格序列上的对照 | [models.py](models.py) 的 baseline 和可选 [background.py](background.py) |
| 表 2、3，特征工程 | [特征说明](#特征与决策)。report.json 的 illustrative_positions 是说明差分用的虚构坐标 | features.py 的 features、models.py 的 view、[test_logic.py](test_logic.py) |
| §3 和 §4.1，概率校准和门控 | report.json 的 gate 包含六项统计量、两个校准器的斜率和截距、单双变量系数、参考权重与阈值 | models.py 的 calibrate、fit_gate、combine、evaluate_split |
| §4.2，固定权重与判定阈值 | [blend.csv](evidence/blend.csv) 的 9 × 99 组训练折外计数 | [report_stats.py](report_stats.py) 的 blend_sweep 和 choose_blend |
| §4.3，专家参数 | [svm.csv](evidence/svm.csv) 的 576 组和 [tree.csv](evidence/tree.csv) 的 180 组候选 | [tune.py](tune.py) |
| 表 4，特征组合对比 | [results.json](results.json) 的 features，含两种逻辑回归与五种输入下的两个专家 | [reproduce.py](reproduce.py) 的 study_features |
| 表 5、7，模型比较和混淆矩阵 | results.json 的 test，含两个专家、固定融合、两个单变量门控和双变量门控 | reproduce.py 的 evaluate 和 [check.py](check.py) |
| 表 6，分组验证 | [validation.csv](evidence/validation.csv) 和 results.json 的 fold、day、block、repeat | reproduce.py 的 validate、repeated 和 [audit.py](audit.py) |
| §6，改判与错误分析 | results.json 的 errors 和 report.json 的 exclusion | report_stats.py 的 exclusion 和 reproduce.py 的 --local-cases |

## 使用课程数据复现

公开内容限于代码、汇总结果和说明。数据源为课程提供的 TESLA_AP3_MODEL3_v1。原始 CAN、图像、逐帧标签、特征、时间戳、逐帧概率及含训练样本的模型文件保留在本地。课程数据目录直接包含 Train 和 Test 两个子目录，下设 recordN/can_XXXX.csv。将下方路径换成该目录。

```shell
python -m pip install -r requirements.txt
python -m unittest -v test_logic
python features.py "/path/to/TESLA_AP3_MODEL3_v1"
python reproduce.py --include-repeats
python check.py --compare work/reproduced.json
python audit.py --work work
```

以上复现流程会训练模型。省略 `--include-repeats` 可跳过 40 次随机留出。加上 `--local-cases` 可在本机打印改判的记录号、帧号、校准概率和权重，用于核对第 6.1 节的示例。缓存和新的统计文件默认写入受忽略的 `work/`。升级旧版代码后请重新生成缓存，以包含每帧采样数。

下列命令可分别运行第 1 节独立的标签泄漏检查、两组训练集搜索和小组的补充对照。搜索耗时较长。最后一项才需要 PyTorch，小组原环境的 torch 版本为 2.5.1。

```shell
python lane_check.py "/path/to/TESLA_AP3_MODEL3_v1"
python tune.py svm
python tune.py tree
python -m pip install torch==2.5.1
python background.py "/path/to/TESLA_AP3_MODEL3_v1"
python audit.py --work work
```

小组的补充对照使用训练集内 2,012 个符合序列要求的帧，比较固定参数随机森林和一维卷积网络。每帧至少 32 个有效时刻、跨度不少于 0.30 秒、最大间隔不超过 0.10 秒，再对 8 路信号插值至 64 点。此对照的样本范围不同，未纳入表 4 或表 5。

## 特征与决策

- 每个文件对应一帧。有效 LKA_error 的均值小于 0.25 为正常，否则为异常。课程标签 1、2 在拟合时映射为 0、1。独立检查比较左右车道线位置的均值与标签来源的关系。训练脚本的输入白名单排除了 LKA_error 和这两个位置字段。
- 13 维共用特征由道路中点、路径起点横向坐标、道路宽度、4 项感知置信度的平均对数几率、车速、转向扭矩、车身侧倾角、估计横向加速度及两个残差组成。数组最多均匀抽取 15 行，按相同下标平均有效的 33 点曲线。时间变化与沿曲线的空间差分分开计算。
- 宽度、中点和路径 Y 的前 17 点各取两段净变化或 16 个差分，分别得到 19 维和 61 维。85 维方案额外保留路径 Z 的差分和 8 项辅助量。27 维方案在 19 维上加入 6 项相对量和 2 项帧内标准差。SVM 按训练折填补、标准化，将空间差分乘 0.5 后对所有特征做 asinh 变换。XGBoost 直接处理缺失，按单行和多行样本加权。
- 逻辑回归用按记录分组的内层三折 ROC AUC 选 C。SVM 搜索固定预处理，报告保留 C=100、γ=0.0005、正常类权重 1.25。该配置是参照方案。树模型搜索包含 5 种特征组合、4 套深度及正则参数、3 种正常类权重和 3 种轮数。按记录五折及按天留出各自计算 25% 异常占比下的 F1，再取均值排名。公式为 2R/(1+R+3FPR)，R 是召回率，FPR 是误报率。选中的 25 维配置再加扭矩和估计横向加速度的标准差，并按采样组调整权重，形成最终 27 维专家。
- 两位专家单独分类时以原始分数 0 为界。融合时用训练折外分数拟合逻辑校准器。固定融合使用 60% SVM 和 40% XGBoost。搜索比较两者都参与的 9 个权重和 0.01 至 0.99 的阈值。表 5 的融合方案共用 0.56 的概率阈值。搜索阶段在训练折外分数上选权重，表 6 则在外层训练记录内重新拟合校准器，二者的 F1 含义不同。
- 六个门控候选量依次为道路中点、路径起点、道路宽度、中点与路径之差、横向控制残差和转向扭矩。各取首尾六分之一采样均值之差的绝对值，做 log1p 和训练集标准化，截断到 [−3, 3]，无法计算时置零。拟合后保留系数绝对值最大的两项重估。最终 SVM 权重为 sigmoid(0.4055 + 0.9473 z₁ + 0.6449 z₂)，其中 z₁、z₂ 分别对应路径与控制变化。单变量门控各自独立拟合。

## 数据口径与复核范围

表 6 的三种列分别为固定权重、每个训练子集重新筛选两项变化量、沿用全训练集筛出的两项变量。第三列的权重仍随帧变化，属于回顾性对照。所有验证按整段记录划分。日期取 easternTime。相邻记录的开始时间相差超过 15 分钟就新建时间块。五折、按日和按时间块的结果汇总全部验证预测计算 F1。40 次随机留出每次抽取 43 段记录，最后取 40 个 F1 的均值。分组名按原始字符串排序，留出种子为 71426，提升树种子为 42。

`validation.csv` 使用匿名组序号，包含固定权重和重新筛选两组的 56 次划分计数。固定变量组的原实验只保存了四项汇总 F1，已收录于 results.json 的 gate。复现代码会在本地输出该组每次划分的混淆矩阵。日期和原始分组名均不公开。

汇总结果来自历史实验。树模型计数由原始召回率、误报率和类别总数还原，并用原始 F1 核对。权重表由已保存的折外分数和校准参数计算。归档核对、输入一致性检查和单元测试不涉及重新训练。完整训练与可选调参流程未在整理仓库时重跑。

## 方法来源

- Cortes & Vapnik (1995), [Support-vector networks](https://doi.org/10.1007/BF00994018).
- Chen & Guestrin (2016), [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Jacobs et al. (1991), [Adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79).
- Pedregosa et al. (2011), [Scikit-learn](https://www.jmlr.org/papers/v12/pedregosa11a.html).
