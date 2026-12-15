# V6　双目标内部验证

研究问题是每个目标的 20 条配对观测能否帮助预测整体调幅解释不了的差异。A1 分别校正四个源端方向，A2 允许四个方向间的线性变换。A1 是事前指定的主方法。分析范围只包括历史开发数据。见[实验报告](../REPORT_V6.md)和[比较表](../results/v6_transfer/comparisons.csv)。

## 在本地重跑

在仓库根目录用 PowerShell 运行。沿用项目的 Python 3.9、NumPy 1.26.4、h5py 3.13.0，制图使用 Matplotlib。CPU 足够。原始 H5AD、V2 条件缓存、V5 方差缓存及原始分区需与当前本地快照一致。V4、V5 的依赖有未提交文件，本次没有发布到远端。脚本按 SHA-256 核验分区，换行转换也会改变字节哈希。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS='2'
& $py -B -X utf8 -m unittest v6.test_model v6.test_scoring -v
& $py -B -X utf8 -m v6.prepare
& $py -B -X utf8 -m v6.predict --smoke
& $py -B -X utf8 -m v6.score --smoke --workers 1
& $py -B -X utf8 -m v6.predict
& $py -B -X utf8 -m v6.score --workers 4
& $py -B -X utf8 -m v6.case_study
& $py -B -X utf8 -m v6.summary
& $py -B -X utf8 -m v6.verify
& $py -B -X utf8 -m v6.diagnose
& $py -B -X utf8 -m v6.plot
```

已有完整缓存时，前三阶段校验指纹、跳过已完成的分块。内存紧张可把评分进程数调为 1。全新复算建议在同版本项目的独立副本完成，保留原始数据和依赖，使用空的 data/v6_internal 与 results/v6_transfer。若指纹改变，先核对版本。不要在原实验目录混入新配置。只核对现有结果表可运行 `python -B -m v6.verify --files-only`。本地 `paired_scores.npz` 受仓库原有 *.npz 忽略规则影响，随本地结果保留。

## 数据流与限制

- `folds.json` 逐字节沿用经讨论的开发折草案。文件内的 draft 标记保留用于追溯。实际使用由 `protocol.py` 的哈希和结果中的 protocol.json 记录。620 个开发 ID 在每种目标组合下各作查询一次。各自的 20 条来自原来同编号的 outer 清单。
- `prepare.py` 只建立开发与支持条件的独立缓存。它读取四个系、核验原始文件和历史汇总。预测端通过只读数组切片按角色取数。角色间的隔离靠代码和测试，没有操作系统级隔离。缓存包含目标计数和真值，禁止用来调参。
- `model.py` 展开所有支持对的投影损失，利用小矩阵一次求解多份错配。`predict.py` 存储源查询矩阵、基、目标特异系数、模板、随机排列和基线数组。这些量在读查询标签前已唯一确定每份预测，各分块的 index.json 和顶层 sealed.json 校验所有文件。缓存无须保存数百份完整预测拷贝。
- `score.py` 先核验全部分块的承诺，依次检查各文件字节、测量可重复性和预测。每个目标的查询标签在这一阶段才参与方法评分。`metrics.py` 直接对错配各自的平方误差求平均，同时核对显式构建的预测和加速公式。`verify.py` 用独立的逐基因公式复核第一对、三个轮换、两模型及每模型含正确配对的 101 个排列。
- `summary.py` 在每个折内重抽题对，跨目标组合共享同一索引，另全局重抽十份清单。正值均表示前者在该比较中更有利，唯一例外是 vs_v4.csv 的 MAE 等误差项采用“候选减 V4”，负值更有利。切勿把每个基因、轮换或排列当作独立样本。

## 结果字典

| 文件 | 如何读 |
|---|---|
| comparisons.csv | 原始单位的配对误差改善或两半内积，95% 条件区间，另附固定十份清单的区间。units_per_100 统一除以每目标 20 条的 R 恒零误差，仅用于给误差改善定尺度 |
| target_pairs.csv、seeds.csv、influence.csv | 每个目标对、每种清单、逐题删除及排除特定目标的敏感性 |
| full_response.csv | 先对同一扰动对内两题和两目标等权，再跨题对汇总。Top-50 为比例，signed 要求正负号也正确 |
| vs_v4.csv | 相对两源 V4 的变化，MAE 是相对变化，其他为差值，Top-50 差值乘 100 转百分点 |
| stability.csv、strata.csv | 估计方向的稳定性，按源强度、覆盖和支持近邻分层的描述 |
| decomposition.csv | 事后对两倍内积和预测平方长度作拆解，结果缩放到每 100 单位误差，未用于拟合 |
| marker_contrast.csv | 先算第一目标减第二目标，再算核糖体标签组减其余组。仅为五基因描述，组名和成员规则见 case_study.py |
| paired_scores.npz | 汇总前的逐对分数。主数组形状为 6 × 10 × 310，已先平均三种对照轮换。n20_a1 等保存相对 R 恒零的每基因平方误差改善，n20_null 是恒零的误差本身 |
| run.json、verification.json | 输入、计算和输出哈希以及独立复算误差 |

原始数据和较大的结果在 data/v6_internal，默认不会进入 Git。现有 README、STATUS 和旧版结果未更改。修改模型或调整流程后应使用新的实验目录并标记探索性。
