# V6.1　20 条观测与细胞特异性校正

[实验报告](../REPORT_V61.md) · [预先写定的比较](PLAN.md) · [模型结构](../results/v61/architecture.png)

本目录独立于原来的 V6。保留历史分区和 V4 默认方案。主候选 select 仅通过随机错配一项，未通过其余三项和 Top-50 要求。后续检查均为探索性诊断。

## 运行条件

从项目根目录启动。在本机 Windows 使用 Python 3.9.2、NumPy 1.26.4、h5py 3.13.0 和 Matplotlib，网页由 PowerShell 7 生成。制图需要微软雅黑或 Noto Sans CJK SC。无需 GPU。沿用原始四个 H5AD、旧 V2/V5 缓存、[V6 数据和完整预测](../v6/README.md)及其审计文件。只下载远端仓库无法获得本地大文件。

缓存位于 data/v61，当前约 1.39 GB。原仓库忽略 data 下的新目录和大部分 NPZ，交接时同时保留四个原始数据文件、V6 缓存、data/v61 与 results/v61 下的本地文件。分区和程序哈希对换行敏感。

## 已有结果的只读检查

在 PowerShell 7 执行。audit 会核对旧版、30 个预测分块中每个文件、评分来源、报告链接、配对差值、判定和摘要文件。它默认只读。旧版 verify 仅使用 --files-only，避免重写旧实验核验记录。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B -X utf8 -m v6.verify --files-only
& $py -B -X utf8 -m unittest v6.test_model v6.test_scoring v61.test_structure v61.test_fit v61.test_diagnostics -v
& $py -B -X utf8 -m v61.audit
~~~

## 复算

保留上面的线程设置。在同一版本的项目副本中进行，以免覆盖已出具的表格。复用缓存会先核验已有分块。要从头运行请使用新的空 data/v61 和 results/v61 目录，保持旧版缓存及审计记录不变。在本地重新生成的压缩文件或不同机器的浮点结果可能有字节差异。先检查数值和来源，切勿用新签名覆盖待核查的原记录。

~~~powershell
& $py -B -X utf8 -m v61.thirds
& $py -B -X utf8 -m v61.structure --workers 3
& $py -B -X utf8 -m v61.fit --smoke
& $py -B -X utf8 -m v61.score --smoke --workers 1
& $py -B -X utf8 -m v61.fit --workers 3
& $py -B -X utf8 -m v61.score --workers 4
& $py -B -X utf8 -m v61.markers
& $py -B -X utf8 -m v61.verify
& $py -B -X utf8 -m v61.summary
~~~

后续为看到分数后追加的复算，以及制图和报告渲染。主判定由 summary 独立写入。诊断代码不修改它。内存有限可将评分和诊断进程数改为 1。

~~~powershell
& $py -B -X utf8 -m v61.diagnose --workers 3
& $py -B -X utf8 -m v61.check_length --workers 4
& $py -B -X utf8 -m v61.breadth --workers 4
& $py -B -X utf8 -m v61.baseline --workers 4
& $py -B -X utf8 -m v61.reference
& $py -B -X utf8 -m v61.plot
& .\v61\render.ps1
~~~

若在空副本中建立这次复算自己的文件清单，运行 `& $py -B -X utf8 -m v61.audit --create`。它要求清单尚不存在，随后可用普通 audit 重查。报告正文由作者根据表格写成，render 只渲染 Markdown。报告和两张图片保持当前相对位置即可离线阅读。

## 输出与字段

| 文件或程序 | 含义 |
|---|---|
| [structure.csv](../results/v61/structure.csv) | 先按基因或来源方向选取，再在互斥的细胞上计算交叉乘积。total、raw 为每基因平均量，其他为百分比 |
| [plan.json](../results/v61/plan.json)、[seal.json](../results/v61/seal.json)、[scores.json](../results/v61/scores.json) | 原始版本锚点、主拟合代码摘要、各分块及评分指纹 |
| [contrasts.csv](../results/v61/contrasts.csv) | raw 为每有效基因平方误差之差。mean 和区间用 V6 零剩余误差设为 100，正数表示改善 |
| [full.csv](../results/v61/full.csv)、[tradeoff.csv](../results/v61/tradeoff.csv) | 全谱评测均值、主模型与对照的配对差值。tradeoff 中 MAE 是相对变化，Top-50 的变化乘 100 后为百分点 |
| [gates.csv](../results/v61/gates.csv) | 第 0 行是统一系数，第 1 至 16 行是主模型逐方向系数 |
| [decision.json](../results/v61/decision.json) | 逐方向主模型的四项判据与全谱要求。未给任何次要或事后方案替补资格 |
| [posthoc.csv](../results/v61/posthoc.csv)、[length.csv](../results/v61/length.csv) | 50 倍方案及保留原方向的等幅对照。按 unit 列区分误差单位、百分点和相对百分数 |
| [baseline_pairs.csv](../results/v61/baseline_pairs.csv)、[reference.csv](../results/v61/reference.csv) | 基线拆解与共同参照。前表为前项减后项，MAE 为原始差，Top-50 与 signed 为百分点。后表中 R_gain 为误差改善 |
| [breadth.csv](../results/v61/breadth.csv) | 单条输出中超过绝对阈值的基因数量。corr_ 仅数新增修正。未做显著性检验 |
| [markers.csv](../results/v61/markers.csv) | 五个固定读数。lo、hi 是逐个删去一个读数后的范围。near 代表清单含同类名称标签 |

主结果 measurements.npz 中的分数按 6 种目标组合 × 10 份清单 × 310 个题对保存。清单内的三次对照轮换先取均值。PCG64 重抽使用 20261214，新的三分组和方向打乱使用 20261215。等幅对照按每个目标和查询单独匹配，等幅条件作用于评分投影之前。控制基因对应的打乱按来源均值和标准差分层。错配则打乱支持题号，并对每次错配重算对应参数。

[支持清单分组](../results/v61/draws.csv) · [分目标结果](../results/v61/target_pairs.csv) · [首个真实题对的逐行核算](../results/v61/verification.json)