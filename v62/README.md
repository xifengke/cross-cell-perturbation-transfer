# V6.2　复算与核验

[报告](../REPORT_V62.md) · [离线交互版](../REPORT_V62.html) · [预测前约定](PLAN.md) · [主判定](../results/v62/decision.json)

这一轮分开检验两个假设。其一，低秩基础预测影响强变化基因排名时，方向和幅度分别贡献了多少。其二，在目标基础表达调幅的起点上，能否通过 20 条支持样本给每个查询估计有用的校正量。没有改动 V6 与 V6.1 的代码或历史分区。

## 用现有快照只读复核

从项目根目录在 PowerShell 7 运行。使用本机 Python 3.9.2、NumPy 1.26.4、h5py 3.13.0、Matplotlib 3.9.4。沿用 [V6](../v6/README.md) 与 [V6.1](../v61/README.md) 的本地数据、完整预测、审计文件，包含原始 H5AD。新代码使用 CPU。依赖原始字节哈希，换行转换也会影响复核。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B -X utf8 -m v61.audit
& $py -B -X utf8 -m unittest v6.test_model v6.test_scoring v61.test_structure v61.test_fit v61.test_diagnostics v62.test_model v62.test_score -v
& $py -B -X utf8 -m v62.audit
~~~

## 完整复制实验

建议在同版本项目副本中使用空的 data/v62 与 results/v62 目录。已有缓存的拟合和评分命令先验签再跳过完整分块。若旧文件缺失，需要保留原始快照，不能靠改写指纹通过核验。仓库忽略模型缓存及多数 NPZ 文件，单独的远端仓库不包含这些大文件。

~~~powershell
& $py -B -X utf8 -m v62.fit --smoke --workers 1
& $py -B -X utf8 -m v62.score --smoke --workers 1
& $py -B -X utf8 -m v62.fit --workers 4
& $py -B -X utf8 -m v62.score --workers 4
& $py -B -X utf8 -m v62.verify
& $py -B -X utf8 -m v62.summary
& $py -B -X utf8 -m v62.followup --workers 4
& $py -B -X utf8 -m v62.explore
& $py -B -X utf8 -m v62.plot
& .\v62\render.ps1
~~~

保持上面的线程环境。内存不足可将进程数降至 1。每一条命令成功后再执行下一条。仅在新的副本中可用 `& $py -B -X utf8 -m v62.audit --create` 建立首次快照，已有记录时程序会拒绝覆盖。plot 使用微软雅黑或 Noto Sans CJK SC。render 将人工撰写的报告和汇总数据合成网页，图片使用相对路径。

## 实现与数据流

- [model.py](model.py) 的 fit_target 只接收一个目标的支持响应和对照。输入的来源支持响应为 2 × 20 × 6,642。拟合输出包含 201 组 16 × 16 系数和 16 个留一校准权重，第一组为正确配对，随后分别是 100 个随机和 100 个强度分层错配。评分时按 [公式](PLAN.md) 还原每条完整预测。
- [fit.py](fit.py) 对应 6 种组合、5 折和每折 124 条查询。直接复用 V6 已核验的先验以及 V6.1 的训练基底。每个分块一个基底文件加三轮轮换、十份清单的 30 个系数文件。参数在 data/v62/all，分块承诺见 [seal.json](../results/v62/seal.json)。小试使用 pilot，最初的小试仅用于检查，正式运行前清理了汇总代码里的重复比较名称并重跑小试。
- [score.py](score.py) 在封存完成后读取目标查询数据。按每轮各自预测计算指标，先保留相邻两题为单位，再平均轮换。两半交叉乘积取自 20 种既有拆分。所有均值和分数保留原始浮点数。
- [summary.py](summary.py) 的输入为 6 种组合 × 10 份清单 × 310 个题对。先保持相同题对和清单对应，再做 5,000 次条件重抽，PCG64 种子 20261214。单个区间没有为多次探索作校正。主判定用并列条件，不能根据结果选出替补方法。
- [verify.py](verify.py) 在真实题对上逐次删行重拟合，并用完整基因空间和直接奇异值分解重算正确与错配的结果。独立检查每种分半的前 50 名交叉乘积。audit 默认只读，核验数据来源、预测文件、分数、判定与文档指纹。

[followup.py](followup.py) 是在读到主结果后为固定 40% 增加的检查。它复用已封存的系数，另将支持偏差整体错配，检查交换两目标修正的结果，并对照判定文件原始哈希。结果单列在 [followup.csv](../results/v62/followup.csv)。

## 查看结果

[全谱与主误差](../results/v62/full.csv) · [配对比较与区间](../results/v62/contrasts.csv) · [按细胞组合](../results/v62/roles.csv) · [按支持清单](../results/v62/draws.csv) · [删组检查](../results/v62/sensitivity.csv) · [五基因案例](../results/v62/markers.csv)

full 的 top 和 signed 为 0 至 1 的比例，coverage_pct 已乘 100。contrasts 按 unit 读取。R 表示后者误差减前者误差，以旧 V6 预测 R 为零的误差定为 100。百分数 percent 用于 MAE 相对变化或单个覆盖率。pp 表示百分点。其余 delta 表示前项减后项的原始差值。roles 和 draws 使用相应比较的单位。