# 跨细胞系扰动迁移复现指南

## V6、V6.1 和 V6.2

### 用随仓库发布的评分复核结果

在项目根目录安装 [依赖](requirements.txt) 后运行 `python verify_public.py`。核验使用 V6 系列的三份 SHA-256 清单。脚本从每个配对的评分重算 V6.2 的全谱汇总和九项主判定所用的配对区间，不重新拟合模型。保留仓库原始换行符。

### 重新拟合模型

依次参考 [V6](v6/README.md)、[V6.1](v61/README.md)、[V6.2](v62/README.md)。各版说明与校验清单共同保留了实验当时的状态。V6 说明中有关 V4 和 V5 尚未发布的记录只适用于当时，当前仓库已提供这两个版本的代码与汇总。完整流程另需取得四份原始 H5AD、生成各阶段缓存并保留上游快照。制图使用 Matplotlib 3.9.4。仓库不包含原始矩阵与逐次训练的缓存，完整审计还会核对本地快照的哈希。跨环境重跑可能因数值或文件字节差异而无法匹配原始指纹。

## V5 CellularAI 思路的分步比较

V5 需要现有四系响应缓存和四份原始 H5AD。按 V2 小节准备路径和环境。证据准备脚本重算原有批次内 Δ，逐项核对历史响应，再建立独立的逐扰动、逐基因采样方差缓存 `data/v5_evidence/`。四系方差文件总计约 165 MB，可供后续复算复用。[V5 报告](REPORT_V5.md)

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $projectPython -B .\prepare_v5_evidence.py
& $projectPython -B .\evaluate_v5_transfer.py lock
& $projectPython -B .\evaluate_v5_transfer.py evaluate --output results/replay/v5_transfer
& $projectPython -B .\evaluate_v5_transfer.py verify --output results/replay/v5_transfer
```

已有方差缓存可直接从 `lock` 开始。该命令重算源域选型并与锁定规程对照。`verify` 重放源域选型和两套留出评估，比对逐条件评分、配对汇总及预测哈希。省略 `--output` 时输出到 `results/v5_transfer/`。其中 `scores.csv.gz` 是 gzip 压缩的长表。[锁定规程](splits/v5_transfer.json) · [配对汇总](results/v5_transfer/summary.csv) · [复跑核验](results/v5_transfer/verification.json)

## V4 可靠性加权实验

已有 `data/multicell/` 四系缓存时可以直接运行。缺少缓存时，按下文 V2 的步骤运行到 `prepare_multicell.py`。V4 从缓存读取各扰动的响应和细胞数，使用原有的对照表达向量和适配清单。[V4 报告](REPORT_V4.md) · [锁定规程](splits/v4_transfer.json)

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $projectPython -B .\evaluate_v4_transfer.py lock
& $projectPython -B .\evaluate_v4_transfer.py evaluate --output results/replay/v4_transfer
& $projectPython -B .\evaluate_v4_transfer.py verify --output results/replay/v4_transfer
```

`lock` 重算源域验证上的三个收缩系数并与已提交的规程比较。`evaluate` 在两个历史面板上重建逐扰动评分、扰动对评分、预测哈希和配对汇总。`verify` 在临时目录独立重跑并逐文件比对 SHA-256。省略 `--output` 时目录默认为 `results/v4_transfer`。[归档评分](results/v4_transfer/summary.csv) · [复算核验](results/v4_transfer/verification.json)

## V3 从四系响应缓存复算

按下一节准备四份 scPerturb v1.4 H5AD，再运行 V2 的环境安装、数据审计、划分和响应准备。V3 复用 `data/multicell/` 的四系缓存。仓库提供缓存清单及完整评分表，响应矩阵由准备脚本在本地生成。[缓存清单](data/multicell/manifest.json) · [V3 划分](splits/v3.json) · [V3 报告](REPORT_V3.md)

在项目目录运行以下命令。从公开评分表复算配对结果可省略最后一行的 `--replay-predictions`，此时无需读取评估扰动的响应，但候选锁定检查仍会读取源域验证缓存。

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $projectPython -B .\split_v3.py
& $projectPython -B .\evaluate_v3_holdout.py lock
& $projectPython -B .\verify_v3_holdout.py --replay-predictions
```

完整复跑可把新结果写到单独的目录，再与已归档结果比较。候选锁定会核验仓库里的开发结果及核验记录的 SHA-256。重跑开发实验时请把结果写到单独目录，以便保留正式锁定所引用的版本。[锁定规程](splits/v3_holdout.json) · [核验记录](results/v3_holdout/verification.json)

```powershell
& $projectPython -B .\evaluate_v3_sources.py --output results/replay/v3_source_selection
& $projectPython -B .\evaluate_v3_calibration.py --output results/replay/v3_calibration
& $projectPython -B .\evaluate_v3_holdout.py evaluate --output results/replay/v3_holdout
& $projectPython -B .\verify_v3_holdout.py --results results/replay/v3_holdout --replay-predictions
```

## V2 从本地数据复现

将四份 scPerturb v1.4 H5AD 放在 `data/raw/`。四份文件合计约 4.93 GB。已有文件可直接复用，准备脚本会核验每个文件的长度和 MD5。数据归档许可为 CC BY 4.0。[Zenodo 记录](https://zenodo.org/records/13350497)

| 细胞系 | 文件名 |
| --- | --- |
| K562 | `ReplogleWeissman2022_K562_essential.h5ad` |
| RPE1 | `ReplogleWeissman2022_rpe1.h5ad` |
| HepG2 | `NadigOConner2024_hepg2.h5ad` |
| Jurkat | `NadigOConner2024_jurkat.h5ad` |

以下命令从项目目录运行。已核验环境为 Python 3.9.2、NumPy 1.26.4、h5py 3.13.0 和 Matplotlib 3.9.4。已有 `.venv` 和依赖时可从审计命令开始。V2 从仓库内现有 V1 审计和划分读取历史条件清单。

```powershell
python -m venv .venv
$v2Python = '.\.venv\Scripts\python.exe'
& $v2Python -m pip install -r requirements.txt -r requirements-plot.txt

& $v2Python -B .\audit_multicell.py
& $v2Python -B .\split_multicell.py
& $v2Python -B .\prepare_multicell.py
& $v2Python -B .\evaluate_multicell.py
& $v2Python -B .\verify_multicell_baselines.py
& $v2Python -B .\evaluate_source_weights.py
& $v2Python -B .\diagnose_source_agreement.py
& $v2Python -B .\evaluate_agreement_followup.py lock
& $v2Python -B .\evaluate_agreement_followup.py prepare
& $v2Python -B .\evaluate_agreement_followup.py evaluate
& $v2Python -B .\plot_multicell_efficiency.py
```

已生成的主响应缓存约 332 MB，追加验证缓存约 14 MB。已有缓存时可从 `evaluate_multicell.py` 重新跑模型；只需要更新图时运行 `plot_multicell_efficiency.py`。已有交付产物时，运行 `& $v2Python -B .\verify_v2_delivery.py` 可在临时目录从本地原始数据重建并校验文件哈希。[端到端复现记录](results/v2_delivery/reproduction.json) · [画图数据](results/v2_delivery/sample_efficiency_data.csv)

| 查阅内容 | 入口 |
| --- | --- |
| 四系共有条件、基因和数据划分 | [数据审计](results/v2_data_audit/audit.json) · [划分清单](splits/multicell.json) |
| 正式测试的逐条件、逐系误差 | [逐条件结果](results/v2_baselines/by_condition.csv) · [逐系汇总](results/v2_baselines/by_fold.csv) |
| 学权重与源域验证 | [学权重比较](results/v2_source_weights/summary.csv) · [一致性分层](results/v2_source_agreement/summary.csv) |
| 70 个扰动的独立追加验证 | [锁定方案](splits/multicell_agreement_followup.json) · [配对结果](results/v2_agreement_followup/summary.csv) |

## V1 K562 → RPE1

用 K562 中已经观测到的同一基因扰动，预测 RPE1 的群体平均表达变化 Δ。比较零样本基线与加入 5、10、20 个其他 RPE1 扰动后的少样本适配。正式测试集包含 400 个扰动条件，按 7,226 个共同 Ensembl 基因评分。

[简短实验报告](REPORT.md) · [样本效率主图](results/stage3/sample_efficiency.png) · [正式汇总](results/stage3/summary.csv)

## 只跑 CPU 小样例

以下命令从本目录运行。已验证环境为 Python 3.9.2、NumPy 1.26.4 和 h5py 3.13.0。两份聚合后的数据包合计约 7.1 MB，依赖安装后可离线评分。

```powershell
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -r requirements.txt
& $projectPython .\evaluate_cpu.py
```

输入是 [小样例划分](splits/cpu_baseline.json) 和 `fixtures/cpu/`。输出包括 [96 条逐条件评分](results/stage2/by_condition.csv) 和 [3 条汇总](results/stage2/summary.csv)，覆盖无变化、K562 均值及直接迁移三条基线。

## 从原始数据复现正式实验

实验使用 Replogle 2022 的 K562 essential 和 RPE1 essential 两套 CRISPRi 数据的 scPerturb v1.4 整理版。文件保留 GEM group、非靶向对照和 Ensembl ID。数据归档许可为 CC BY 4.0。[原研究](https://doi.org/10.1016/j.cell.2022.05.013) · [作者存档和采样日](https://api.figshare.com/v2/articles/20029387) · [scPerturb 论文](https://doi.org/10.1038/s41592-023-02144-y) · [Zenodo v1.4](https://zenodo.org/records/13350497) · [许可记录](https://datasetcatalog.nlm.nih.gov/dataset?q=0002156490)

原始矩阵需要约 2.8 GB 空间。下列命令将文件放入 `data/raw/`，续传使用同一个 `.part` 文件，最终校验大小与 MD5。

```powershell
$rawDir = New-Item -ItemType Directory -Path '.\data\raw' -Force
$archiveBase = 'https://zenodo.org/records/13350497/files'
$archives = @(
    @{ Name = 'ReplogleWeissman2022_K562_essential.h5ad'; Bytes = 1546729675; Md5 = 'd8cba17576d1a8afc0f7d71b79cad0f7' },
    @{ Name = 'ReplogleWeissman2022_rpe1.h5ad'; Bytes = 1236886900; Md5 = 'cc7f1ec50aeb3a3e1b4a6cfa713d80fa' }
)
foreach ($archive in $archives) {
    $destination = Join-Path $rawDir.FullName $archive.Name
    $complete = Test-Path -LiteralPath $destination -PathType Leaf
    $candidate = $destination
    if (!$complete) {
        $candidate = "$destination.part"
        $url = '{0}/{1}?download=1' -f $archiveBase, $archive.Name
        curl.exe --fail --location --continue-at - --output $candidate $url
        if ($LASTEXITCODE -ne 0) { throw "Download interrupted for $($archive.Name)" }
    }
    $size = (Get-Item -LiteralPath $candidate).Length
    $md5 = (Get-FileHash -LiteralPath $candidate -Algorithm MD5).Hash
    if ($size -ne $archive.Bytes -or $md5 -ne $archive.Md5) {
        throw "Archive validation failed for $candidate"
    }
    if (!$complete) { Move-Item -LiteralPath $candidate -Destination $destination }
}
```

运行小样例一节的环境安装命令后，执行以下步骤。制图依赖为 Matplotlib 3.9.4。H5AD 矩阵按存储行块读取，临时响应缓存写入 `data/formal/`。

```powershell
& $projectPython -m pip install -r requirements-plot.txt
& $projectPython .\stage1_audit.py --access local
& $projectPython .\split_cpu.py
& $projectPython .\split_formal.py
& $projectPython .\prepare_formal.py
& $projectPython .\evaluate_formal.py
& $projectPython .\plot_efficiency.py
& $projectPython .\analyze_formal.py
```

运行 `& $projectPython .\verify_delivery.py` 会在临时目录从原始 H5AD 重建主结果和主图，并单独在只有脚本、划分和小型数据包的目录复跑 CPU 小样例。[复现核验](results/stage4/reproduction.json)

## 查阅产物

| 要核对的内容 | 产物 |
| --- | --- |
| 原始文件、字段、控制组和排除原因 | [数据审计](results/stage1/audit.json) · [条件覆盖](results/stage1/condition_coverage.csv) |
| 正式测试、适配池、种子和嵌套清单 | [正式划分](splits/formal.json) · [拟合清单核验](results/stage3/fit_audit.csv) |
| 各方法的逐条件分数、逐种子分数和配对区间 | [逐条件结果](results/stage3/by_condition.csv) · [逐种子结果](results/stage3/by_seed.csv) · [汇总](results/stage3/summary.csv) |
| 低覆盖、GEM group 敏感性、成功与失败案例 | [分层误差](results/stage4/stratified_errors.csv) · [对照敏感性](results/stage4/batch_sensitivity.csv) · [案例](results/stage4/cases.csv) |
| 实验边界及项目交接 | [实验报告](REPORT.md) · [STATUS](STATUS.md) |
