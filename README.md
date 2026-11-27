# 跨细胞系扰动迁移

已知一个基因被抑制后，其他细胞系的表达发生了怎样的变化，再给少量目标细胞系的扰动测量，能不能预测同一扰动在目标系里的影响？这个项目用 CRISPRi 筛选数据预测群体平均表达变化 Δ。每个响应都在同批次内扣除非靶向对照，预测用留出扰动的 Δ MAE 评分。V3 还比较同一个基因在两种扰动下的变化差，检验模型能否保留扰动之间的区别。

## CPU 小样例

在项目目录运行。已验证环境为 Python 3.9.2。安装依赖后，两个随仓库提供的聚合数据包可以离线评分，合计约 7.1 MB。[小样例划分](splits/cpu_baseline.json) · [数据包清单](fixtures/cpu/manifest.json)

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -B .\evaluate_cpu.py --output results/cpu_demo
```

在 Linux 或 macOS 上，将命令中的 Python 路径换成 `.venv/bin/python`，直接运行 `evaluate_cpu.py`。小样例复现 V1 的 **32 个 RPE1 扰动、三条零样本基线**，分别为预测无变化、预测 K562 参考均值和直接迁移 K562 的同扰动响应。`results/cpu_demo/` 应生成 96 行逐条件评分和 3 行汇总。完整少样本实验需要下文的数据。[预期逐条件结果](results/stage2/by_condition.csv) · [预期汇总](results/stage2/summary.csv)

## 从单源迁移到四系验证

### V1 K562 迁移到 RPE1

在 400 个固定 RPE1 测试扰动上，直接迁移的 Δ MAE 为 0.07498，零样本 K562 均值为 0.06737。加入 20 条其他 RPE1 扰动的测量后，岭校正降到 **0.06369**。同预算 RPE1 均值为 0.06422，解释了大部分少样本改善。[V1 报告](REPORT.md) · [正式结果](results/stage3/summary.csv) · [V1 样本效率图](results/stage3/sample_efficiency.png)

### V2 四个细胞系轮流作目标

K562、RPE1、HepG2 和 Jurkat 轮流作目标，其余三系提供源响应。四折共用 **400 个正式测试扰动**。20 条观测下，三源等权岭把 Δ MAE 从零样本「预测无变化」的 **0.05718** 降到 **0.05471**。全局学权重在正式测试上的改进区间跨零，一致性门控在另 **70 个扰动**的追加验证上也得到跨零区间。[V2 报告](REPORT_V2.md) · [正式测试](results/v2_baselines/summary.csv) · [学权重](results/v2_source_weights/summary.csv) · [70 条追加验证](results/v2_agreement_followup/summary.csv)

![V2 在 5、10、20 条适配观测下的误差和配对差](results/v2_delivery/sample_efficiency.png)

### V3 校正与源系加权

V3 在同四系、同数据版本上锁定了 **200 个本地留出扰动**和 **100 对固定扰动**。这 200 个条件曾参与 V2 源域均值统计。20 条观测下，对照表达 Pearson 加权把三源等权岭的 Δ MAE 从 **0.055687** 降至 **0.055630**，相对改善约 **0.10%**，高源响应一致性组的改善更大。选对照表达最相似的单源时，Δ MAE 为 **0.056648**。[V3 报告](REPORT_V3.md) · [正式配对结果](results/v3_holdout/summary.csv) · [一致性分组](results/v3_holdout/strata.csv)

小 MLP 残差在两源开发任务和正式评估的两源敏感性分析中都降低了总体误差和扰动对差值误差。使用三源输入时，两项配对区间都跨零。V2 和 V3 使用各自锁定的测试条件，表中差值均在各自的评估组内配对计算。[两源开发结果](results/v3_calibration/summary.csv) · [三源正式结果与两源敏感性](results/v3_holdout/summary.csv)

## 完整复现与结果入口

V1 需要 scPerturb v1.4 的 K562 essential 和 RPE1 H5AD，共约 2.8 GB。V2 和 V3 还需要 HepG2、Jurkat，四份共约 4.93 GB。将原始文件放入 `data/raw/` 后，本地准备脚本校验文件大小和 MD5，并生成正式响应缓存。V3 复用约 332 MB 的 V2 四系主缓存。[文件名与运行顺序](REPRODUCTION.md) · [数据归档](https://zenodo.org/records/13350497) · [四系缓存清单](data/multicell/manifest.json)

| 内容 | 入口 |
| --- | --- |
| 固定划分与适配清单 | [V1](splits/formal.json) · [V2](splits/multicell.json) · [V3](splits/v3.json) · [V3 事前锁定规程](splits/v3_holdout.json) |
| V3 正式结果 | [逐系及合并误差](results/v3_holdout/summary.csv) · [逐扰动和扰动对评分](results/v3_holdout/scores.csv) · [失败案例](results/v3_holdout/failure_cases.csv) |
| 复算记录 | [V1](results/stage4/reproduction.json) · [V2](results/v2_delivery/reproduction.json) · [V3](results/v3_holdout/verification.json) |
| 项目记录 | [V3 计划](PLAN_V3.md) · [进度与阶段核验](STATUS.md) |

CPU 聚合样例源自 Replogle 等人的 Perturb-seq 数据，使用 scPerturb v1.4 归档中的 CC BY 4.0 数据整理。仓库内的样例为批次匹配、归一化后的条件级响应。[原研究](https://doi.org/10.1016/j.cell.2022.05.013) · [scPerturb 归档与许可](https://zenodo.org/records/13350497)
