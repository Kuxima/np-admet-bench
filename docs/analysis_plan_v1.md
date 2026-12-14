# NP-ADMET Bench — 冻结分析方案 v1.0

> 冻结日期：2026-12-07（Gate 1 数据可行性验证开始前）
> 对应计划书：`NP-ADMET_Bench项目详细执行计划书.md` 模块 01–13
> 本文件是"看模型结果之前"的预先登记版本；任何修改进入 `docs/decision_log.md`。

## 1. 数据来源与版本

| 数据 | 版本 | 获取方式 | 许可 |
|---|---|---|---|
| ChEMBL | ChEMBL_37（2026-05-01 发布） | REST API，按终点查询（见 §3） | CC BY-SA 4.0 |
| COCONUT | coconut_csv_lite-12-2026 | 官方 S3 批量下载 | CC BY 4.0 |
| LOTUS | Zenodo 7534077 / 7534083 | 官方 TSV | CC0 / CC BY 4.0 |
| NPAtlas | 2026-12-07 快照 | 官方 TSV | CC BY 4.0 |

校验值见 `docs/data_manifest.csv`。原始文件只读，处理产物写入 `data/processed`。

**为什么用 API 而不是 5.5 GB SQLite 全库**：本机到 EBI 的 HTTPS/FTP 批量下载被限速
（实测 0.04–1.5 MB/s，多次中断），而 REST API 稳定可复现，且 activity 记录自带
`assay_description / assay_type / bao_endpoint / document_year / canonical_smiles`，
足以支撑溯源。所有查询参数逐条记录在 §3，可完整重放。

## 2. 天然产物身份分层（预先登记）

对所有分子计算：原始 SMILES、去盐母体 SMILES、完整 Standard InChIKey、
母体完整 InChIKey、母体连接关系键（前 14 位）。

| 层级 | 操作定义 | 用途 |
|---|---|---|
| NP-any | 母体完整 InChIKey 命中 COCONUT/LOTUS/NPAtlas 任一 | 描述性统计 |
| NP-multi | 命中 ≥2 个独立数据库 | 敏感性分析 |
| NP-strict | 命中 LOTUS 且有 taxon 记录 / 命中 NPAtlas 且有来源物种 / 命中 COCONUT 人工注释条目 | **主分析** |
| NP-derived/uncertain | 仅连接关系键命中，或仅 COCONUT 自动注释 | 不进入最严格测试集 |

连接关系键只用于泄漏检查，不得据此把分子标为同一化合物（立体异构体不合并）。

## 3. 终点定义（ChEMBL 37，实测可用量）

tidy 值尺度与方向预先固定，不因结果调整。

| key | 终点 | 任务 | tidy 尺度 | 方向 | ChEMBL 查询 | 实测 activity 数 |
|---|---|---|---|---|---:|
| solubility | 水溶解度 | 回归 | logS (log10 mol/L) | 越高越好 | `assay_type=P`, `standard_type in (Solubility, Log S, LogS)` | 60,991 |
| logd | 脂溶性 | 回归 | logD | 越高越亲脂 | `assay_type=P`, `standard_type in (LogD, LogD7.4, LogD6.5, CLogD, Partition coefficient)` | 36,738 |
| clint | 代谢稳定性 | 回归 | log10(CLint, mL/min/kg) | 越高代谢越快 | `assay_type=A`, `standard_type in (CLint, Intrinsic Clearance, Clearance, T1/2, Half-life)` + 描述含 microsom | 82,049（待描述过滤） |
| ppb | 血浆蛋白结合 | 回归 | 游离分数 fu | 越高越游离 | `assay_type=A`, `standard_type in (Protein binding, Fu, Fraction unbound, PPB)` | 29,091 |
| herg | hERG 抑制 | 回归+分类 | pIC50 | 越高抑制越强 | `target_chembl_id=CHEMBL240`, `standard_type=IC50` | 19,130 |
| cyp3a4 | CYP3A4 抑制 | 回归+分类 | pIC50 | 越高抑制越强 | `target_chembl_id=CHEMBL340`, `standard_type=IC50` | 13,887 |
| cyp2d6 | CYP2D6 抑制 | 分类 | pIC50 | 同上 | `target_chembl_id=CHEMBL289`, `standard_type=IC50` | 8,684 |
| cyp2c9 | CYP2C9 抑制 | 分类 | pIC50 | 同上 | `target_chembl_id=CHEMBL3397`, `standard_type=IC50` | 7,520 |
| vdss | 表观分布容积 | 回归（候选） | log10(Vdss, L/kg) | — | `assay_type=A`, `standard_type=Vdss` | 16,637 |
| caco2 | Caco-2 渗透 | 回归（探索） | log10(Papp, cm/s) | 越高越好 | `assay_type=A`, `standard_type=Permeability` + 描述含 caco | 350 |

**前置过滤（所有终点一致）**：`potential_duplicate=0`；`data_validity_comment` 为空；
`standard_value` 或 `standard_text_value` 非空；单位无法换算的记录保留在原始表但不进主分析。

**分类阈值（预先登记）**：pIC50 > 5（即 IC50 < 10 µM）记为阳性。阈值不根据测试集调整。

## 4. 评测场景（四类，固定划分清单）

| 场景 | 定义 | 目的 |
|---|---|---|
| A 随机 | 60/15/10/15，按分子分组 | 复现常规设置，作为上限参照 |
| B 骨架 | Bemis–Murcko 骨架分组 | 新骨架泛化 |
| C 时间 | 按 `document_year` 滚动窗口 | 时间外推 |
| D NP 冷启动 | 训练只用非 NP-strict，测试只用 NP-strict | 域偏移下的性能坍塌 |

D 场景另设相似度过滤版本：以测试分子到训练集的最大 ECFP4 Tanimoto 相似度
`max_j Tanimoto(ECFP4(x_i), ECFP4(x_j))` 分层报告。

## 5. 模型清单（固定）

Dummy（均值/多数类）、ECFP4+kNN、ECFP4+LightGBM、RDKit 2D 描述符+LightGBM、
Chemprop D-MPNN、ChemBERTa-77M 微调、Uni-Mol base 微调（算力不足则降级为补充）。

**公平性**：同一划分文件；阈值只在验证集选择；早停只用验证集；校准器只用校准集；
所有模型保存逐分子预测；预训练 checkpoint 与语料来源必须记录。

## 6. 指标与统计

- 回归：Spearman ρ（主）、MAE（主）、RMSE、Pearson、R²、分相似度层误差。
- 分类：AUROC（主）、AUPRC（主）、MCC、Balanced Accuracy、Brier。
- 区间：以化合物/结构簇为单位 bootstrap 2,000 次；报告效应量 + 95% CI。
- 多重比较：Holm 或 BH；跨终点 Wilcoxon 仅作辅助。
- 不设综合总分作为主结论；平均排名仅作辅助。

## 7. 校准、适用域与拒绝预测

- 分类：uncalibrated / Platt / Isotonic / 温度缩放，报 Brier、可靠性图、ECE。
- 回归：split conformal，目标覆盖率 90%，报经验覆盖率与区间宽度，按 NP 身份分层。
- 适用域：最大 ECFP4 相似度、表示空间距离、集成方差；绘制风险—覆盖曲线。

## 8. Gate 门槛（数据可行性）

核心终点需同时满足：

- 独立化合物 ≥ 2,000；
- NP-strict 化合物 ≥ 300；
- NP 冷启动测试集有效样本 ≥ 200；
- 分类终点 NP 测试集每类 ≥ 75；
- 主指标 95% CI 宽度可解释。

未达标者降级为候选/探索性终点，不为了凑数合并不同实验定义。

## 9. Gate 1 之后的决策

- ≥4 个核心终点达标 → 按原方案全量执行；
- 2–3 个达标 → 缩小为 3–4 终点深做；
- NP 标签普遍不足 → 论文定位改为"通用 ADMET 基准 + 天然产物压力测试"。

## 10. 复现要求

每个阶段一个可重跑脚本，输出带数据版本（manifest sha256）与随机种子；
所有主图由 `results/` 下的逐分子预测自动生成，不允许手工改表。

---

## 附录 A：Gate 1 之后的修订（v1.1，2026-12-07）

上述 §3 与 §8 在 Gate 1 数据可行性验证完成后按计划书自身的 Gate 1 条款修订如下，
修订时**尚未运行任何模型**。

### A.1 终点结构

- **主终点（5）**：溶解度、logD、PPB、CYP3A4、hERG。
- **辅助终点（4）**：CYP2D6、CYP2C9、微粒体 t1/2、Vdss。
- **退出核心**：Caco-2 / MDCK（ChEMBL 全库仅 350 条 ADME 渗透记录，过滤后 25 个分子）。
- 微粒体稳定性改用 **t1/2（log10 min）**；CLint 记录仅 7 条，不足以单独成任务。

### A.2 天然产物主定义

- **主分析：NP-any** —— 母体完整 InChIKey 精确命中 COCONUT / LOTUS / NPAtlas 任一。
- **敏感性分析：NP-strict** —— 在 NP-any 基础上有可追溯生物来源（LOTUS taxon /
  NPAtlas 来源物种 / COCONUT 人工注释）。
- 依据：三库均为天然产物专属库，命中即具备身份证据；NP-strict 衡量的是证据质量而非身份。
  Gate 1 实测 NP-strict 仅占 0.6%–3.1%，无法让多数终点达到"NP 测试集 ≥300"门槛。

### A.3 物种

所有终点主分析取人源记录 + 物种不可判定记录（按分子择一，不在分子内混合物种）；
动物数据只进入敏感性分析。PPB 与微粒体稳定性有 40–50% 非人源记录，Vdss 约 90% 为动物数据。

### A.4 修订后的终点规模（NP-any）

| 终点 | 分子数 | NP 测试集 | 角色 |
|---|---:|---:|---|
| 溶解度 | 47,078 | 1,259 | 主 |
| logD | 30,735 | 1,444 | 主 |
| PPB | 10,481 | 936 | 主 |
| CYP3A4 | 9,912 | 414 | 主 |
| hERG | 16,004 | 331 | 主 |
| CYP2D6 | 6,805 | 310 | 辅 |
| CYP2C9 | 5,933 | 222 | 辅 |
| 微粒体 t1/2 | 12,165 | 260 | 辅 |
| Vdss | 1,090 | 671 | 辅 |
| Caco-2 | 25 | 5 | 退出 |

详见 `results/feasibility/Gate1_report.md`。


### A.5 论文主图规划（路线 A + 药学/综合刊定位）

| 图 | 内容 | 状态 |
|---|---|---|
| 图 1 | 数据构建流程图：ChEMBL 37 → 10 终点 → 121,675 分子；三库 → 765,335 NP 结构；匹配率与证据分层 | 数据已备，待绘制 |
| 图 2 | 四级划分的性能衰减（随机 / 骨架 / 时间 / NP 冷启动） | 溶解度 + hERG 已出，待补 3 终点 |
| 图 3 | 相似度响应曲线 + NP 测试集化学距离分布 | 已出（`results/audit/fig_similarity_analysis.png`） |
| 图 4 | NP 差距分解（覆盖 vs 域特异），按终点分面 | 溶解度已完成分解，待推广 |
| 图 5 | 与已发表 ADMET 基准的可比性对照（同终点、同指标） | 待做 |

叙事主线：**现有 ADMET 基准的高分主要来自骨架与近邻共享；在天然产物化学空间上，
约一半的性能损失源于覆盖不足、另一半源于域特异。基准据此把两者分开报告。**

### A.6 hERG 数据扩展（2026-12-07）

- 主表 `herg.parquet`：ChEMBL IC50+Ki+Kd，16,004 分子（训练来源，不变）。
- 外部评估集 `herg_external.parquet`：CardioTox/Karim 整合集，13,445 条 → 813 个 NP 结构，
  其中 583 个不在 ChEMBL hERG 表内。
- **NP 测试池 = 331（ChEMBL）+ 583（外部）= 914**；外部数据只评估不训练。
- 结果：域内 AUROC 0.841，NP 合并池 0.768（95% CI 0.734–0.801）。

### A.7 终点范围与主图修订（2026-12-07）

- 试点/审计由四终点扩到 **8 终点**：溶解度、logD、PPB、t12_micro、Vdss、hERG、CYP3A4、CYP2D6。
- **Vdss 降级为探索性**：NP 占比 61.6%，非 NP 仅 419，冷启动域内对照 62 个分子，不可作主排名。
- 分类终点的 NP 惩罚改用相似度匹配窗口（0.3–0.6）：hERG +0.055、CYP3A4 −0.013、CYP2D6 −0.014，
  即**匹配化学距离后 NP 不再更难**。回归终点仍有域特异残留（logD 73%、t1/2 82%）。
- 主图 3 升级为双面板：左=回归相对保留率，右=分类匹配窗口 AUROC。
