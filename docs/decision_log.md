# 决策日志

| 日期 | 决策 | 原因 | 是否已看过测试结果 | 影响主分析 | 后续动作 |
|---|---|---|---|---|---|
| 2026-12-07 | 数据源改用 ChEMBL REST API，不下载 5.5 GB SQLite 全库 | 本机到 EBI 的 HTTPS/FTP 批量下载被限速且频繁中断（实测 0.04–1.5 MB/s），API 稳定且 activity 记录自带 assay_description/assay_type/bao_endpoint/document_year | 否 | 是 | 所有查询参数写入分析方案 §3，可完整重放；全库下载保留为可选归档任务 |
| 2026-12-07 | 溶解度/LogD 使用 assay_type=P（理化）而非 A | 抽样显示这两类终点在 ChEMBL 中被标注为理化测定（P），A 类下仅 1,787 条溶解度记录 | 否 | 是 | 方案 §3 已更新 |
| 2026-12-07 | NP 身份采用三层标签（strict / multi / any），连接关系键只作泄漏检查 | 立体异构体与互变异构体不应被无差别合并 | 否 | 是 | 方案 §2 已登记 |
| 2026-12-07 | 分类阈值 pIC50 > 5（IC50 < 10 µM）预先登记 | 避免看到结果后调阈值 | 否 | 是 | 方案 §3 已登记 |
| 2026-12-07 | Caco-2 降为探索性终点，最终退出核心 | ChEMBL 37 中 assay_type=A 的 Permeability 记录仅 350 条，单位可换算且通过描述过滤后仅 25 个分子 | 否 | 是 | 写入 Gate 1 报告 §5 |
| 2026-12-07 | 天然产物主定义由 NP-strict 改为 NP-any，NP-strict 降为敏感性分析 | 三库均为天然产物专属库，命中即具身份证据；实测 NP-strict 仅占 0.6%–3.1%，仅 3 个终点达到 ≥300 门槛，而 NP-any 下 7 个终点达标 | 否（仅看过覆盖统计，未跑模型） | 是 | 分析方案 v1.1 附录 A.2；Gate 1 报告 §4.3 |
| 2026-12-07 | 终点结构定为 5 主（溶解度/logD/PPB/CYP3A4/hERG）+ 4 辅（CYP2D6/CYP2C9/微粒体 t1/2/Vdss） | 按 NP 测试集规模与数据质量排序 | 否 | 是 | Gate 1 报告 §5 |
| 2026-12-07 | 微粒体稳定性改用半衰期 t1/2（log10 min），不用 CLint | 微粒体数据 29,571 条为 T1/2（小时），CLint 仅 7 条 | 否 | 是 | 分析方案 v1.1 附录 A.1 |
| 2026-12-07 | 所有终点主分析只取人源 + 物种未知记录 | PPB/微粒体 40–50% 为非人源，Vdss 约 90% 为动物数据 | 否 | 是 | 分析方案 v1.1 附录 A.3 |

| 2026-12-07 | 时间划分按分子中位发表年份切分（最早60%训练，15%验证，10%校准，最新15%测试） | 无单篇论文级别的时间戳字段稳定可用，中位年份对多来源分子更稳健；实测时间测试集与训练集最大相似度中位数仅0.38 | 是（仅试点） | 是 | 试点报告 §3.2 |
| 2026-12-07 | 基线模型用 LightGBM（装在项目内 .venv，--system-site-packages 继承主环境） | 主 conda 环境 site-packages 无写权限，用户级安装被禁用；项目 venv 保持主环境不被污染 | 否 | 是 | README 环境段 |

| 2026-12-07 | **论文路线定为 A**（用户确认）：NP-any 主定义 + 5 主 4 辅终点，叙事为"域偏移 + 证据稀缺" | 用户明确选择 A；Gate 1 数据显示 A 路线的终点覆盖与 NP 规模均优于 B | 否 | 是 | 本表 + 分析方案 v1.1 |
| 2026-12-07 | **期刊定位**：主投药学一区（J Med Chem / Acta Pharm Sin B / Eur J Med Chem / J Pharm Anal 一类），备选综合刊（Adv Sci / Nat Commun / Sci Bull）；不投纯生物信息学期刊 | 用户明确"发药学刊或者综合刊" | 否 | 是 | 影响论文叙事：以"模型可用性与数据缺口"为主线，算法创新为支撑 |
| 2026-12-07 | 四类划分 + 相似度响应曲线定为论文主图 2/3；随机划分必须与骨架/时间划分并列报告 | 审计发现随机划分测试集 100% 与训练集共享骨架、4.4–5.3% 同连接关系、7% 近邻≥0.95 重复 | 是（仅试点） | 是 | `results/audit/audit_report.md` |
| 2026-12-07 | 报告"NP 差距分解"（覆盖 vs 域特异）作为核心量化指标 | 直接标准化分解显示 49% 可由化学距离解释、51% 为 NP 特异 | 是（仅溶解度） | 是 | 审计报告 §3 |

| 2026-12-07 | logD 增加 -6 ≤ y ≤ 12 的合理性窗口 | 97 条记录把线性分配系数（最大 5×10⁵）存为 LogD，污染分子中位数（试点 MAE 曾达 350） | 是（仅试点） | 是 | 试点报告 §3.4 |
| 2026-12-07 | hERG 通过 extra_files 正式合并 herg_ki.jsonl（Ki/Kd） | 记录类型更全，且保证 05_feasibility 可复现；实测分子 14,190→16,004，但 NP 仅 327→331 | 是（仅试点） | 是 | `src/config.py` herg notes |
| 2026-12-07 | 四个终点（溶解度/logD/PPB/hERG）作为试点与审计的标准集合 | 覆盖三个回归 + 一个分类，且 NP 规模均 ≥300 | 是 | 是 | pilot_report v2 / audit_report v2 |
| 2026-12-07 | 差距分解按终点分别报告，不做汇总平均 | 可解释比例跨终点为 27%（logD）–61%（PPB），汇总会掩盖终点差异 | 是 | 是 | `results/audit/np_gap_decomposition.csv` |

| 2026-12-07 | 接入 CardioTox（Karim 整合集）作为 hERG 外部评估数据，**只评估不训练** | ChEMBL 内 hERG 天然产物只有 331 个；外部数据带来 583 个全新 NP 结构，合并池达 914，统计功效提升 2.8 倍 | 是（仅评估） | 是 | `results/herg_external/report.md` |
| 2026-12-07 | 外部标签（10 µM 二分类）与 ChEMBL（pIC50>5）分开报告，合并池只用于 AUROC | 标签口径异质，混用会污染校准与阈值分析 | 是 | 是 | 同上 §5 |
| 2026-12-07 | 开源发布时只分发 InChIKey + 标签，不分发 CardioTox 原始文件 | 该仓库无 LICENSE 文件，按学术使用处理 | 否 | 是 | 同上 §5.3 |
| 2026-12-07 | 放弃 BindingDB REST 与 RIKEN AMED 整库 | BindingDB 接口返回 0 条可用记录；RIKEN 官方已移除整库下载，需申请 | 否 | 是 | 同上 §1 |

| 2026-12-07 | 试点与审计扩展到 8 终点（+t12_micro、Vdss、CYP3A4、CYP2D6） | 四终点上观察到的排序需检验是否可外推；分类终点只有 1 个不足以支撑"模型鲁棒性"结论 | 是 | 是 | `results/pilot/pilot_report.md` v3 |
| 2026-12-07 | 分类终点的 NP 差距改用**相似度匹配窗口（0.3–0.6）**而非 MAE 重加权 | 分类指标非线性，MAE 重加权不适用；匹配窗口给出因果性对照 | 是 | 是 | `results/audit/audit_report.md` §6.2 |
| 2026-12-07 | **Vdss 从候选终点降级为探索性终点** | NP 占该终点 61.6%，非 NP 仅 419 个，NP 冷启动下域内对照只有 62 个分子，指标在噪声量级 | 是 | 是 | 同上 §6.1；`results/pilot/pilot_report.md` §3.5 |
| 2026-12-07 | pilot/audit 脚本改为 `--endpoints` 增量模式（合并旧 CSV） | 避免重跑单终点时覆盖已有八终点结果 | 是 | 是 | `code/scripts/07_pilot.py`、`09_audit.py` |

| 2026-12-07 | **剔除无 parent SMILES 的分子**并重跑全部试点/审计 | hERG 1,226（7.7%）、logD 39、PPB 33 等此前往模型里输入全零 ECFP，系统性低估结构外推性能（骨架划分 +0.034）；缺失分子中无天然产物，NP 池不变 | 是 | 是 | `results/pilot/pilot_report.md` §5 |
| 2026-12-07 | 差距分解改为带 bootstrap 95% CI，并剔除 Vdss | 低相似度区间的域内分子只有 23–278 个，点估计不稳；Vdss 差距仅 0.02 且域内 23 个，数学上不可分解 | 是 | 是 | `results/audit/audit_report.md` §6.1 |
| 2026-12-07 | 引入 Chemprop 2.3.1 D-MPNN 基线（40 epoch，无早停，MolGraph 缓存） | 检验"容量能否换回 NP 性能"；Windows 下 num_workers>0 会挂起，改为单进程 + 缓存 | 是 | 是 | `code/src/dmpnn.py`、`20_dmpnn.py` |

| 2026-12-07 | D-MPNN 结果：**随机划分与 ECFP4-LightGBM 无实质差异**（5/7 终点 <0.02），时间外推与 NP 保留率提升 2–17 pp | 说明"模型容量"只改善域特异残留，不改变覆盖不足；基准价值在划分而非模型 | 是 | 是 | `results/dmpnn/report.md` |
| 2026-12-07 | D-MPNN 固定 40 epoch、无早停、单种子 | 与指纹基线"未调参"口径一致；CYP2D6 的反向结果在 Limitations 里标注为可能的训练不足 | 是（部分） | 是 | 同上 §4 |

| 2026-12-07 | **主表改为 5 种子（42/1/7/2024/31337）均值 ± SD** | 骨架划分换种子可漂移 0.1 以上（SD 0.035–0.135），单点估计不可比；随机/时间划分 SD ≤0.015，单次即可 | 是 | 是 | `results/pilot/seed_report.md` |
| 2026-12-07 | 时间划分不参与划分随机化（按年份排序唯一确定），其跨种子波动只来自模型初始化 | 保证"时间外推"这一锚点可跨论文复现 | 否 | 是 | `src/splits.py::time_split` |
| 2026-12-07 | NP 冷启动的测试集固定为全部天然产物，仅非 NP 训练池按种子重采样 | 使 NP 侧 SD 只反映训练集覆盖变化，不被测试集抽样混淆 | 是 | 是 | `results/pilot/seed_report.md` §1 |
| 2026-12-07 | 模型比较改用**逐种子配对差**及其 95% CI，而非两次单种子结果相减 | 消除划分抽样噪声，单种子 0.02 量级差异不足以支撑结论 | 是 | 是 | `results/pilot/paired_delta.csv` |

| 2026-12-07 | **骨架划分改为按分子数贪心配平**（原为分组均匀随机） | 分组随机使测试集占比随种子在 10.1%–58.8% 摆动，跨种子 SD 0.035–0.160；配平后固定 60/15/10/15，SD 降至 0.003–0.014，多数终点骨架性能上升（t1/2 +0.120） | 是 | 是 | `results/pilot/scaffold_split_before_after.csv`、`seed_report.md` §2.1 |

| 2026-12-07 | D-MPNN 补齐 3 种子（42/1/7），配对差以 CI 判显著 | 时间划分：溶解度/logD/hERG/CYP3A4 显著为正、CYP2D6 显著为负；NP 冷启动仅 logD/PPB 显著；溶解度 NP 单种子 +0.033 缩至 +0.007（跨零） | 是 | 是 | `results/pilot/paired_delta.csv`、`seed_report.md` v3 §5 |

| 2026-12-08 | D-MPNN 补齐至 5 种子（+2024、31337），全部 8 终点 × 4 划分 | 3 种子下 NP 冷启动仅 logD/PPB 显著，需确认其余终点跨零不是种子不足所致 | 是 | 是 | `results/dmpnn/dmpnn_results_seeds.csv`、`results/pilot/main_model_report.md` |
| 2026-12-08 | ChemBERTa-77M-MTR 改用 lr 1e-4 / 10 epoch（原 2e-5 欠拟合），3 种子 × 4 划分 × 8 终点 | 2e-5 下溶解度 test Spearman 仅 0.47，明显欠拟合，会得出"预训练模型无用"的错误结论 | 是 | 是 | `results/chemberta/chemberta_results.csv`、`logs/27_chemberta_lr1e4.log` |
| 2026-12-08 | **主表统一为三层基线**：弱（Dummy、kNN）、强（LightGBM + RDKit/ECFP4 拼接）、深度（D-MPNN、ChemBERTa） | 单层基线无法支撑"外推差距来自数据覆盖"的论点；强基线在 NP 冷启动上超过两个深度模型，必须同时呈现 | 是 | 是 | `results/pilot/main_model_table.csv`、`main_model_report.md`、`fig_model_compare.png` |
| 2026-12-08 | 主表结论改用**配对差**（lgbm_concat 为参照），不再用排行 | 绝对值随划分变化幅度大于模型间差异；配对差消除划分抽样噪声 | 是 | 是 | `results/pilot/main_pairs.csv` |
| 2026-12-08 | 增加**超参公平性对照**：ECFP4 换用描述符档超参（ff 0.8、leaves 63） | 拼接基线用的是更强超参，审稿人会质疑增益来自容量而非表征 | 是 | 是 | `results/pilot/hparam_control.csv`、`hparam_report.md`、`fig_hparam_control.png` |
| 2026-12-08 | 结论：容量效应跨终点 +0.008（随机）/+0.010（NP），表征效应 +0.026/+0.056 | 拼接增益约 80%–90% 归因于表征；但该对照只覆盖 LightGBM 一族，深度模型未对等调参，须在 Limitation 明写 | 是 | 是 | 同上 |

| 2026-12-08 | D-MPNN 加早停（patience 10）+ 最优轮次回滚 + 可调学习率 | 原实现固定 40 epoch、无早停，而 LightGBM 侧在 valid 上早停，深度基线处于系统性劣势 | 是 | 是 | `code/src/dmpnn.py` |
| 2026-12-08 | D-MPNN 调参网格限制为 6 组 × 2 终点 × 1 种子（随机划分） | 全量网格（8 终点 × 4 划分）成本约 8 小时且边际信息低；有限网格足以判断“是否存在调参空间” | 是（有限） | 是 | `results/dmpnn/tune.csv`、`tune_report.md` |
| 2026-12-08 | 结论：深度侧调参无实质空间（hERG −0.003、溶解度 +0.015，最优配置与未调参点几乎重合） | 排除“深度模型输在调参”这一替代解释，使“表征与覆盖才是主因”成立 | 是 | 是 | 同上 |
| 2026-12-08 | 最优配置（lr 1e-4、hidden 600、depth 4）在 4 终点 × 2 划分 × 3 种子确认 | 仅在 2 个终点上调参会引出“选择性报告”质疑，故在结论依赖的终点上复验 | 是 | 是 | `results/dmpnn/dmpnn_tuned.csv` |
| 2026-12-08 | 确认结果：调参后 D-MPNN 相对拼接基线平均 −0.029（−0.065 ~ +0.013），仅 logD NP 冷启动小幅反超（0.796 vs 0.784） | 保留“逐终点成立或不成立”的表述，不做整体胜负结论 | 是 | 是 | `tune_report.md` §3 |

| 2026-12-08 | 外部 hERG 评估升级为 3 种子 + RDKit/ECFP4 拼接表征 | 原评估仅 1 种子且 ECFP4，外推水平不可作结论 | 是 | 是 | `results/herg_external/eval_seeds.csv` |
| 2026-12-08 | 结论：外部 583 个未出现在 ChEMBL 的天然产物 AUROC 0.817±0.005；ChEMBL NP 0.856 与域内 0.862 仅差 0.006（ECFP4 下为 0.067） | 再度支持“差距主要是表征问题”；外部相似度分箱无单调趋势，须与 conformal 分层结论分开表述 | 是 | 是 | `results/herg_external/report_seeds.md`、`fig_external_seeds.png` |
