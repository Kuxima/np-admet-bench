# 数据卡：NP-ADMET Bench

## 1 数据集概述

- **名称**：NP-ADMET Bench（天然产物化学空间下的 ADMET 泄漏感知基准）
- **内容**：8 个 ADMET 终点的逐分子标签表、四类划分的 molecule→role 分配表、
  天然产物标注列、以及全部模型的逐分子预测。
- **规模**：245,528 条终点记录，121,675 个唯一分子（ChEMBL 37）；
  天然产物索引 765,335 个唯一 InChIKey（COCONUT + LOTUS + NPAtlas）。
- **用途**：ADMET 模型在天然产物化学空间下的外推评测、不确定性评测、
  表征与覆盖消融。

## 2 终点与规模

| 终点 | 任务 | 分子数 | NP 分子数 | NP 占比 |
|---|---|---|---|---|
| Solubility (logS) | regression | 47,072 | 1,259 | 2.7% |
| logD | regression | 30,696 | 1,435 | 4.7% |
| PPB | regression | 10,448 | 936 | 9.0% |
| Microsomal t1/2 | regression | 12,162 | 260 | 2.1% |
| Vdss（探索性） | regression | 1,086 | 671 | 61.8% |
| hERG | classification | 14,778 | 331 | 2.2% |
| CYP3A4 | classification | 9,911 | 414 | 4.2% |
| CYP2D6 | classification | 6,803 | 310 | 4.6% |

排除：CYP2C9（NP 222，未达 300 阈值）、Caco-2（n=25）。

## 3 字段说明（逐分子表）

| 字段 | 含义 |
|---|---|
| `molecule_chembl_id` | ChEMBL 分子 ID |
| `smiles_parent` | 标准化后的母体 SMILES（最大片段、电荷中和、互变异构规范化） |
| `ik_parent_full` / `ik_parent_conn` | InChIKey 全键 / 连接层键（多级去重依据） |
| `scaffold` | Bemis-Murcko 骨架 |
| `y` | 回归终点标签（已统一单位） |
| `label` | 分类终点标签（0/1，聚合规则见 §5） |
| `n_measure` / `spread` | 聚合前的测量条数与离散度 |
| `is_np_strict` / `is_np_multi` / `is_np_any` | 三级天然产物标注 |
| `sources` / `match_level` | 命中的 NP 库与匹配层级 |
| `year` | 测量年份中位数（时间划分依据） |

## 4 划分定义

| 划分 | 训练/验证/标定/测试 | 说明 |
|---|---|---|
| random | 60/15/10/15 | 分子级随机 |
| scaffold | 60/15/10/15 | 按骨架降序贪心配平；测试集固定 |
| time | 按年份升序切分 | 不随种子变化 |
| np_coldstart | 训练/验证仅非 NP | `test` = 全部 NP（域外）；`test_id` = 非 NP 留出（域内对照） |

种子：42、1、7、2024、31337（深度模型部分终点为 3 种子：42、1、7）。

## 5 已知偏差与限制

1. **数据来源单一**：ChEMBL 37 快照，未跨版本追踪；时间划分的退化部分来自标签口径漂移。
2. **天然产物覆盖极不均衡**：Vdss 达 61.8%，其余终点 2%–9%，Vdss 仅作探索性终点。
3. **聚合规则**：同一分子的多次测量按终点约定聚合（回归取中位数，分类按多数阈值判定），
   `spread` 列给出离散度，未过滤离群测量。
4. **不含渗透性（Caco-2）与 CYP2C9**：NP 覆盖不足。
5. **外部数据**：CardioTox/Karim 仅用于评估，不参与训练，且不随本数据集再分发。

## 6 许可

派生数据源自 ChEMBL（CC BY-SA 4.0），须以同协议分发；代码 MIT。
详见 `docs/DATA_LICENSE.md`。
