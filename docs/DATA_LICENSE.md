# 数据许可与再分发说明

本仓库代码与派生数据的许可**不同**，发布前必须按下面逐项处理。

## 1 上游数据源

| 数据源 | 版本 | 许可 | 本项目的使用方式 |
|---|---|---|---|
| ChEMBL | 37 | CC BY-SA 4.0 | 通过 REST API 定向抽取活性记录，标准化后聚合为逐分子标签 |
| COCONUT | 2.x | CC BY 4.0 | 仅用于构建天然产物结构索引（InChIKey） |
| LOTUS | 最新 | CC0 / CC BY 4.0 | 同上 |
| NPAtlas | 最新 | CC BY 4.0 | 同上 |
| CardioTox | 仓库快照 | **无 LICENSE 文件** | 仅用于外部 hERG 评估，不参与训练 |

## 2 派生数据的许可约束

- ChEMBL 采用 CC BY-SA 4.0，**其衍生数据集必须同样以 CC BY-SA 4.0 分发**。
  因此本项目发布的逐分子标签表（SMILES/InChIKey + 聚合标签 + NP 标注）只能按
  CC BY-SA 4.0 发布，不能改成 CC BY 或 CC0。
- COCONUT/LOTUS/NPAtlas 只贡献 InChIKey 布尔标注，不改变 ChEMBL 侧的 share-alike 义务。

## 3 CardioTox 的处理

上游仓库**没有 LICENSE 文件**，默认保留所有权利。当前做法：

- 不发布 CardioTox 的原始记录或任何可反推其原始行的子集；
- 如需在论文中报告外部评估结果，只公开 **InChIKey + 标签** 派生集，
  并在 README 写明来源与获取方式（使用者自行向上游申请）；
- ⟨待用户确认⟩ 是否接受"仅发布 InChIKey+标签派生集"这一口径。

## 4 代码许可

代码建议 MIT。⟨待用户确认⟩ 若希望整体统一为 CC BY-SA 4.0（便于与数据一致），
需注意 MIT 与 share-alike 的混用会给下游带来解释成本，通常的做法是
**代码 MIT、数据 CC BY-SA 4.0** 并在 README 显式说明。
