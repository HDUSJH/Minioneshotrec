# MinioneRec - Mini One-Shot Sequential Recommendation

轻量级单交互序列推荐系统，解决小样本/冷启动用户在序列推荐场景下的快速召回问题。

## 核心思路

- **轻量用户序列编码器**：融合 user embedding + 最近 N 次交互 item embedding + 位置编码
- **ProtoNet 风格嵌入对齐**：将冷启动用户/新物品映射到共享嵌入空间
- **Temperature-scaled cosine similarity + in-batch negatives**
- **FAISS 向量检索**：高效 Top-K 召回

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载并预处理数据
python scripts/download_data.py

# 3. 训练
python scripts/train.py --config configs/ml100k.yaml
# 或
python scripts/train.py --config configs/ml1m.yaml

# 4. 评估
python scripts/evaluate.py --config configs/ml100k.yaml --checkpoint best_model.pt
```

## 项目结构

```
minionerec/
├── src/
│   ├── data/          # 数据加载
│   ├── models/        # MinioneRec 模型
│   ├── training/      # Trainer 和指标
│   └── serving/       # FAISS 索引
├── scripts/           # 运行脚本
├── configs/           # 配置文件
└── data/              # 数据目录
```
