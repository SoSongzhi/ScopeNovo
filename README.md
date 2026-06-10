# ScopeNovo

**面向非自回归 de novo 肽测序的谱库感知重排序（Spectral-library-aware reranking for non-autoregressive de novo peptide sequencing）。**

ScopeNovo 在 [PrimeNovo](https://github.com/PHOENIXcenter/PrimeNovo) 非自回归模型生成的候选肽段之上，叠加一层谱库感知的重排序：先用 precursor 质量约束的快速 beam search 产生大量候选，再以参考谱库的索引匹配为主、Prosit 理论谱预测为辅，对候选重新打分排序，选出最优肽段。

---

## 方法概述

对每一张 MS/MS 谱图，ScopeNovo 依次执行：

1. **谱图编码** — PrimeNovo encoder 将谱图编码为 spectrum embedding，decoder 输出 `[seq_len, vocab_size]` 的 log-probability 矩阵。
2. **质量过滤 beam search** — 在概率矩阵上做 beam search（`scopenovo/beam_search.py`），用 precursor 质量约束剪枝，生成至多 1000 条候选肽段。
3. **谱库优先重排** — 所有通过质量检查的候选先在预建谱库索引中做 O(1) 查找匹配（`scopenovo/library.py`）。
4. **Prosit 回退** — 仅对谱库中缺失的 top-5 候选调用 Prosit（经 Koina 服务）预测理论谱，将每张谱图的 Prosit 调用从数百次降到至多 5 次。
5. **Top-1 选择** — 按谱图相似度对全部候选重排，取相似度最高者作为最终预测。

---

## 安装

```bash
git clone https://github.com/SoSongzhi/ScopeNovo.git
cd ScopeNovo
pip install -r requirements.txt
```

> PrimeNovo 模型代码已内置于 `PrimeNovo/`，但其运行依赖 `depthcharge-ms`（见 `requirements.txt`）。

### 另需准备（不通过 pip 安装）

| 资源 | 说明 |
|---|---|
| `model_massive.ckpt` | PrimeNovo 预训练权重（约 1.5 GB），未随仓库分发 |
| 谱库索引 `*.pkl` | 由 `python -m scopenovo.build_index` 从参考谱库 MGF 生成 |

---

## 使用

### 1. 构建谱库索引

```bash
python -m scopenovo.build_index <reference_library.mgf>
# 生成 <reference_library.mgf>.efficient_index.pkl
```

### 2. 在 MGF 上运行重排序

```bash
python -m scopenovo.cli testdata/high_nine_validation_1000_converted.mgf \
    --index reference_library.mgf.efficient_index.pkl \
    --model model_massive.ckpt \
    --num_spectra 100
```

| 参数 | 说明 |
|---|---|
| `mgf_file` | 待测 MGF 文件（位置参数） |
| `--index` | 谱库索引 `.pkl`（必填） |
| `--model` | PrimeNovo 权重路径（默认 `model_massive.ckpt`） |
| `--num_spectra` | 处理的谱图数量（默认全部） |
| `--output_interval` | 每 N 张谱图打印一次进度统计（默认 500） |

运行结果写入带时间戳的 `results_<name>_<timestamp>/` 目录，其中 `predicted_peptides.txt` 为逐谱图的 top-1 预测序列。

---

## 项目结构

```
ScopeNovo/
├── scopenovo/                 # ScopeNovo 主代码
│   ├── __init__.py
│   ├── cli.py                 # 命令行入口
│   ├── pipeline.py            # 主重排序管线 (ScopeNovoReranker)
│   ├── beam_search.py         # precursor 质量剪枝 beam search
│   ├── generator.py           # 带质量检查的候选生成器
│   ├── spectrum.py            # 谱图预处理与配置
│   ├── library.py             # 谱库索引匹配 + Prosit 回退
│   ├── mass.py                # 肽段/precursor 质量计算
│   └── build_index.py         # 谱库索引构建工具
├── PrimeNovo/                 # 内置的 PrimeNovo 非自回归模型代码
├── testdata/                  # 样例数据 (high_nine 验证集 1000 张谱图)
├── requirements.txt
└── LICENSE
```

---

## 引用

> 论文信息待补充（ScopeNovo）。

## License

本项目以 MIT License 发布，见 [LICENSE](LICENSE)。
