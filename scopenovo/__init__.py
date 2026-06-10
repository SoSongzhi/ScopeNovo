"""ScopeNovo —— 面向非自回归 de novo 测序的谱库感知重排序。

该包在 PrimeNovo 非自回归生成的候选肽段之上，引入：
1. precursor 质量过滤的快速 beam search；
2. 谱库（参考谱）索引匹配的高效重排序；
3. 对谱库中缺失候选的 Prosit 理论谱回退预测。
"""

import os
import sys

# 随包分发的 PrimeNovo 模型代码位于项目根（scopenovo 的父目录），
# 在此确保其可被导入，无需用户手动配置 PYTHONPATH。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

__version__ = "1.0.0"
