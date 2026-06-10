#!/usr/bin/env python
"""
使用PiPrime的高效重排序器
基于efficient_reranker.py的逻辑，但使用PiPrime非自回归模型

特点:
1. 使用PiPrime CTC模型生成候选peptide
2. 支持大beam size (100条候选)
3. 预建索引，快速检索
4. 计算Top-3最高相似度的平均值
5. 混合策略：Database优先，Prosit fallback
"""

import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import requests
import urllib3
import re
import logging

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import yaml
import os
import sys
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from pyteomics import mgf, mass

# 添加项目根路径（scopenovo 的父目录），以便导入 PrimeNovo 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PrimeNovo.denovo.model import Spec2Pep

try:
    import spectrum_utils.spectrum as sus
except ImportError:
    print("警告: spectrum_utils未安装，将使用简化的谱图预处理")
    sus = None

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def load_piprime_config():
    """加载PiPrime配置"""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PrimeNovo", "config.yaml"
    )
    if os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f)
    else:
        # 默认配置
        return {
            "min_mz": 50.0,
            "max_mz": 2500.0,
            "remove_precursor_tol": 2.0,
            "min_intensity": 0.01,
            "n_peaks": 200,
            "max_length": 30
        }


def process_peaks(mz_array, int_array, precursor_mz, precursor_charge, config):
    """预处理质谱峰数据（使用spectrum_utils）"""
    if sus is None:
        # Fallback: 简单处理
        valid_idx = int_array > 0
        mz_array = mz_array[valid_idx]
        int_array = int_array[valid_idx]
        
        sorted_idx = np.argsort(mz_array)
        mz_array = mz_array[sorted_idx]
        int_array = int_array[sorted_idx]
        
        if len(int_array) > 0:
            int_array = int_array / np.max(int_array)
        
        if len(mz_array) > config["n_peaks"]:
            top_idx = np.argsort(int_array)[-config["n_peaks"]:]
            top_idx = np.sort(top_idx)
            mz_array = mz_array[top_idx]
            int_array = int_array[top_idx]
        
        return torch.tensor(np.array([mz_array, int_array])).T.float()
    
    # 使用spectrum_utils
    spectrum = sus.MsmsSpectrum(
        "", precursor_mz, precursor_charge, 
        mz_array.astype(np.float64), 
        int_array.astype(np.float32)
    )
    try:
        spectrum.set_mz_range(config["min_mz"], config["max_mz"])
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.remove_precursor_peak(config["remove_precursor_tol"], "Da")
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.filter_intensity(config["min_intensity"], config["n_peaks"])
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.scale_intensity("root", 1)
        intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
        return torch.tensor(np.array([spectrum.mz, intensities])).T.float()
    except ValueError:
        return torch.tensor([[0, 1]]).float()

