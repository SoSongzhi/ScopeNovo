#!/usr/bin/env python3
"""ScopeNovo 主重排序管线。

对单张谱图：
  1. PrimeNovo encoder/decoder 生成 spectrum embedding 与 log-probability 矩阵；
  2. 质量过滤 beam search 生成候选肽段；
  3. 谱库索引优先匹配（O(1) 查找），仅对库中缺失的 top-5 候选回退到 Prosit；
  4. 按相似度重排，取 top-1 作为最终预测。
"""

import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from PrimeNovo.denovo.model import Spec2Pep
from scopenovo.generator import PiPrimeWithMassCheck
from scopenovo.spectrum import process_peaks, load_piprime_config
from scopenovo.library import PiPrimeEfficientReranker
from scopenovo.beam_search import fastest_beam_search
from scopenovo.mass import calculate_precursor_mass_from_mz

logger = logging.getLogger(__name__)


def normalize_peptide(peptide: str) -> str:
    """标准化 peptide 序列（L->I，用于等价比较）。"""
    return peptide.replace('L', 'I')


class ScopeNovoReranker:
    """ScopeNovo 谱库感知重排序系统。

    结合：
    - PrimeNovo 的非自回归 de novo 测序（fastest beam search）；
    - 参考谱库的索引匹配；
    - Prosit 理论谱预测（仅对库中缺失候选使用）。

    重排序策略优化：
    - 所有候选先在谱库中查找（快速 O(1) 查找）；
    - 仅对未在库中找到的 top-5 候选调用 Prosit，从而把 Prosit 调用从
      数百次/谱图降到至多 5 次/谱图。
    """

    def __init__(
        self,
        piprime_model_path: str,
        index_file: str,
        output_dir: str,
        device: str = 'cuda'
    ):
        """初始化 reranker。"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        # 加载 PrimeNovo 模型
        logger.info(f"Loading PrimeNovo model: {piprime_model_path}")
        self.piprime_model = Spec2Pep.load_from_checkpoint(
            piprime_model_path,
            map_location=self.device
        )
        self.piprime_model.eval()
        self.piprime_model.to(self.device)

        # 创建带质量检查的候选生成器
        self.piprime_predictor = PiPrimeWithMassCheck(
            self.piprime_model,
            precursor_mass_tol=50,
            isotope_error_range=(0, 1),
            beam_width=100
        )

        # 加载配置
        self.piprime_config = load_piprime_config()

        # 加载谱库 reranker
        logger.info(f"Loading spectral library index: {index_file}")
        self.reranker = PiPrimeEfficientReranker(
            piprime_model=self.piprime_model,
            piprime_config=self.piprime_config
        )
        self.reranker.load_precomputed_index(index_file)

        logger.info("✅ Initialization complete")

    def process_single_spectrum(
        self,
        mz_array: np.ndarray,
        intensity_array: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
        ground_truth: str = "",
        spectrum_idx: int = 0
    ) -> Dict:
        """处理单张谱图，返回重排序结果。"""
        # Step 1: 预处理谱图
        peaks = process_peaks(
            mz_array, intensity_array,
            precursor_mz, precursor_charge,
            self.piprime_config
        )
        peaks = peaks.to(self.device)

        precursor_mass = calculate_precursor_mass_from_mz(precursor_mz, precursor_charge)
        precursors = torch.tensor(
            [[precursor_mass, precursor_charge, precursor_mz]],
            dtype=torch.float32,
            device=self.device
        )

        # Step 2: 生成 spectrum embedding 和 log probability 矩阵
        with torch.no_grad():
            enc_out, enc_mask = self.piprime_model.encoder(peaks.unsqueeze(0))
            spectrum_embedding = enc_out.mean(dim=1).cpu().numpy()[0]

            output_logits, _, _ = self.piprime_model.decoder(
                None, precursors, enc_out, enc_mask
            )
            log_prob_matrix = F.log_softmax(output_logits[0], dim=-1)

        # Step 3: 质量过滤 beam search
        candidates_raw, timing_stats = fastest_beam_search(
            self.piprime_predictor,
            log_prob_matrix,
            precursor_mz,
            precursor_charge,
            target_count=1000,
            top_n=10
        )

        # 转换为 reranker 格式
        candidates_all = []
        candidates_passed = []

        for peptide, score, mass, passes in candidates_raw:
            cand_dict = {
                'peptide': peptide,
                'score': score,
                'mass': mass,
                'passes_mass_check': passes
            }
            candidates_all.append(cand_dict)

            if passes:
                candidates_passed.append({
                    'peptide': peptide,
                    'score': score
                })

        # Step 4: 谱库优先 + Prosit 回退的重排序
        if not candidates_passed:
            result = {
                'peptide': '',
                'similarity': -1.0,
                'denovo_score': 0.0,
                'source': 'Failed',
                'is_correct': False
            }
            similarity_dict = {}
            source_dict = {}
        else:
            # 4.1 查询谱库中的所有候选（快速 O(1) 查找）
            result_db, similarity_dict_db, source_dict_db = self.reranker.rerank_with_external_embedding(
                query_embedding=spectrum_embedding,
                candidates=candidates_passed,
                precursor_mz=precursor_mz,
                precursor_charge=precursor_charge,
                use_prosit=False,  # 第一轮只用谱库
                top_k=3
            )

            # 4.2 识别未在谱库中找到的候选
            not_found_candidates = [
                cand for cand in candidates_passed
                if source_dict_db.get(cand['peptide'], 'NotFound') == 'NotFound'
            ]

            # 4.3 仅对未找到的 top-5 候选使用 Prosit
            if not_found_candidates:
                top5_not_found = sorted(not_found_candidates, key=lambda x: x['score'], reverse=True)[:5]

                result_prosit, similarity_dict_prosit, source_dict_prosit = self.reranker.rerank_with_external_embedding(
                    query_embedding=spectrum_embedding,
                    candidates=top5_not_found,
                    precursor_mz=precursor_mz,
                    precursor_charge=precursor_charge,
                    use_prosit=True,  # 对这些候选使用 Prosit
                    top_k=3
                )

                # 合并结果
                similarity_dict = {**similarity_dict_db, **similarity_dict_prosit}
                source_dict = {**source_dict_db, **source_dict_prosit}
            else:
                # 所有候选都在谱库中找到
                similarity_dict = similarity_dict_db
                source_dict = source_dict_db

            # 4.4 按相似度重新排序所有候选
            all_results = []
            for cand in candidates_passed:
                peptide = cand['peptide']
                all_results.append({
                    'peptide': peptide,
                    'similarity': similarity_dict.get(peptide, -1.0),
                    'denovo_score': cand['score'],
                    'source': source_dict.get(peptide, 'Unknown')
                })

            # 按相似度排序并选择 top-1
            all_results.sort(key=lambda x: x['similarity'], reverse=True)
            result = all_results[0] if all_results else result_db

        # 为所有候选添加 similarity 和 source
        for cand in candidates_all:
            if cand['passes_mass_check'] and cand['peptide'] in similarity_dict:
                cand['similarity'] = similarity_dict[cand['peptide']]
                cand['source'] = source_dict.get(cand['peptide'], 'Unknown')
            else:
                cand['similarity'] = -1.0
                cand['source'] = 'NotChecked'

        # Step 5: 评估准确率
        if result and ground_truth:
            pred_seq = normalize_peptide(result['peptide'])
            true_seq = normalize_peptide(ground_truth)
            result['is_correct'] = (pred_seq == true_seq and true_seq != '')
        else:
            result['is_correct'] = False

        result['num_candidates'] = len(candidates_passed)
        result['num_candidates_total'] = len(candidates_all)
        result['num_candidates_passed'] = len([c for c in candidates_all if c['passes_mass_check']])
        result['timing_stats'] = timing_stats

        return result
