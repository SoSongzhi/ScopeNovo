#!/usr/bin/env python3
"""ScopeNovo 命令行入口。

在任意 MGF 文件上运行 ScopeNovo 谱库感知重排序。

用法:
    python -m scopenovo.cli <mgf_file> --index <index.pkl> [--model model.ckpt] [--num_spectra N]

示例:
    python -m scopenovo.cli testdata/high_nine_validation_1000_converted.mgf \\
        --index reference_dataset.efficient_index.pkl --num_spectra 100
"""

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

from pyteomics import mgf
from tqdm import tqdm

from scopenovo.pipeline import ScopeNovoReranker

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='ScopeNovo —— 在 MGF 文件上运行谱库感知重排序',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m scopenovo.cli data.mgf --index index.pkl
  python -m scopenovo.cli testdata/test.mgf --index index.pkl --num_spectra 100
  python -m scopenovo.cli data.mgf --model custom.ckpt --index custom_index.pkl
        """
    )
    parser.add_argument('mgf_file', type=str, help='MGF 文件路径')
    parser.add_argument('--index', type=str, required=True,
                        help='谱库索引文件路径（由 scopenovo.build_index 生成）')
    parser.add_argument('--model', type=str, default='model_massive.ckpt',
                        help='PrimeNovo 模型 checkpoint 路径（默认：model_massive.ckpt）')
    parser.add_argument('--num_spectra', type=int, default=None,
                        help='要处理的谱图数量（默认：全部）')
    parser.add_argument('--output_interval', type=int, default=500,
                        help='每 N 个谱图输出一次统计（默认：500）')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    mgf_file = args.mgf_file
    piprime_model = args.model
    index_file = args.index
    num_spectra = args.num_spectra
    output_interval = args.output_interval

    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mgf_basename = Path(mgf_file).stem
    output_dir = Path(f"results_{mgf_basename}_{timestamp}")
    output_dir.mkdir(exist_ok=True)

    # 验证文件
    if not os.path.exists(mgf_file):
        logger.error(f"❌ MGF file not found: {mgf_file}")
        return
    if not os.path.exists(piprime_model):
        logger.error(f"❌ PrimeNovo model not found: {piprime_model}")
        return
    if not os.path.exists(index_file):
        logger.error(f"❌ Index file not found: {index_file}")
        logger.info("Please run `python -m scopenovo.build_index` first to create the index")
        return

    # 打印配置
    logger.info(f"\n{'='*80}")
    logger.info("ScopeNovo - Spectral-library-aware reranking")
    logger.info(f"{'='*80}")
    logger.info(f"MGF file: {mgf_file}")
    logger.info(f"PrimeNovo model: {piprime_model}")
    logger.info(f"Index file: {index_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Number of spectra: {num_spectra if num_spectra else 'All'}")
    logger.info(f"Output interval: {output_interval}")
    logger.info(f"{'='*80}\n")

    # 初始化 reranker
    reranker = ScopeNovoReranker(piprime_model, index_file, output_dir)

    # 统计变量
    total = 0
    correct = 0
    total_candidates = 0
    total_beam_time = 0.0
    source_stats = {'Database': 0, 'Prosit': 0, 'Failed': 0}
    predicted_peptides = []  # 批量写入缓冲

    # 创建结果文件
    results_file = output_dir / "predicted_peptides.txt"
    results_handle = open(results_file, 'w', encoding='utf-8')
    logger.info(f"Results will be saved to: {results_file}\n")

    # 读取谱图
    logger.info("Processing spectra...\n")
    with mgf.MGF(mgf_file) as reader:
        if num_spectra:
            spectra_list = list(reader)[:num_spectra]
        else:
            spectra_list = list(reader)

    total_spectra = len(spectra_list)
    logger.info(f"Total spectra to process: {total_spectra}\n")

    for idx, spec in enumerate(tqdm(spectra_list, desc="Processing", unit="spectrum")):
        try:
            # 提取谱图信息
            pepmass = spec['params'].get('pepmass', [0])
            precursor_mz = pepmass[0] if isinstance(pepmass, (list, tuple)) else pepmass

            charge = spec['params'].get('charge', [2])
            precursor_charge = charge[0] if isinstance(charge, (list, tuple)) else charge
            if isinstance(precursor_charge, str):
                precursor_charge = int(precursor_charge.replace('+', ''))

            ground_truth = spec['params'].get('seq', '')
            if not ground_truth:
                continue

            # 处理谱图
            result = reranker.process_single_spectrum(
                spec['m/z array'], spec['intensity array'],
                precursor_mz, precursor_charge, ground_truth, idx
            )

            # 更新统计
            total += 1
            if result['is_correct']:
                correct += 1

            total_candidates += result.get('num_candidates', 0)
            total_beam_time += result.get('timing_stats', {}).get('total_time', 0)

            source = result.get('source', 'Unknown')
            if source in source_stats:
                source_stats[source] += 1

            # 收集结果到缓冲（批量写入）
            predicted_peptides.append(result.get('peptide', ''))

            # 每 100 个谱图批量写入
            if total % 100 == 0:
                for pep in predicted_peptides:
                    results_handle.write(f"{pep}\n")
                results_handle.flush()
                predicted_peptides = []

            # 定期输出统计
            if total % output_interval == 0:
                logger.info(f"\n{'='*80}")
                logger.info(f"Progress: {total}/{total_spectra}")
                logger.info(f"{'='*80}")
                logger.info(f"Correct: {correct}/{total}")
                logger.info(f"Accuracy: {correct/total*100:.2f}%")
                logger.info(f"Average candidates: {total_candidates/total:.1f}")
                logger.info(f"Average beam search time: {total_beam_time/total*1000:.2f} ms")
                logger.info("Source stats:")
                for src, cnt in source_stats.items():
                    if cnt > 0:
                        logger.info(f"  {src}: {cnt} ({cnt/total*100:.1f}%)")
                logger.info(f"{'='*80}\n")

        except Exception as e:
            tqdm.write(f"Error processing spectrum {idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 写入剩余结果
    if predicted_peptides:
        for pep in predicted_peptides:
            results_handle.write(f"{pep}\n")
        results_handle.flush()
    results_handle.close()
    logger.info(f"\nPredicted peptides saved to: {results_file}")

    # 最终结果
    if total == 0:
        logger.warning("No spectra with ground-truth sequence were processed.")
        return

    logger.info(f"\n{'='*80}")
    logger.info("Final Results")
    logger.info(f"{'='*80}")
    logger.info(f"Total spectra: {total}")
    logger.info(f"Correct predictions: {correct}")
    logger.info(f"Accuracy: {correct/total*100:.2f}%")
    logger.info("")
    logger.info(f"Average candidates: {total_candidates/total:.1f}")
    logger.info(f"Average beam search time: {total_beam_time/total*1000:.2f} ms")
    logger.info("")
    logger.info("Source statistics:")
    for source, count in source_stats.items():
        if count > 0:
            logger.info(f"  {source}: {count} ({count/total*100:.1f}%)")
    logger.info("")
    logger.info(f"Results saved in: {output_dir}/")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    main()
