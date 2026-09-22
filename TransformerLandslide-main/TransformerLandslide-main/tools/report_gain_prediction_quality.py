"""Recompute classification and probability metrics from saved routing outputs.

No model fitting, threshold optimization, or new data partition is involved.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

from src.cross_event import write_json
from src.dataset_bundle import sha256_file


METHODS = {
    'gain_mean': '收益均值路由', 'gain_guarded': '保守收益路由',
    'student_loss_shared': '学生误差路由（同规划器）',
    'static_target_logistic': '目标域静态逻辑回归',
}
FIELDS = ('auc', 'f1', 'acc', 'brier', 'ap', 'precision', 'recall', 'fpr', 'balanced_acc')


def run(out):
    out = Path(out)
    records, summaries, hashes, samples = [], [], {}, {}
    for event in ('noto', 'Kaikōura'):
        label_path = out / f'{event}_evaluation.npz'
        hashes[str(label_path)] = sha256_file(label_path)
        with np.load(label_path, allow_pickle=False) as archive:
            y = archive['labels']
        samples[event] = {'rows': len(y), 'positives': int(y.sum()), 'prevalence': float(y.mean())}
        for method in METHODS:
            group = []
            for seed in (42, 43, 44):
                if method in ('gain_mean', 'gain_guarded'):
                    path = out / 'policies' / event / f'n500_s{seed}' / f'{method}_c0.25.npz'
                else:
                    fraction = 0 if method == 'static_target_logistic' else .25
                    path = out / 'matched_controls_shared' / f'{event}_{method}_n500_s{seed}_c{fraction:g}.npz'
                hashes[str(path)] = sha256_file(path)
                with np.load(path, allow_pickle=False) as archive:
                    p = archive['probabilities']
                if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                    raise ValueError('Invalid saved probability vector.')
                decision = p > .5
                tn, fp, fn, tp = map(int, confusion_matrix(y, decision, labels=[0, 1]).ravel())
                row = {'event': event, 'method': method, 'seed': seed,
                    'auc': float(roc_auc_score(y, p)), 'f1': float(f1_score(y, decision)),
                    'acc': float(accuracy_score(y, decision)), 'brier': float(brier_score_loss(y, p)),
                    'ap': float(average_precision_score(y, p)),
                    'precision': float(precision_score(y, decision, zero_division=0)),
                    'recall': float(recall_score(y, decision)), 'fpr': fp / (fp + tn),
                    'balanced_acc': float(balanced_accuracy_score(y, decision)),
                    'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
                # Independently check threshold metrics using the confusion counts.
                np.testing.assert_allclose([row['acc'], row['f1'], row['recall'], row['precision']],
                    [(tp + tn) / len(y), 2 * tp / (2 * tp + fp + fn), tp / (tp + fn), tp / (tp + fp)],
                    atol=1e-14, rtol=1e-14)
                records.append(row)
                group.append(row)
            summaries.append({'event': event, 'method': method, **{
                key: {'mean': float(np.mean([r[key] for r in group])),
                      'sd': float(np.std([r[key] for r in group], ddof=1))} for key in FIELDS}})
    result = {'protocol': {'target_labels_per_fit': 500, 'seeds': [42, 43, 44], 'ddof': 1,
        'repetitions': 'three label draws on the same locked geography, not folds',
        'classification_rule': 'p > 0.5; no threshold search', 'expert_budget_fraction_cap': .25,
        'static_target_expert_cost': 0, 'final_holdout_access': False,
        'prediction_alignment': 'same row order verified in main experiment; original hashes retained'},
        'samples': samples, 'summary': summaries, 'per_seed': records, 'input_sha256': hashes}
    write_json(out / 'classification_metrics_500.json', result)
    lines = ['# 滑坡预测质量：分类指标与概率指标', '',
        'Brier 是收益学习的逐点监督目标之一，不能代替最终 AUC、F1、ACC、召回率和误报率评价。',
        '以下结果从已保存预测重新计算，没有重新训练或调整阈值。每次使用相同 500 个目标标签；路由的专家成本上限25%，静态适配不调用专家。',
        '分类规则统一为严格 p > 0.5。均值±SD来自种子42/43/44的三次标签抽样，ddof=1；不是交叉验证折间不确定性。', '',
        '|事件|方法|ROC-AUC ↑|F1 ↑|ACC ↑|Brier ↓|', '|---|---|---:|---:|---:|---:|']
    for row in summaries:
        values = [f'{row[k]["mean"]:.4f}±{row[k]["sd"]:.4f}' for k in ('auc', 'f1', 'acc', 'brier')]
        lines.append(f'|{row["event"]}|{METHODS[row["method"]]}|' + '|'.join(values) + '|')
    lines += ['', '|事件|方法|Precision ↑|Recall ↑|FPR ↓|Balanced ACC ↑|AP ↑|',
              '|---|---|---:|---:|---:|---:|---:|']
    for row in summaries:
        values = [f'{row[k]["mean"]:.4f}±{row[k]["sd"]:.4f}' for k in ('precision', 'recall', 'fpr', 'balanced_acc', 'ap')]
        lines.append(f'|{row["event"]}|{METHODS[row["method"]]}|' + '|'.join(values) + '|')
    lines += ['', '## 对原结论的修正', '',
        '能登：静态适配的 Brier、ROC-AUC、ACC、Precision 和 AP 较好，但固定0.5阈值下的F1与Recall较差。收益均值路由的Recall约92.2%，静态适配约26.8%；相应FPR约60.6%和3.7%。这反映明显的漏报/误报取舍，不能笼统宣布某一种方法的滑坡预测质量全面更好。',
        '凯库拉：本轮静态适配在上述主要指标上均优于收益路由，但仍是既有开发区、三次少标签抽样的结果。',
        '固定0.5阈值并不保证每种方法达到最佳F1。若要选择F1或固定误报率对应的阈值，应只在训练/内部空间交叉验证中选择，再冻结用于独立空间评价，不能用评价标签搜最优阈值。',
        '此处样本正类比例能登约42.65%、凯库拉约59.32%，来自现有样本构造与验证区域，不能解释为现实区域滑坡发生率；跨区域ACC/AP/Brier也须结合样本构成解释。',
        '', '评价应同时报告AUC/AP、F1/Precision/Recall/ACC/Balanced ACC/FPR、Brier，以及标签预算和实际计算成本。训练收益估计器的损失与最终报告指标承担不同作用。']
    (out / 'classification_metrics_500.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[:18]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/computation_gain_20260921')
    args = parser.parse_args()
    run(ROOT / args.output)
