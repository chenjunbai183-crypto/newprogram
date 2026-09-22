"""Assemble the full gain-routing evidence, including matched-budget controls."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_bundle import sha256_file
from src.cross_event import write_json


def summarize(out):
    out=Path(out).resolve()
    main=pd.read_csv(out/'metrics.csv')
    controls=pd.read_csv(out/'matched_controls_shared/metrics.csv')
    chosen=main[(main.draw_budget==500)&(main.budget_fraction==.25)]
    selected=controls[(controls.label_budget==500)&((controls.budget_fraction==.25)|
                     controls.method.eq('static_target_logistic'))]
    all_rows=pd.concat([chosen,selected])
    methods=['entropy','gain_mean','gain_guarded','predicted_student_loss','student_loss_shared','static_target_logistic']
    names={'entropy':'学生熵路由','gain_mean':'收益均值路由','gain_guarded':'保守收益路由',
           'predicted_student_loss':'学生误差路由（逐行排名）','student_loss_shared':'学生误差路由（相同规划器）',
           'static_target_logistic':'目标域静态逻辑回归'}
    lines=['# 实施结果与判断','',
        '**已实现并验证“预测追加计算实际改善”的完整流程；当前结果尚不支持把它作为最优部署方法。**',
        '真实损失差监督、4 组空间交叉拟合/1 km 缓冲、少标签事件适配、共享波形成本和先规划后调用均已落地。',
        '主实验包含 364 条政策/参照指标，另以 144 条补充对照检查标签预算和共享成本规划的影响。',
        '', '## 500 标签与 25% 专家成本上限', '',
        'Brier 越低越好。数值为三次标签抽样均值±样本SD（ddof=1），不是空间折间SD或最终测试成绩。',
        '熵路由使用 0 个目标标签；其他表中方法每次使用相同 500 个标签。静态逻辑回归不调用专家。',
        '', '|方法|能登 Brier|凯库拉 Brier|','|---|---:|---:|']
    for method in methods:
        values=[]
        for event in ['noto','Kaikōura']:
            group=all_rows[(all_rows.event==event)&(all_rows.method==method)]
            values.append(f'{group.brier.mean():.6f}±{group.brier.std(ddof=1):.6f}')
        lines.append(f'|{names[method]}|{values[0]}|{values[1]}|')
    lines+=['', '## 实际执行和成本', '',
        '12 次主实验按需执行与离线回放逐样本一致；两次独立部署入口重新生成廉价特征和调用计划，不读取标签或预先计算的专家概率。',
        '默认 500 标签/种子42 的部署实际调用能登 2,387/11,890 个位置、凯库拉 1,858/17,374 个位置。共享编码分别调用 1 和 2 个波形组。',
        '25% 是额外专家计算的估计预算上限。收益回归、邻域构造、学生和输入读取也耗时；不得把这个比例写成“总体加速4倍”。实际计时见 deployment/*/execution.json。',
        '', '## 对方向 2 的判断', '',
        '按Brier评价，收益路由在当前两地开发区优于原始熵路由，静态适配的Brier又更低；这不能解释为分类质量全面更优。补充分类核验显示，能登静态适配的AUC/ACC较高，但固定0.5阈值下F1/Recall明显较低。学生误差对照也显示，直接监督收益没有跨两地稳定占优。',
        '保守校正并未稳定胜过收益均值，另一事件收益迁移也没有显示普遍优势。这些反例保留在全部结果中，不按成绩改选专家、种子、预算或阈值。',
        '下一步的关键应是先建立具有额外信息价值的专家和较强的廉价学生，再检验增益估计能否在相同标签/总计算成本下持续优于学生误差路由。仅写出收益阈值公式不构成创新。',
        '', '## 范围', '',
        '本版本以冻结 Nepal 学生/专家加 200/500 个目标域收益标签进行少标签适配；并非纯零目标标签泛化。另一个目标事件的先验模型所用标签单独计数。',
        '空间验证区已被此前实验查看，属于探索性开发结果。最终保留区未参与训练、特征抽取、预测或评分。',
        '当前跨位置影响是共享计算的边际成本和廉价邻域上下文。专家输出不传播至未调用位置；未来若增加传播，须重建包含受影响集合的动作级收益监督。',
        '', '## 文件', '',
        '- [主实验报告](报告.md)', '- [同标签、同规划器补充对照](matched_controls_shared/报告.md)',
        '- [完整分类指标与结论修正](classification_metrics_500.md)',
        '- [独立核对](verification.json)', '- [源码与运行方式](../../COMPUTATION_GAIN.md)',
        '', '![成本与 Brier 曲线](cost_brier.png)',
        '', '图使用 500 本地标签、三次抽样均值；误差带为样本SD。横轴为模型化的专家额外成本，不包括学生/路由开销。静态适配用相同500标签且专家成本为0。']
    (out/'实施结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    colors={'gain_mean':'#17658d','gain_guarded':'#12a6a0','entropy':'#d98c38','student_loss_shared':'#ad4761'}
    labels={'gain_mean':'Predicted gain','gain_guarded':'Guarded gain','entropy':'Student entropy',
            'student_loss_shared':'Predicted student loss (same planner)'}
    plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for ax,event,title in zip(axes,['noto','Kaikōura'],['Noto','Kaikōura']):
        for method in colors:
            frame=(controls[(controls.label_budget==500)&(controls.method==method)] if method=='student_loss_shared'
                   else main[(main.draw_budget==500)&(main.method==method)])
            frame=frame[frame.event==event]
            points=frame.groupby('budget_fraction')[['brier','cost_fraction']].agg(['mean','std'])
            x=points['cost_fraction']['mean'].to_numpy()*100
            y=points['brier']['mean'].to_numpy()
            sd=points['brier']['std'].to_numpy()
            order=np.argsort(x)
            ax.plot(x[order],y[order],'-o',markersize=4,color=colors[method],label=labels[method])
            ax.fill_between(x[order],(y-sd)[order],(y+sd)[order],color=colors[method],alpha=.1)
        static=controls[(controls.event==event)&(controls.method=='static_target_logistic')&(controls.label_budget==500)].brier.mean()
        ax.scatter([0],[static],marker='*',s=110,color='#222222',label='Target static logistic')
        ax.set(title=title,xlabel='Additional expert cost (% of full expert)',ylabel='Brier loss (lower is better)',xlim=(-3,103))
        ax.grid(alpha=.15)
    axes[1].legend(fontsize=8,loc='best')
    fig.savefig(out/'cost_brier.png',dpi=250)
    plt.close(fig)
    sources=[ROOT/'COMPUTATION_GAIN.md',ROOT/'params/computation_gain_20260921.json']
    sources += [ROOT/'src'/name for name in ('computation_gain.py','gain_expert.py','gain_router.py')]
    sources += [ROOT/'tools'/name for name in ('run_computation_gain.py','predict_computation_gain.py',
        'verify_computation_gain.py','check_gain_controls.py','summarize_computation_gain.py')]
    sources += [ROOT/'tests/test_computation_gain.py']
    write_json(out/'implementation_manifest.json',{'source_sha256':{str(p):sha256_file(p) for p in sources},
        'main_result_rows':len(main),'supplemental_same_planner_rows':len(controls)})
    models=[out/'student.npz',*sorted((out/'fits').rglob('*.joblib'))]
    write_json(out/'model_artifacts.json',{'sha256':{str(p.relative_to(out)):sha256_file(p) for p in models}})
    print('\n'.join(lines[:25]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/computation_gain_20260921')
    args=parser.parse_args()
    summarize(ROOT/args.output)
