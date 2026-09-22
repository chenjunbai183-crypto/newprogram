from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1]
ROOT = WORK / "TransformerLandslide-main/TransformerLandslide-main"
RUN = ROOT / "results/cross_event_aligned_20260915"
A = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
F = json.loads((OUT / "fusion_probe.json").read_text(encoding="utf-8"))
N, K = A["events"]["noto"], A["events"]["Kaikōura"]
S = A["source_optimization"]
names_table = pd.read_csv(ROOT / "results/cross_event_diagnostics_20260915/waveform_audit.csv",
                          usecols=["record_id", "station_id"])
NAMES = dict(zip(names_table.record_id, names_table.station_id))
for event in A["events"].values():
    for model in event["models"].values():
        for station in model["station_decomposition"]["stations"]:
            station["name"] = NAMES[station["record_id"]]


def link(label, path):
    return f"[{label}](<{Path(path).as_posix()}>)"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                       "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 3, figsize=(15.3, 4.7), constrained_layout=True)
colors = {"noto": "#BD4C36", "Kaikōura": "#287D8E"}
labels = ["Overall", "Within station", "Between stations"]
for idx, event in enumerate(("noto", "Kaikōura")):
    d = A["events"][event]["models"]["assisted"]["station_decomposition"]
    values = [d["overall_auc"], d["within_auc"], d["between_auc"]]
    bars = axes[0].bar(np.arange(3) + (idx - .5) * .34, values, width=.32,
                        label="Noto" if idx == 0 else "Kaikoura", color=colors[event])
    axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
axes[0].axhline(.5, color="#7B8287", ls="--", lw=1)
axes[0].set(xticks=np.arange(3), xticklabels=labels, ylim=(0, 1.03), ylabel="ROC-AUC",
            title="A  Assisted model: ranking decomposition")
axes[0].legend(frameon=False, loc="upper center", ncol=2, fontsize=9)

stations = N["models"]["assisted"]["station_decomposition"]["stations"]
for row in stations:
    name = row["name"].split(":")[-1]
    x, y = row["prevalence"] * 100, row["median_probability"]
    axes[1].scatter(x, y, s=25 + row["n"] / 90, color=colors["noto"], alpha=.8, edgecolor="white")
    shift = {"ISK001": (6, 1), "ISK002": (-1, 10), "ISK003": (-48, -15),
             "ISK006": (6, -16), "ISK007": (5, 7), "ISK008": (6, -6), "ISK015": (6, 6)}[name]
    axes[1].annotate(name, (x, y), xytext=shift, textcoords="offset points", fontsize=9)
axes[1].set(yscale="log", xlim=(-2, 82), ylim=(.0004, .04),
            xlabel="Observed positive fraction (%)", ylabel="Median predicted probability",
            title="B  Noto: station scores are misaligned")
axes[1].grid(axis="y", which="major", alpha=.2)

crossed = [next(r for r in F["results"] if r["event"] == e and r["model"] == "assisted")
           for e in ("noto", "Kaikōura")]
bottom = np.zeros(2)
for key, label, color in [("waveform_main_effect_fraction", "Waveform", "#BD4C36"),
                          ("static_main_effect_fraction", "Static", "#287D8E"),
                          ("interaction_fraction", "Interaction", "#A2ACB5")]:
    values = np.array([r[key] for r in crossed]) * 100
    bars = axes[2].bar([0, 1], values, bottom=bottom, width=.58, color=color, label=label)
    for b, value, base in zip(bars, values, bottom):
        if value >= 7:
            axes[2].text(b.get_x() + b.get_width()/2, base + value/2, f"{value:.1f}%",
                         ha="center", va="center", color="white", fontsize=10)
    bottom += values
axes[2].set(xticks=[0, 1], xticklabels=["Noto", "Kaikoura"], ylim=(0, 116), yticks=np.arange(0, 101, 20),
            ylabel="Variance in crossed latent logits (%)",
            title="C  Frozen fusion: controlled sensitivity")
axes[2].legend(frameon=False, loc="upper center", ncol=3, fontsize=8)
fig.suptitle("Current aligned development data | assisted Transformer | no retraining", fontsize=13)
fig.savefig(OUT / "diagnostic_evidence.png", dpi=240, facecolor="white")
fig.savefig(OUT / "diagnostic_evidence.svg", facecolor="white")
plt.close(fig)

metric_rows = []
for event, label in [(N, "能登"), (K, "新西兰")]:
    m = event["models"]["assisted"]
    metric_rows.append([label, f"{event['n']:,}", f"{event['positive_fraction']:.2%}",
                       f"{m['auc_probability']:.4f}", f"{m['ap']:.4f}",
                       f"{m['probability_quantiles']['0']:.6f}–{m['probability_quantiles']['1']:.6f}",
                       f"{m['f1']:.4f}"])
pair_rows = []
for event, label in [(N, "能登"), (K, "新西兰")]:
    for key, name in [("baseline", "原始"), ("assisted", "辅助")]:
        d = event["models"][key]["station_decomposition"]
        pair_rows.append([label, name, f"{d['overall_auc']:.4f}", f"{d['within_auc']:.4f}",
                          f"{d['between_auc']:.4f}", f"{d['within_pair_fraction']:.2%}"])
parameter_rows = []
for data, label in [(S, "Nepal 优化训练区"), (N["inverse"], "能登开发区"), (K["inverse"], "新西兰开发区")]:
    p = data["parameter_stats"]
    parameter_rows.append([label, f"{p['n']:,}", f"{p['phi_at_0_5_fraction']:.2%}",
                           f"{p['cohesion_zero_fraction']:.2%}", f"{p['both_at_floor_fraction']:.2%}"])
station_rows = []
for r in sorted(stations, key=lambda r: r["prevalence"], reverse=True):
    station_rows.append([r["name"], f"{r['n']:,}", f"{r['prevalence']:.2%}",
                         f"{r['median_probability']:.6f}", f"{r['auc']:.4f}"])
shift_rows = []
for feature in ("Prc_m", "PGA_Usgs", "Bdod_m", "NDVI_m"):
    nr = next(r for r in N["standardized_inputs"] if r["feature"] == feature)
    kr = next(r for r in K["standardized_inputs"] if r["feature"] == feature)
    shift_rows.append([feature, f"{nr['median_source_z']:+.2f}", f"{nr['abs_z_over_5_fraction']:.2%}",
                       f"{kr['median_source_z']:+.2f}", f"{kr['abs_z_over_5_fraction']:.2%}"])
probe_rows = []
for r in F["results"]:
    probe_rows.append([r["event"], r["model"], f"{r['waveform_main_effect_fraction']:.2%}",
                      f"{r['static_main_effect_fraction']:.2%}", f"{r['interaction_fraction']:.2%}",
                      f"{r['waveform_mean_logit_span']:.3f}"])

report = f"""**能登跨事件泛化异常：基于现有预测、冻结网络和当前数据版本的诊断与方案**

日期：2026-09-19。分析对象是用户表格对应的 `qgis-static-aligned-20260915` 版本。结论是：**能登同时存在输出概率整体偏低、台站组间排序错位、物理参数输出塌缩；冻结融合网络对波形组的依赖过强，为组间错位提供了直接的模型机制证据。仅调整阈值不能解决整体排序问题。**

本次复算四行原始指标、组内/组间 AUC，重建冻结 PINN 输出，检查静态分支冻结 BatchNorm 激活，并进行冻结融合网络内部敏感性分析。没有训练、改数据、增加样本、重划目标区域或使用目标最终保留区。下面将实测现象、机制证据与待验证方案分开陈述。

**首先，F1 为零的直接原因已经确认，但它不能解释能登全部异常。**

{table(['辅助模型', '样本数', '正类率', 'AUC', 'AP', '概率最小值–最大值', 'F1，阈值0.5'], metric_rows)}

两个辅助模型的全部概率都小于 0.5，因此 F1/召回率为零完全符合代码 `p > 0.5`，不是缺失预测或指标计算失败。新西兰 AUC=0.7302 说明排序仍有用；能登 AUC=0.4003 则还存在排序错误。能登正类率37.13%，常数预测的 AP 参照为0.3713，辅助模型 AP=0.3758仅略高于该参照；这不是严重稀有正类问题可以单独解释的现象。

概率和 logit 复算 AUC 一致到约1e-8以内，排除了 sigmoid 数值压缩导致本次 AUC 从正常值变成0.4的解释。开发区 ID、行号、标签与当前数组一致；这支持排除所检查范围内的行序错配与评价计算错误，但不等于重新验证了原始地质标签的真实性。

已有9月19日阈值实验将能登阈值降到0.000215558975469321，得到F1=0.541623、Recall=0.999664。但它将99.9302%样本判为正，FPR=99.9088%，Balanced accuracy=0.500288。全部判正本来就有F1={N['all_positive_f1']:.6f}，二者仅差约0.000094。因而该结果是几乎全部报滑坡，不能解释为模型恢复泛化。这个阈值还是在同一开发区拟合并评分，不能作为独立测试成绩。新西兰同口径调优F1=0.6121、Balanced accuracy=0.6693，相对全部判正F1=0.5304有实际改进，两个事件的症状不同。

改变阈值不改变排序；加全局偏置或正斜率的仿射校准也不能修复 AUC。特别是单独温度缩放 `sigmoid(z/T), T>0` 不能改变 logit 的正负号，在这些全部负 logit 上继续用0.5阈值仍然全负。[scikit-learn阈值说明](https://scikit-learn.org/stable/modules/classification_threshold.html)与[校准说明](https://scikit-learn.org/stable/modules/calibration.html)支持排序和决策点的区别。

**能登最关键的排序异常发生在台站组之间。**

{table(['事件', '模型', '整体AUC', '同台站AUC', '跨台站AUC', '同台站样本对占比'], pair_rows)}

这里的“同台站AUC”按照每组正负样本对数加权，不是简单宏平均。整体AUC的精确分解为：

`AUC = 同台站样本对占比 × 同台站AUC + 跨台站样本对占比 × 跨台站AUC`。

能登辅助模型为 `0.207557 × 0.747043 + 0.792443 × 0.309470 = 0.400292`。约79.24%的正负样本对跨台站比较；这部分严重错位，压低了总体AUC。其七个台站内部AUC均大于0.5，范围约0.579–0.784，因此也不支持直接将整个模型输出取反。新西兰则组内0.6779、组间0.7752，两部分都朝正确方向排序。

{table(['能登台站', '样本数', '正类率', '辅助概率中位数', '组内AUC'], station_rows)}

最明显的是ISK003：正类率70.23%，分数中位数却只有0.000711；ISK007正类率4.01%，中位数反而为0.017062，约高24倍。前者组内AUC仍达0.7513。这是“组内有辨别力，组间基准分数不一致”的具体实例，类似辛普森反转，而非所有位置都失去有效信息。组内外表现是预测机制诊断，不能单独证明某种地质因素的因果关系。

**冻结融合网络的波形依赖，能够解释为什么能登的台站偏移如此强。**

实际网络在 `[B,6513,3]` 上完成注意力后，`legacy_features` 沿三个分量求平均，留下6513个时间位置特征，再与512维静态表示拼接进入MLP。它并未沿时间形成紧凑表示。固定时间位置的大向量使模型有条件学习源事件波形形状和窗口位置的特征；维数本身不能证明支配作用，因此本次另外做了控制检查。

检查中冻结全部权重、BN、静态编码和物理参数，将每个既有静态表示分别与全部既有台站波形表示组合。每个静态样本和波形组等权，通过完整融合MLP计算logit，再对这个交叉表做波形主效应、静态主效应和交互项的方差分解。实际配对输出与原保存logit在2e-5容差内一致。

{table(['事件', '模型', '波形主效应', '静态主效应', '交互项', '不同波形平均logit跨度'], probe_rows)}

能登辅助模型的波形主效应为91.54%，原始模型为93.88%；新西兰辅助模型只有15.35%。这是在保持同一组静态表示时得到的模型内部依赖证据，比仅观察台站标签比例相关性更直接。**这些比例只适用于上述人工交叉的潜在表示表，不能解释为真实滑坡成因占比，不能当作原样本方差贡献，也不是修复后成绩。** 当前真实配对中，能登辅助logit的台站组均值解释了92.51%的样本方差，这一描述性结果与控制检查方向一致。

**参数辅助分支已出现真实的输出塌缩，并非学出了能登所有位置都相同的真实土体参数。**

{table(['范围', '样本数', 'φ恰为0.5 rad', 'c/t恰为0', '两个参数同时落在下界'], parameter_rows)}

代码先对参数头输出做ReLU，再对摩擦角做sigmoid，实质为 `φ = sigmoid(ReLU(a))`、`c/t = ReLU(b)`。因此φ被限制到约[0.5,1) rad；只要原始输出a≤0，φ就精确等于0.5 rad（28.65°），梯度也被前面的ReLU切断。能登原始摩擦角头的中位数为−57.65、最大值仍为−42.56，所以全体都落在这段平坦区；c/t原始头98.02%为非正值。这是直接重跑当前输入与冻结PINN确认的，不是从旧版本诊断推测。

新西兰同样有φ全常数、c/t大量为零，但其辅助分类AUC仍达0.7302。因此，参数塌缩是共性问题，不能独自解释两个事件为何差异如此大，也不能由新西兰较高AUC反证参数迁移成功。辅助模型的静态编码器与融合权重也重新训练过，性能差别不等于两个反演参数的独立因果增益。反演使用的是源标签与物理关系形成的约束，不是实测φ、c/t监督，参数的物理准确性本来就需要与分类效果分开解释。

**冻结归一化下的外推非常强，提供了参数塌缩和静态编码异常的上游机制线索。**

下表用PINN保存的Nepal训练均值/标准差计算标准化坐标，未对目标域重新拟合或覆盖任何数组；PINN预处理拟合范围为25,063个源样本。

{table(['特征', '能登标准化中位数', '能登绝对值>5比例', '新西兰标准化中位数', '新西兰绝对值>5比例'], shift_rows)}

例如能登Prc_m中位数处于源均值之上约202.51个源标准差。该数字表明冻结模型处在极强外推区间；它本身不能区分自然环境差异与历史定义差异，也不是要求修改目标数据的依据。

当前Transformer的bundle入口直接读取12项原始静态值，配置中的legacy `normalize=true`并未在该入口执行；PINN则实际使用源标准化。静态编码器有8个冻结BatchNorm层。辅助模型最后一层BN在仿射变换之前，标准化激活的平均绝对值由源优化区0.832升到能登15.326；绝对值>5的元素比例由0.142%升到82.648%。新西兰相应为4.359和36.029%。这是明确的内部激活偏移，但不能据此断言换一个归一化层就一定恢复性能。[LayerNorm官方说明](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)指出它在训练与评价时都使用当前输入统计，适合成为对照候选。

**在保持现有数据不变的前提下，优先改模型融合和参数网络，再考虑决策校准。**

以下均为待检验方案，不是本次已获得的新成绩。建议逐项加入，避免一次更换全部结构后无法归因。

{table(['优先级', '建议修改', '针对的问题', '验证重点'], [
['1', '用紧凑波形编码＋受控晚期融合；保留静态主预测路径，波形作为带门控的残差', '波形组基准分数支配跨组排序', '同一开发区整体/组间AUC、AP是否提高，组内能力是否保留'],
['2', '在模型内部加入源训练集拟合的稳健尺度处理；静态/反演隐藏层做BN与LayerNorm对照', '源外推与冻结BN激活偏移', '源验证不过度退化，目标激活偏移和输出负偏是否减轻'],
['3', '重训反演头：去掉sigmoid前的ReLU，用有物理范围的平滑映射；c/t用平滑非负映射', '参数头平坦区、参数几乎全常数', '边界占比、有效动态范围、参数敏感性与分类增益同时检查'],
['4', '源训练区内部按空间块检验，加入适度组鲁棒损失或表征层分支dropout', '源事件相关特征过拟合、组间分数不稳', '源空间验证和多个种子一致改善；目标区样本与评价口径固定'],
['5', '排序恢复后再选择偏置/阈值；评价同时约束误报率与召回率', '固定0.5造成漏报，单独F1容易奖励全判正', '报告AUC/AP/F1/Recall/Precision/FPR/BA与全判正参照']
])}

紧凑波形编码可以先将三分量映射到64或128维，再用时间卷积、patch编码或注意力池化得到固定长度表示；不建议直接把现有 `pooling` 改为 `time` 就结束，因为当前通道宽度只有3，会把波形压得过小。对波形表征和静态表征分别归一化并投影到可比的维度，再学习有限幅度的融合门控。可在模型的表示层使用分支dropout；这是训练正则化，不是删除数据或构造新标签。若对波形逐记录规范化，应通过独立强度特征保留地震振幅信息，避免连有用物理量一起去掉。

参数头可考虑 `φ=φ_min+(φ_max−φ_min)·sigmoid(a)`、`c/t=softplus(b)`，边界依据物理假设预先设置，不能按能登测试表现选择。平滑映射也可能饱和，因此需与内部归一化、激活控制一起检验。改变参数头后必须重新训练PINN、重新生成源参数并重训辅助分类器及其参数标准化，不能把新公式直接塞进旧checkpoint就声称解决。平滑输出也不自动保证φ、c/t的可识别性。

推荐新的融合表达为 `z = z_static + g_wave·r_wave + g_phys·r_phys`。两条辅助路径有独立门控和适度正则，避免外推不可信的参数强制改变静态表征；门控和任何外推判据只用允许的训练/验证数据确定。当前代码把12静态变量和两个参数直接混入同一个StaticTower，不能对其“物理分支”单独关闭后仍声称保持原表示。要做可靠的分支消融，应建立匹配训练预算的新模型对照。

严格零样本跨事件泛化时，以上模型、超参数、阈值均在源训练/源验证区确定，能登和新西兰只用于预先固定的诊断和最终评价。源事件内AUC约0.95来自原样本划分，并不保证跨事件有效。开发区已经被查看，不能再把在它上面反复选择出来的方案描述成完全未知目标；保留最终目标区域作一次性确认。同一训练设置可做3个种子配对比较，误差条应区分种子变化与空间不确定性，不把数万个相邻格网当作独立重复实验。

**如果允许使用已经拥有的目标开发区标签，轻量适配已有实际证据，并不需要新增数据。**

项目9月15日已保存以下结果；它们在能登11,890个内部空间验证样本上评价，不能直接与40,132行整个开发区数字相减。

{table(['能登方法', '每次适配使用的既有标签', '同内部验证区AUC', 'F1'], [
['冻结原始模型', '0', '0.6064', '0.0161'],
['冻结辅助模型', '0', '0.3621', '0.0000'],
['原始融合特征＋重新拟合线性头', '500', '0.7180 ± 0.0135', '0.6555 ± 0.0189'],
['辅助融合特征＋重新拟合线性头', '500', '0.7063 ± 0.0178', '0.6133 ± 0.0381'],
['12静态变量逻辑回归', '500', '0.7697 ± 0.0030', '0.4189 ± 0.0320']
])}

这是3次目标训练样本抽样的均值±样本标准差，ddof=1，共用一个验证区，不是3折交叉验证。每次500个训练标签之外，还用了11,890个评价标签；三次500样本抽样的标签并集为1,475个。静态小模型AUC最高但固定0.5时Recall=0.2741，说明校准也需处理。上述证据支持“现有信息并非完全不能用，原决策头与融合存在可修复空间”，但这些结果属于有监督目标适配，不能包装为纯Nepal训练的零样本泛化。当前请求未启动任何新的适配训练。

对于严格源域训练，建议先做三个匹配实验：原模型复现、紧凑门控融合、在门控融合上加入稳健归一化与平滑参数头。静态主模型作为参照，用相同源训练标签及固定目标样本评价。在排序得到改善后再独立处理阈值。若允许既有目标开发标签参与，先复用冻结特征训练线性头，是已有证据最强、计算量最低的路线。

**复算与证据文件。**

- {link('本次机器可读审计', OUT / 'audit.json')}：四行指标、当前参数边界占比、源标准化坐标、BN激活、逐台站及每对台站AUC、输入文件SHA-256。
- {link('冻结融合机制检查', OUT / 'fusion_probe.json')}：人工交叉表示的完整设定、实际配对重建误差、方差分解。
- {link('复算脚本', OUT / 'audit_existing.py')}；{link('融合检查脚本', OUT / 'probe_fusion.py')}；{link('本报告生成脚本', OUT / 'build_report.py')}。
- {link('用户表格对应实验', RUN / '实验报告.md')}；{link('已有阈值实验', ROOT / 'results/assisted_threshold_tuning_20260919/实验报告.md')}；{link('已有轻量适配', ROOT / 'results/target_adaptation_aligned_20260915/实验报告.md')}。
- 实现定位：{link('参数输出头', WORK / 'MLP-PINN/mlp_pinn/model.py')}；{link('原始融合网络', ROOT / 'src/transformermodel.py')}；{link('辅助参数融合', ROOT / 'src/parameter_features.py')}；{link('静态BatchNorm', ROOT / 'src/common.py')}；{link('实际数据入口', ROOT / 'src/dataset_bundle.py')}。

本次所访问并列入审计的模型、静态特征、标签、预测和缓存文件哈希前后保持一致；没有完整重哈希原始大波形，也不把旧版本的数据定义和旧参数边界比例当作当前版本事实。台站名称仅从旧审计提取不变的记录ID映射，本次所有数值统计均来自当前版本输出。现有适配表引用已保存实验，没有在本次重训或重新宣布其最终区性能。

![本次诊断图]({(OUT / 'diagnostic_evidence.png').as_posix()})
"""
(OUT / "能登泛化异常分析与解决方案.md").write_text(report, encoding="utf-8")
print(str(OUT / "能登泛化异常分析与解决方案.md"))
