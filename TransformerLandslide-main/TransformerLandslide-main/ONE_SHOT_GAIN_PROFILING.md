# 一次性共享成本代表性收益获取

本轮主方法为 **One-shot Cost-aware Representative Gain Profiling**。收益获取从迭代式bootstrap/规划改为一次专家查询；原均值收益部署路径保持原样。先前的iterative active只作为冻结对照和耗时复测对象，不调参。历史损害/结构化路由不参与。

## 冻结合同

复用原学生、专家、反演代理、25维cheap features、4折完整10 km空间块和1 km缓冲。不重新训练基模型，不打开最终保留区。部署仍为64棵ExtraTrees、深度6、叶节点12、种子420，以及原`mean_gain_plan`的0.01收益门槛和共享启动成本规则。全量监督必须逐点复现历史预测和调用名单。

选择器接口只有`features, groups, blocks, cost, budget, seed, method, settings`。它不接受标签、gain、专家预测或oracle；完整Q和分层/排序日志落盘后，才构建oracle并读取一次选中行的gain。gain仍为`(y-pS)^2-(y-pE)^2`。NPZ底层可能解压整个成员，但未查询答案不会进入选样逻辑。

## 廉价覆盖近似

1. 只用当前合法训练池的25维廉价表示，各列按中位数/IQR缩放；IQR为0时尺度取1，裁剪到[-4,4]。
2. 用固定种子420生成6个单位长度高斯投影向量；每个投影按池内中位数二分，形成最多64个表示单元。投影与缩放只用于选样，不进入最终收益森林或部署路径。
3. 学生概率按0.2/0.4/0.6/0.8分成5层，OOD使用现有`student_reference_abs_z_mean`的池内三分位分成3层。这是路由相关廉价状态的覆盖，**不能称作已识别真实gain=0.01边界**。
4. 覆盖单元h为`(波形组, 表示单元, 概率/OOD层, 10 km空间块)`。不同原始点在单元内均匀随机排序，种子42/43/44控制样本身份和并列次序。

这不是完整k-center或连续facility-location求解器。用固定投影替代昂贵聚类/距离矩阵，是为了控制构建耗时；覆盖近似能否保留预测质量由实验检验。

## 离散覆盖目标与共享费用

设单元总容量为n_h，查询数为q_h，N为训练池行数，固定`tau_h=sqrt(n_h)`：

```
F(Q) = sum_h (n_h/N) * (1 - exp(-q_h/tau_h))
C(Q) = sum_{activated groups g} F_g + c * |Q|
maximize F(Q) subject to C(Q) <= B
```

这里费用F_g与覆盖函数F不是同一个量。费用沿用原CPU毫秒标定，包括每个新组的一次编码费和每行预测费；没有warm-start标签或免费预激活波形。

单元内第j个位置(j从0开始)的覆盖增量为：

```
(n_h/N) * (1-exp(-1/tau_h)) * exp(-j/tau_h)
```

当前各折只有3–4个波形组。枚举每个可支付的组组合，先为每个声明激活组分配其最大首个边际值，再按剩余边际值降序分配剩余行预算。组内递减增量保证选择形成前缀。比较全部组合的覆盖值，平局选费用更低的组合。代码允许最多12组，超过时明确拒绝而不暗中切换算法。

对该固定的离散分层覆盖目标和当前常数逐行费，组枚举＋递减增量分配通过小规模穷举最优性测试。**这不是对最终Brier/AUC或连续特征覆盖的最优保证。** 平方根代表数和6位投影在读新实验结果之前固定，不按外层分数选择。

## 对照与预算

|方法|定义|
|---|---|
|One-shot random|全训练池均匀随机顺序，按真实费用筛选可支付行，完整Q一次查询|
|One-shot spatial random|空间块随机轮转顺序，按真实费用筛选，完整Q一次查询|
|Representation only|仅保留组和表示单元，检验额外状态/空间分层的作用|
|State + spatial|仅保留组、概率/OOD和空间块，检验表示覆盖的作用|
|No group optimization|完整覆盖单元，但只按全池边际值排序和逐点费用可行性选样，不枚举组组合|
|Representative + shared cost|完整表示/状态/空间覆盖及共享组枚举|
|Full profiling|全部合法训练点收益监督，公共100%端点|

预算为5/10/20/30/40/60/100%，均按当前合法训练池的全量共享费用归一化，预算间独立启动。首次激活通常已需约15%–17%，5/10%会标为不可行。100%只计算一个公共端点，不重复命名为多份独立实验。

另读取上一轮原Random和iterative active的冻结曲线，保持来源标识。旧Random存在128行Q0，新Random没有此限制；不可把两者说成完全相同的随机协议。当前One-shot三种子与旧实验相同，用于可追溯比较。

## 运行与核验

```powershell
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 -m unittest discover -s tests -p test_one_shot_gain.py
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_one_shot_gain.py --mode smoke
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_one_shot_gain.py --mode full --output results/one_shot_gain_20260921/full_run01
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 tools/verify_one_shot_gain.py --output results/one_shot_gain_20260921/full_run01
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/benchmark_one_shot_gain.py --output results/one_shot_gain_20260921/full_run01
```

新目录拒绝覆盖。保存原始配置/代码/来源哈希、cheap分层、优先级、候选组组合、预查询名单、被揭示gain、最终森林、预部署名单、逐点输出、全部对照和曲线。

核验器独立重算空间隔离、目标值、共享费用、覆盖函数、分类指标、部署均值规则；另重放一次性选择器检查查询身份。选择器重放与独立数学核验分开声明。最终森林重载，但不把这说成独立重训全部模型。

## 统计与时间口径

每查询种子拼接4折输出计算指标，再给3种子均值±样本SD(ddof=1)。分类阈值为p>0.5；Brier/AUC改善保留率不截断，完整路由未改善时不定义。保留原始AUC/AP/Brier/F1/ACC/Recall/Precision/FPR/Balanced ACC及调用率/成本。开发区已在前序研究中使用，本轮仍为探索性证据。

选择器计时包含缩放、投影、分层、排序和组枚举，没有把这些步骤免费缓存到另一次构建。森林训练单列。质量实验先用隐藏oracle仿真，不宣称历史全量专家成本被撤销。

真实组件基准覆盖种子42、20/30/40/60/100预算下的主方法、Random、Spatial random和Full：每条件1次预热＋3次独立冷缓存重复。每折取中位数再求和。旧iterative的30%/40%控制器在同一环境按原代码重跑，验证查询、收益预测和调用结果逐点相同，再实测专家/部署。只刷新耗时，不开发新iterative变体。

生命周期`构建+M×部署`取M=1/5/10/50/100；构建包括公共廉价输入准备、专家profiling、选择器和最终森林。它是四折各自构建/冷启动部署的合计工作量，不是单个最终模型的训练时间。既有学生/专家训练和文件/权重加载等共享或外部费用不纳入组件基准。没有新增部署模块不意味着调用名单和实际部署总时间完全不变。

本轮检验的是：轻量、专家答案不可见的代表性获取是否在30%–40%费用下保留质量并实质降低构建开销。不预设成功，也不以覆盖指标或选择器变快替代预测质量评价。
