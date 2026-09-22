# 面向区域排序的共享成本结构化路由

本方向已停止新增实验，保留本文及代码用于历史追溯。当前主线为[共享成本感知的主动收益获取](ACTIVE_GAIN_ACQUISITION.md)，原均值规划器保持不变。

下文记录此前 **Shared-Cost, Ranking-Aware Structured Routing（SCRR）** 实验。损害森林、损害预算和调用后仲裁同样退出新增流程；原均值收益路由在历史实验中作为保留对照和输入先验。

## 决策边界

冻结原12静态变量＋2反演参数的LN学生、含波形专家及反演代理。学生、专家和代理不接受本流程的梯度，也不重新训练波形模型。输出仍是 `p_final[i] = pE[i] if called[i] else pS[i]`。部署不预测新概率，不软融合，不调用后拒绝。

新模块只学习调用计划。在线接口是：

```python
router = StructuredRouter.load("router.pt")
mu = frozen_gain_forest.predict(batch.features)
plan = router.plan(batch, mu, cost)
sealed = seal_structured_plan("plan_before_expert.npz", batch, plan)
executed, probabilities = execute_hard_plan(batch, sealed, expert_callback)
```

`batch`复用已有无标签 `PreCallBatch`：sample IDs、25维廉价特征、学生概率、真实共享波形组和空间块。`plan`不接受标签或未调用的专家概率。保存并校验计划后，回调仅收到选中行；未调用的专家输出必须是NaN。

为复用已验证的数据身份、冻结模型和执行边界，新流程使用 `harm_data.py` / `harm_runtime.py` / `harm_routing.py` 内的通用加载器、数据类型及执行器；**不调用其中的损害分配、损害拟合或仲裁函数**。`harm_data.load_event`仅放宽为允许配置不含harm_model。

## 轻量策略

位置输入为25维廉价特征＋原森林预测的平均Brier收益。位置编码器为 `26→24→24`，SiLU激活。组内平均池化位置编码；额外使用10维组统计：log组大小、组占比、一次编码费占全专家费比例、学生概率的均值/标准差/10%/50%/90%分位数、均值收益先验的均值/标准差。区域统计为log区域大小及学生概率的上述5项统计，共6维。

组头为`40→16→1`，位置头为`64→16→1`，完整策略共2,978个可训练参数。两个头都在专家执行前计算；组ID只用于池化，既不作可训练嵌入，也不输入标签统计。组头输出q，位置头输出r。位置logit包含 `(mu−0.01)/0.05` 的原收益先验，网络学习其残差。

两层头硬执行：`called = (q[group] > tau_group) & (r > tau_row)`。只有实际选中至少一行的波形组才编码；采用已有共享缓存，每方法、每折、每计时重复单独冷启动。组激活但组内无人被选中，成本为0。

新增集合统计只使用当前完整部署批次。原25维特征沿用既有整张开发地图的无标签邻域上下文。两种上下文范围在训练/计时中明确区分，不读取最终保留区。

## 与硬选择一致的训练

训练时设 `U_g~Bernoulli(q_g)`、`V_i~Bernoulli(r_i)`、`A_i=U_g V_i`。给定廉价输入，U与V按策略相互独立，共组行通过同一个U相关联。用解析期望优化，不采样随机调用回报：

```
t_i = q[g_i] r_i
t_ij = q[g_i] r_i r_j                 （同组）
t_ij = t_i t_j                        （不同组）

Delta_ij = l11 - l10 - l01 + l00
E[l_ij] = l00 + t_i(l10-l00) + t_j(l01-l00) + t_ij Delta_ij
E[Brier] = mean((1-t_i)(y_i-pS_i)^2 + t_i(y_i-pE_i)^2)
E[C] = sum_g F_g q_g(1-product_{i in g}(1-r_i)) + sum_i c_i t_i
J = E[Brier] + beta E[Rank] + lambda E[C]/C_ref
```

`l_ab = softplus((p_j^b-p_i^a)/T)`，i为正类、j为负类。`C_ref`是该完整批次全部调用的实际共享成本代理；使用原剖析文件的毫秒单位，反演公共成本不重复计费。第一版采用 `kappa=0.01/row_ms`，`lambda=kappa*C_ref/N`，等价成本项为`kappa*E[C]/N`。配置`cost_multiplier`可预先改变偏好；不从外层成绩选择。

固定初始设置：beta=0.1、排序温度T=0.1、80轮、AdamW lr=0.003、weight_decay=0.0001、随机种子420。门控温度按预定80轮从1降到0.25。重拟合只跑选中轮数，但沿用同一80轮温度轨迹，避免改变所选离散化程度。

每轮对完整训练集合计算Brier和组成本，**不按行小批次拆共享组**。只抽取8,192个正负样本对；分别从组内/组间配对均匀有放回采样，各层权重是该层真实配对数量占比除以层样本数。因而训练估计量仍针对整张训练区域所有正负对的平均损失。不存在的层不采样，训练单类别直接报错。每个正负对的四种离线损失都来自同一冻结模型对。

这里从未优化 `(y-((1-t)pS+t pE))^2`。相同组的联合概率也不是`t_i*t_j`。解析性只消除给定配对的随机路由估计方差，正负对采样仍有方差；不保证全局最优、AUC/AP同时改善或真实毫秒上限。

## 空间训练与选择

1. 原外层4折、10 km完整空间块、1 km缓冲全部复用并核验身份。原基模型是在其空间留出区导出冻结预测，不是4折基模型OOF。只有路由器做外层空间交叉拟合。
2. 每个外层训练集合T内，取固定三折空间分割的第一折作内层验证，另设1 km缓冲。该划分只依赖空间坐标。
3. 内层验证的收益森林只在内层训练部分拟合。内层策略训练输入的收益先验，再在内层训练部分做3折空间交叉拟合，排除自身标签和缓冲。防止先用验证标签训练收益先验、再调策略的隐性泄漏。
4. 每10轮在固定32,768个内层正负配对上评价**确定性硬掩码**。扫描两个阈值各`[0.25,0.5,0.75]`，按硬Brier＋硬排序＋真实共享成本选择轮次与阈值。平局按成本、较早轮次和阈值顺序确定。验证对采样与路由训练随机种子分开固定。
5. 按选定轮次在整个T重拟合策略；其训练先验也是T内3折空间OOF。外层部署使用逐元素核验过的原始收益森林预测。保存router.pt、完整训练轨迹、内层选择值、所有嵌套划分。
6. 所有方法的调用计划、实际输出保存后，才打开外层评价标签。外层成绩不选择变体、不调beta/lambda/阈值。最终保留区不打开、不预测、不评分。

原压缩NPZ读取训练标签时，底层可能解压整个向量成员；只有明确T片段返回训练对象。此处保证逻辑接口边界，不声称磁盘逐行物理隔离。

## 必需对照

|方法|作用|
|---|---|
|student、full_expert|冻结端点|
|mean_route|原森林＋原共享成本分配器，要求与历史调用完全相同|
|structured|排序交互＋组/位置层次策略＋真实共享费用|
|independent_rank|位置独立门控，仍优化完整排序和真实共享费用；检验普通排序训练能解释多少收益|
|amortized_cost|保留策略与排序交互，仅训练成本改成 `(c_i+F_g/n_g)t_i`；实际执行按真实共享费计账|
|no_interaction|仅训练时删去Delta项；不再是完整排序期望，只用于归因|
|brier_only|完整共享策略及真实成本，beta=0；检验排序目标的作用|

所有变体的内层硬验证均使用真实共享费用和完整排序损失；brier_only验证也令beta=0。变体的比较只能支持各自删除因素的归因；不能把一次结果解释为广泛的因果或理论证明。

成功标准是成本相同或接近时，区域AUC/AP相对原均值路由改善，Brier变化可接受，并且共享结构相对消融有贡献。必须同时报告成本和指标，成本差异明显时仅报告权衡，不能宣称等成本改善。默认只有一个预先指定成本偏好；若需要曲线，应预先指定多组cost_multiplier，逐点报告，不能看外层成绩选择。

## 运行与产物

在实际工程目录执行：

```powershell
Set-Location -LiteralPath 'D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main'
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 -m unittest discover -s tests -p 'test_structured_routing.py'
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_structured_routing.py --mode smoke --execution-mode replay
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_structured_routing.py --mode full --execution-mode execute
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 tools/verify_structured_routing.py --output 'results/structured_routing_20260921/<本次目录>'
```

smoke仅运行两地第0折，保留该折完整区域及合法训练点；不是截短组的小样本成本模拟。full运行两地4折。每次创建全新目录，拒绝覆盖原始产物。

execute复用冻结检查点，CPU2线程、batch256、每方法1次预热＋3次独立冷缓存测量。计时包含反演、学生头、原廉价特征、收益森林、集合统计/网络/硬计划、按需专家。公共路径现场计算并核验浮点容差，随后用原冻结导出值保持旧基线完全一致；这是可执行的冻结产物组件基准，不是未知新地图的完整端到端测试。文件/权重加载、离线训练和预测准备、校验、落盘不计入组件耗时。编码/位置前向是专家时间的子项，不重复求和。replay仅回放选中专家概率，不给真实延迟或真实编码数。

输出`comparison.json`、`实验报告.md`、`manifest.json`、`verification.json`，每折保存路由模型、预调用计划、逐点硬输出、训练记录及嵌套空间划分。来源文件和代码记录SHA-256，结束再次核验源文件未改动。

单测穷举全部组/位置随机硬调用状态，独立核对期望Brier、排序、共享成本及梯度；另检查配对权重、硬选择、空调用、计划篡改、模型重载和置换一致性。结果核验器不导入新损失、训练器、分配器或评分器，独立复算AUC/AP/Brier、共享费用、空间缓冲、历史均值掩码及输出身份；只为重现计划加载新在线策略，不宣称独立重训所有神经网络。

## 相关工作与贡献边界

成对排序损失已有[RankNet（2005，微软研究原始资料）](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)基础；从最终决策质量训练也有[Decision-Focused Learning（ICML 2022）](https://proceedings.mlr.press/v162/mandi22a.html)研究。本方法的研究对象是冻结两臂选择中的配对交互和共享启动成本，不能把一般排序训练称作原创。

[Causal LLM Routing（NeurIPS 2025）](https://proceedings.neurips.cc/paper_files/paper/2025/hash/357774d53e5ee21c5f08ba779e3b5dd9-Abstract-Conference.html)侧重观察数据中的决策遗憾；这里已拥有配对输出，不引入因果识别主张。[Bounded-Abstention Pairwise Learning to Rank](https://arxiv.org/html/2505.23437v2)对比较拒绝；本系统始终为每个位置给出学生或专家分数。

用户给出的Robust Batch-Level Query Routing DOI（10.1145/3786335.3813134）本次打开返回403，未据此确认具体方法细节；正式相关工作表应另行核对原文。以上检索与实现均不证明“全球首次”。可主张的待验证贡献是：**针对共享昂贵观测，显式建模排序交互与共享激活费，并以解析随机硬路由期望训练轻量前置策略。**
