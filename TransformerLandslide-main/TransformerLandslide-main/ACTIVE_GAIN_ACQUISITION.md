# 共享成本感知的主动收益获取

本轮主线改为 **Decision-Focused Active Gain Acquisition**。损害路由、结构化路由与调用后仲裁停止作为新增实验方向，历史代码和结果保留追溯。部署继续使用 `src/parameter_gain.py::mean_gain_plan`，该文件没有修改。

## 固定边界

- 复用原12静态变量＋2反演参数LN学生、波形专家及其冻结预测，不更新基模型。
- 25维廉价特征、Brier真实损失差 `g=(y-pS)^2-(y-pE)^2`、64棵树/深度6/叶节点12/种子420均保持原规格。
- 最终规划仍要求收益大于0.01，且组内盈余覆盖一次波形编码费用；调用后直接采用专家概率。
- 完整监督重拟合必须逐元素复现历史收益预测及调用名单。100%为参照，不主张它是不可超越的数学上界。
- 原两地4折、10 km块、1 km缓冲复用。所有查询均来自合法外层训练池；外层评价标签和专家输出不参与选样。原最终保留区不打开。

## 成本、可行性和初始观测

`C(Q)=sum(F[g] for g activated)+len(Q)*c`，费用沿用原CPU标定毫秒，不用点数占比冒充成本比例。编码缓存在单次获取轨迹内持久存在，每条新轨迹冷启动。

预算为5%、10%、20%、30%、40%、60%、100%，分母是当前合法训练池的完整专家费用。真实数据只有3–4个组出现在这些训练池，首次激活需要约14.8%–17.1%，因此5%和10%不可行；此时不训练收益模型，保存学生输出仅作明确标记的退化端点，保留率置空。

每个预算独立构建，不强制嵌套预算轨迹，以避免较小预算提前耗尽后阻止较大预算支付新组固定费。每种子、预算的六个方法使用完全相同的Q0：从可支付组按行数加权随机选一组，再按空间块轮转随机选最多128行；全部费用计入预算。种子固定42/43/44。

这是减少专家计算的实验，不研究地面真值标签的主动采集；合法池的y视为已存在，但算法只从oracle取得选中行的g。现有配对专家预测用作隐藏oracle，因此本轮不能声称历史昂贵计算已经被节省。

## 主动循环

1. 在当前Q上进行8次bootstrap，每次拟合16棵小型ExtraTrees；其余树参数沿用原森林。它们只用于构建期。
2. 对完整合法训练池的廉价特征预测，每个成员的结果送入**原完整均值规划器**；不以单点阈值替代共享组决策。规划上下文为当前训练池，不访问外层评价批次；两者规模差异是该近似的边界。
3. `q=mean(member_call)`，`U=4*q*(1-q)`。
4. 每组按U排序，枚举本轮可行前缀，比较 `sum(U)/(new_group_setup+row_cost*prefix_size)`。每次取最高密度组包，更新已激活组、剩余预算和空间配额。所有w_i固定1；这是贪心启发式，无全局最优保证。
5. 每轮最多1024行，同一10 km块最多256行。分数并列使用固定种子的随机次序。如果所有未查询行的U为0，预先规定回退到等信息量的共享成本/空间获取，日志单列回退次数。
6. 查询名单先落盘，oracle验证合法训练位置、重复查询和累计预算后，仅返回选中行的g。未使用损害标签或事后仲裁。
7. 预算结束后只拟合一个原规格64棵森林，部署不保留bootstrap成员。

原NPZ可能在底层解压整个标签或概率成员；本实现保证选样逻辑接口的隔离，不声称磁盘物理逐行隔离。

## 唯一一组对照

|方法|获取规则|
|---|---|
|Random|共用Q0之后，未查询行随机排序，跳过当前付不起的行|
|Spatial random|空间块随机轮转，每轮同块最多256行|
|Gain uncertainty|bootstrap预测标准差排序|
|Near threshold|bootstrap均值距0.01越近越优先|
|Uncertainty / cost|标准差除以动态单点增量费用，每选一行更新组缓存状态|
|Decision + shared cost + spatial|原规划器调用不稳定性、组包密度、空间配额|
|Full profiling|全部合法训练行监督；原完整均值路由|

五个非随机/随机基线都遵守真实预算可行性，但只有指定的方法按成本密度选样。所有非随机方法使用相同8×16森林估计，最终部署模型相同。100%只计算公共Full端点，不把相同训练集重复命名为六份独立成绩。

## 评价和成本口径

每个种子拼接4折输出计算AUC/AP/Brier/F1/ACC/Precision/Recall/FPR/Balanced ACC，再给3种子均值±样本SD(ddof=1)，不能称作三折或事件置信区间。原始指标、Brier改善保留率、AUC增益保留率均保存。保留率分母非正时不定义，不截断大于1或小于0的数值。

质量曲线只使用预先给定的预算。外层分数不回流参数或预算选择。这仍是此前已经用于研究的开发区证据，不能当作全新事件外部验证。

构建成本分为专家profiling、bootstrap训练、池内预测、重复决策规划、获取选择、最终森林训练。模拟专家费用与实测控制器时间单列。另按预先配置的种子42、预算20/30/40/60/100、Random/Spatial random/主动方案/Full，通过真实冻结专家测profiling与部署：每条件1次预热＋3次冷缓存重复。M=1/5/10/50/100报告构建＋M次部署，不宣称只有更少专家答案就一定总时间更快。

计时按整套四折独立构建及冷启动部署求和，并清楚标注；不是一个最终模型的一次训练时间。实时公共路径重算并核验，再复用历史冻结导出值以保持基线逐点一致；是组件基准，不是未知地图端到端测试。

## 运行

在当前Transformer工程根目录：

```powershell
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 -m unittest discover -s tests -p test_active_gain.py
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_active_gain.py --mode smoke
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_active_gain.py --mode full --output results/active_gain_20260921/full_run01
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 tools/verify_active_gain.py --output results/active_gain_20260921/full_run01
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/benchmark_active_gain.py --output results/active_gain_20260921/full_run01
```

新运行拒绝覆盖已有目录。保存配置、来源/代码哈希、查询顺序、被揭示的gain、每轮成员预测/调用分歧、最终森林、预调用名单、逐行输出、成本和独立核验记录。测试覆盖冷启动费用、组包的成本摊薄、预算、空间配额、隐藏答案、oracle拒绝非法查询；核验器独立复算共享决策和费用、收益目标、空间边界及预测指标，并重载最终森林。

## 贡献边界

[Probabilistic Learning to Defer（ICLR 2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/78df0f831fbe5854349dbdfccde7ee5d-Abstract-Conference.html)已处理缺失专家注释和工作量分配；[Batch Multi-Fidelity Active Learning with Budget Constraints（NeurIPS 2022）](https://proceedings.neurips.cc/paper_files/paper/2022/file/06ea400b9b7cfce6428ec27a371632eb-Paper-Conference.pdf)已研究预算与相关查询的联合获取；[DA-KD（ICML 2025）](https://proceedings.mlr.press/v267/he25c.html)研究按难度选择蒸馏监督。

本实验的具体对象是为**路由价值函数**获取专家相对学生的收益监督，并使用真实调用计划的不稳定性、共享波形固定费与空间配额。普通主动学习、成本敏感获取、选择性教师调用都不是这里的新颖性主张。本次不提出全球首次，也不预设主动方法一定优于随机或总成本一定下降。
