# 空间损害预算与调用后二阶段仲裁

> 2026-09-21：该方向按用户决定停止作为新增主线。保留本文与历史结果用于追溯；后续模块、实验与部署入口见 [共享成本结构化路由](STRUCTURED_ROUTING.md)。新流程不训练损害森林、不施加损害预算、不使用调用后仲裁，原均值收益路由继续保留。

本实现复用 `original_student_gain_20260921`，不修改历史代码、检查点、成本文件或结果。实际基线是每个目标事件充分训练的 **12静态变量＋2反演参数的LN学生**，不是早期500标签逻辑回归；专家是目标域训练分类部分、冻结Nepal波形编码器的配对LN模型。25维收益特征包含原学生的两个反演参数。两地原空间评价点分别为11,890和17,374个。

## 运行

在 PowerShell 中进入实际工程目录：

```powershell
Set-Location 'D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main'
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 -m unittest discover -s tests -p 'test_*.py'
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_harm_two_stage.py --config params/harm_two_stage_20260921.json --mode smoke
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_harm_two_stage.py --config params/harm_two_stage_20260921.json --mode full
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_harm_two_stage.py --config params/harm_two_stage_20260921.json --mode smoke --execution-mode execute --benchmark
& 'D:/code/new-real/.venv/Scripts/python.exe' -u -X utf8 tools/run_harm_two_stage.py --config params/harm_two_stage_20260921.json --mode full --execution-mode execute --benchmark
```

默认在配置的输出根目录下创建 `smoke_replay_<UTC>` 等独立目录。`--output-dir` 可指定一个不存在的新目录，绝不覆盖。smoke保留两地各第0折的完整评价批次及全部合法训练点，保持原空间边界和共享成本决策；不截短区域分母。full使用原4折全部评价位置。默认只回放，未启动学生/专家训练。运行结束自动调用独立核验器，也可单独执行：

```powershell
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 tools/verify_harm_two_stage.py --output 'results/harm_two_stage_20260921/<本次目录>'
& 'D:/code/new-real/.venv/Scripts/python.exe' -X utf8 tools/verify_harm_two_stage.py --output 'results/harm_two_stage_20260921/<execute目录>' --compare-with 'results/harm_two_stage_20260921/<replay目录>'
```

## 方法与目标

部署方法为 `student`、`full_expert`、`mean_route`、`mean_route_post`、`harm_route`、`harm_route_post`。后两种方法扫描 `[null, .0025, .005, .01, .02]`；null为无限预算。共14个操作点，均预先固定，不自动选最优。`oracle_post` 只存在于独立诊断表，标记 `uses_test_labels=true, deployable=false`。真实方法的 `uses_test_labels=false` 指决策过程不读取本折标签，计算评价指标当然要使用评价标签。

监督为 `gain=(y-pS)^2-(y-pE)^2` 和 `harm=max(-gain,0)`。每折复制原64棵、深度6、最小叶12的收益森林并逐点验证其预测/调用计划，损害森林同规格同25维，包含全部零损害点；仲裁森林同规格、31维，使用全部合法训练配对位置。新增模型每折仅拟合一次，预算扫描复用。调用门槛 `mu>0.01`；仲裁阈值独立为 `post_gain>0`，已付专家成本不再从仲裁收益扣除。分类严格 `p>0.5`，调用后硬选择，无软融合和反馈训练。

原成本换算为 `kappa=0.01/profile.row_ms`（Brier/ms）。等价的规范化目标系数为 `lambda_cost=kappa*C_ref/N`，因此随批次N和全专家成本改变，而不是另设未经换算的常数。保存每个批次的实际换算。追加成本只计一次共享波形编码与调用点融合前向，反演不重复计费。第一版配置锁定历史换算、冷缓存与已有成本版本；不支持静默更换优化目标。无限预算直接调用旧分配器，调用掩码要求逐元素相同，因此原均值路由同时就是无损害约束对照。

有限预算采用固定32轮区域拉格朗日惩罚；每轮保存beta、调用位置、区域预测损害及预测目标。随后按 `(mu-kappa*row_ms)/r` 升序删除超预算区位置，平局按sample_id字典序，r=0不因损害而删除。删除后复算整个共享组经济性并取消不经济组。只在可行迭代、最终修复和全学生回退中按预测目标选方案，不查看评价标签，不反复补入，不宣称全局最优。共享波形组和保护区分别记录。保护区复用原先与标签无关的10 km块，分母是该折当前部署批次区域全部位置数。空区域分母为0时预测均值缺失，约束视为平凡满足；无调用时条件比例缺失并附原因。

## 数据边界和来源

`harm_data.py`仅做离线准备与训练。`PreCallBatch`只承载ID、25维特征、学生概率及两个分组；无标签或专家概率字段。`SealedPlan`保存后按哈希验证，执行器必须持有此记录才能调用；`ExecutedBatch`强制未调用pE为NaN；post模型仅接收已调用子集；所有方法最终输出落盘后才激活评价入口。

原NPZ标签以压缩向量存储，读取训练片段时底层会解压该成员；离线接口只返回明确的T_k片段，V_k标签不会返回给训练/规划对象。执行器回放时同理只返回计划指定的专家片段。这是文件容器的物理解压限制，不冒充逐行存储隔离。所有在线对象、方法日志均不包含未调用的pE。完整配对预测仅位于原离线源文件和冻结后生成的独立评价参考文件。

加载原空间评价归档、原收益廉价特征、折划分和来源协议；独立重建整块留出及1 km缓冲。基模型使用目标域训练与选择标签，但这些位置与本次评价区不相交。基模型预测是冻结模型在其空间留出区的预测，**不是4折基模型OOF**；只有新增路由/仲裁层进行4折空间交叉拟合。现有配对预测完整，不需要补算专家训练数据。缺少必需源文件/检查点、ID不匹配、越界或NaN会报错，不静默删行或填值。

不打开原全域labels.npy、不提取最终保留区静态值、不预测或评分最终保留区。execute通过mmap只切取允许评价行，波形库按实际调用组编码；允许读取无标签样本ID/距离元数据核对对应关系。原学生及反演导出值作为冻结的精确基线输入复用；CPU现场重算公共路径并核对与原导出的浮点差异，而后使用原冻结导出保持路由复现。它是可执行的冻结产物组件基准，并非对未见新数据的完整端到端部署测量。

## 成本和计时

replay的真实专家执行、编码次数、组件毫秒均留空并说明原因，只给计划调用、模拟编码数、真实采用数和历史追加成本代理。离线森林训练/规划耗时另存，不伪称部署延迟。

execute实际加载冻结模型，CPU默认2线程、batch256。开启benchmark默认1轮warmup和3轮测量，种子420；每个方法、外层折和每次计时使用独立空波形缓存，warmup费用单独记录且不计入测量样本。每次调用反演只算一次；全专家不运行学生分类头。路由采用原全地图无标签邻域上下文，因此独立折基准会重算并计入完整上下文的学生/反演/特征时间；直接学生及全专家只计算当前部署折位置。这一计费口径明确保守，不把地图上下文成本藏在缓存里。模型驻留后测量，逐次明细不等同于随机种子重复实验。

组件总计包括反演、学生头、廉价特征、收益/损害预测、分配修复、专家执行、post特征与仲裁。专家计时只包围真正的执行回调，计划哈希校验与NPZ读取在计时之外。专家内部编码及位置前向时间为其子项，不再加到总计。文件/模型加载、日志写盘、校验、离线专家数据准备、成本剖析和森林训练均不含在组件总计内，加载另记；没有测量完整端到端部署时间。成本代理沿用旧剖析文件，未重新标定；当前真实计时硬件另记manifest。不同方法单独执行，墙钟可因测量噪声不同；成对方法要求调用掩码、编码/前向计数和追加成本代理相同，拒绝不会收回已发生计算。

## 产物和独立核验

输出包括 resolved_config、manifest、comparison、oracle_diagnostics、region_harm_metrics、cost_breakdown、逐地区point_results及fold_*/的训练/评价/缓冲ID、三个森林、训练目标、预调用计划、执行日志、仲裁记录和求解轨迹。CSV中的缺失数值为空；JSON用null。所有部署逐点输出未调用pE/post_gain为空，直接替换方法的post_gain也为空。清单记录源文件哈希、代码哈希、检查点来源、样本数、运行模式及硬件。当前项目继承父目录Git，若无提交HEAD，以代码SHA256追溯。

独立核验器不导入新分配器或评价函数，从冻结文件复算：全部质量指标、gain/harm、三条Brier恒等式、采用子集与损害单调性、区域分母/预测与实际损害、共享成本、无穷预算与原调用掩码一致、T/V/buffer隔离，并从T_k重新训练三种森林核对预测。它不会读取最终保留区。合成测试的 `.20/- .16` 示例只核验算术 `.02/.10/.08`，另用合法二分类概率核验完整恒等式，不代表真实数据效果。

全部地区指标按本轮所有已运行空间验证位置合并；full的4折是交叉拟合，不是4次独立重复，不报告种子标准差。AP沿用average precision，单类别AUC为空；无正类AP按仓库约定为空并说明，有正类但无负类AP为1、FPR为空。precision/recall/F1保留仓库zero_division=0约定。

当前区域曾被研究查看，是探索性开发证据。预测损害可行与实际损害超预算分别记录；不宣称conformal、分布无关或逐区域实际风险保证。仲裁保证采用集合是调用集合的子集及正向损害质量不增加，但不保证净Brier改善，Brier改善也不保证AUC/AP/F1改善；Oracle只表示事后可回收损失，不能证明无标签仲裁器可达到其效果。
