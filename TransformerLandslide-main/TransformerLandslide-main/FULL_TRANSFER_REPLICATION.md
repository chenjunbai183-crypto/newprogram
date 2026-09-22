# 两目标地区完整重训与路由重复性实验

本轮由用户确认重新训练目标域适配模型。输出单独存入 `results/full_transfer_oneshot_20260921/run01/`，历史实验和暂停的 Nepal 源训练不覆盖。

## 本轮实际重跑内容

- 两地各自从头训练100轮参数反演、20轮专家静态/融合适配、20轮12+2静态学生。Nepal源波形编码器仍使用原冻结权重，仅迁移编码器。
- 重新导出物理参数、学生/专家逐点预测和25维廉价收益特征，重建4折空间收益森林及全部一次性获取对照。
- 6种一次性方法、查询种子42/43/44，费用预算5/10/20/30/40/60/100%；100%只算公共完整监督端点。5/10%低于首次组启动费时记为不可行。
- 学生、全量专家、完整监督均值路由、一次性主方法30/40%为主要对比；保留其余一次性对照和消融。
- 损害路由、调用后仲裁、结构化路由和迭代主动控制器不进入训练、查询或部署执行图。旧通用数据容器/计时器的模块文件名含 `harm` 或 `active` 不代表执行这些路由；历史文件因可追溯需要保留。

基础训练直接导入原两个训练脚本，仅重定向输出路径与新学生配对目录，不修改其初始化、损失、学习率、epoch、划分或选优规则。

## 比较合同

两地分别沿用11,890/17,374个空间评价点。基模型的优化和选优标签不含这些点；收益路由在这些点上按原10 km整块、1 km缓冲做4折交叉拟合。阈值仍为p>0.5，候选收益门槛为0.01；64棵ExtraTrees规格不变。

基础训练种子固定420。这验证同设置重训的可重复性，不能以3个查询种子的标准差冒充3次基础模型重训。原开发评价区已用于先前研究，最终保留区仍未访问。

质量主对比固定原共享费用标定，避免计时噪声改变组激活/查询身份。每地另外重测新的费用标定并保存，不据此改动本轮主策略。真实查询和部署时间使用新训练的模型测量。

一次性质量实验使用本轮新训练专家输出的隐藏式oracle；Q形成并落盘之前不能读取专家答案。真实组件基准再按冻结Q执行新专家：主方法、仅表示覆盖、随机、空间随机的30/40%及Full，种子42，4折、1次预热+3次冷缓存重复。构建/部署名单及输出需通过独立核验。

基模型训练耗时与路由构建组件耗时分开。共同基模型训练费用无法由少量profiling消除，路由构建节省不能直接表述为完整训练流程加速。

## 复现入口

当前run01的协议及配置在训练开始前固定。训练入口拒绝已有事件目录；复跑应使用新目录，复制并更新对应配置的输出路径，保留原记录。

```powershell
Set-Location -LiteralPath 'D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main'
$experimentPython = 'D:/code/new-real/.venv/Scripts/python.exe'
$experimentOutput = 'results/full_transfer_oneshot_20260921/run01'

# run01已执行；下列是本轮命令记录，勿覆盖完成目录。
& $experimentPython -u -X utf8 tools/retrain_transfer_base.py --event noto --output $experimentOutput
& $experimentPython -u -X utf8 tools/retrain_transfer_base.py --event Kaikōura --output $experimentOutput
& $experimentPython -X utf8 tools/verify_retrained_transfer.py --output $experimentOutput
& $experimentPython -u -X utf8 tools/run_retrained_gain_pipeline.py --stage mean --output $experimentOutput
& $experimentPython -X utf8 tools/verify_original_student_gain.py --results "$experimentOutput/mean_router"
& $experimentPython -u -X utf8 tools/run_retrained_gain_pipeline.py --stage profiling --output $experimentOutput
& $experimentPython -u -X utf8 tools/run_retrained_gain_pipeline.py --stage benchmark --output $experimentOutput
& $experimentPython -X utf8 tools/report_full_transfer.py --output $experimentOutput
```

核验覆盖训练轮数、按选优BCE选取的checkpoint、源编码器冻结、前后训练/选优/评价身份、模型权重与逐点概率差异、收益森林独立重训、查询费用/空间隔离、最终调用名单、全部指标以及计时算术。质量报告不会因重训结果不理想而调整参数。
