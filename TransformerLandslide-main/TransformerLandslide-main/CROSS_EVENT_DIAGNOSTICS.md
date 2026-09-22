# 跨事件退化诊断

本轮在原空间开发区完成了来源审计、逐台站指标和冻结降水敏感性测试。没有训练、蒸馏或阈值搜索，原始实验保留不变。

完整结果：[诊断报告](D:/code/newprogram/TransformerLandslide-main/TransformerLandslide-main/results/cross_event_diagnostics_20260915/诊断报告.md)。

## 复跑

工作目录为本文件所在目录，使用 PowerShell：

```powershell
& D:/python/python.exe tools/audit_cross_event_inputs.py
& D:/python/python.exe tools/diagnose_cross_event.py
& D:/python/python.exe tools/run_precipitation_sensitivity.py
& D:/python/python.exe -m unittest tests.test_cross_event_diagnostics -v
& D:/python/python.exe tools/summarize_cross_event_diagnostics.py
```

| 脚本 | 工作内容 |
| --- | --- |
| `audit_cross_event_inputs.py` | Nepal 静态数组空间连接重建，标签来源、时间轴、台站源文件与降水栅格审计，12列字典 |
| `diagnose_cross_event.py` | 读取旧预测，按共享波形统计类别比例/分布/指标并精确分解组内、组间AUC |
| `run_precipitation_sensitivity.py` | 仅将开发行Prc_m改为源优化集固定中位数，冻结PINN与两分类器推理 |
| `summarize_cross_event_diagnostics.py` | 核对指标、样本、文件哈希，输出图、中文报告与SHA256清单 |

默认依赖 `D:/code/new-1` 的原始资料、`D:/code/PIKAN-PIDN/PIKAN/Data` 的源文件、本项目的 Nepal checkpoint 和已完成的 `cross_event_frozen_20260915`。各脚本支持根目录参数。敏感性脚本默认 CUDA，可传 `--device cpu`。

所有新结果写入 `results/cross_event_diagnostics_20260915`。`Prc_m` 常数替换仅用于敏感性诊断，不代表真实物理修正或正式迁移性能。

## 验证范围

五项新增单元测试通过；四组敏感性预测的CSV/NPZ、参数顺序和重算指标一致，台站AUC分解与总体AUC相符。冻结模型和保护文件前后不变，最终保留区及缓冲区未预测/评分。原始时间向量和源降水栅格尚缺，不能宣称输入物理定义已统一。
