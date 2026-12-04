# 桌面教师的完整与缺失输入对照

完整视听输入、主动屏蔽画面、源文件本身无画面，分别使用实际可用的证据。教师继续使用冻结的模型和判定规则。缺画面时按原容器时间戳对齐音轨并计算片段时长，跳过画面像素转换、OCR、人脸分类器以及临时文件中的画面数据。这样保留了声音覆盖率、分段位置和复核窗口所用的时钟。完整输入仍运行原有三路特征提取。

## 识别准确率研究

CH-SIMS v2 验证集用于筛选按预测类别校准的 UEmo-D1 退出阈值。测试使用官方 1,034 段及独立来源的 CMMA-326、CMMA-150，分别重放完整和缺画面条件。对同一片段比较现行 UEmo-D1 门控和新阈值，教师输出保持固定。准确率和 Macro-F1 都用同一口径的负向、中性、正向三分类计算。[CH-SIMS v2](https://github.com/thuiar/ch-sims-v2) · [CMMA](https://github.com/annoymity2022/Chinese-Dataset)

| 测试条件 | 现行规则 Accuracy／Macro-F1 | 类别阈值 Accuracy／Macro-F1 | 教师调用 |
| --- | ---: | ---: | ---: |
| CH-SIMS v2 完整 | 78.34%／68.59% | 78.43%／68.48% | 565 → 510 |
| CH-SIMS v2 缺画面 | 75.82%／66.42% | 75.73%／66.32% | 785 → 733 |
| CMMA-326 完整 | 29.75%／31.87% | 29.45%／31.69% | |
| CMMA-326 缺画面 | 26.69%／29.10% | 26.38%／28.81% | |

类别阈值减少了教师调用，但完整和缺画面的 Macro-F1 都出现下降。按相对收益估算的第二种门控同样没有改善缺画面条件。缺文本和缺音频按原有规则走教师，三路全缺时弃判，本轮回放中的对应输出保持一致。下一轮应优先收集来源隔离的缺失输入开发样本，重点优化教师分路的中性类别，再用同等调用预算校验完整、缺画面、缺文本及缺音频。逐输入条件检查准确率、Macro-F1、中性召回和耗时，避免平均指标掩盖某一分支的退步。

## 原始媒体运行

对照在同一台机器的 CUDA 教师进程运行。每组用相同媒体分别执行修改前和修改后的教师，比较观测到的条件、标签、证据、三类概率及耗时。两版均以默认的教师判定模式运行。

| 原始媒体 | 输入条件 | 教师用时，修改前 → 修改后 |
| --- | --- | ---: |
| CH-SIMS v2 `test14/00002` | 完整 | 24.48 → 21.32 秒 |
| CH-SIMS v2 `test14/00002` | 屏蔽画面 | 29.76 → 25.94 秒 |
| CMMA `C_39/C_39_U_5` | 完整 | 36.88 → 26.57 秒 |
| CMMA `C_39/C_39_U_5` | 屏蔽画面 | 29.30 → 26.99 秒 |
| CH-SIMS v2 `video_0053/0042` | 仅含音轨的 WAV | 28.42 → 28.13 秒 |

各组观测条件、标签、证据列表和三类概率完全一致。每个条件为单次配对测时，完整输入按原算法运行，完整输入的时间差只反映本轮运行波动。缺画面路径确认省去了视觉特征提取。此处比较的是本机教师阶段用时。

实验数据和模型文件仍需按项目模型说明部署。以下命令从仓库根目录运行，将 `--condition` 依次设为 `complete` 和 `no_visual`，也可以将 `--media` 换成真实 WAV 验证自动识别缺画面。

```powershell
$env:EMOTION_ASSISTANT_STATE_ROOT = (Get-Location).Path
$teacher = Join-Path $env:EMOTION_ASSISTANT_STATE_ROOT ".runtime/chsims-teacher"
& ".\scripts\start_text_review.ps1" -LocalEmbedding
& "$teacher\venv\Scripts\python.exe" -B -X utf8 scripts/desktop_teacher_runtime.py `
    --media "<原始视频>" --runtime "$teacher" --condition complete --output "$teacher\complete-check.json"
```
