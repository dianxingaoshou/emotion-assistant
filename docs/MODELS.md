# 本地模型与可复现配置

中文单句的 13 类候选来自 CPED 字符 TF-IDF 多项逻辑回归，使用开发集选择暂缓门槛。双维离线读数来自 Chinese EmoBank CVAS 字符岭回归。用户选中的文字可交给本机 Qwen3 8B 复核，保留原始等级、校准后的 1–9 分和原文引据。中文句库用于学术研究，各来源的训练划分、模型哈希与许可见实验记录。[中文研究与评测](RESEARCH_RATIONALE_ZH.md) · [CPED 参数和逐类误差](results/cped-chinese-emotions.json) · [中文双维训练与验证](results/chinese-dimension-hybrid.json)

英文 GoEmotions 28 类模型以开发集选择每类阈值，句级 EmoBank 三输出岭回归在开发集校准各维的预测区间。表情与声音各自保留原模型的类别分数和前两名差距。[量表、验证与适用条件](AFFECT_QUANTIFICATION.md) · [GoEmotions 资产来源](results/goemotions-fine-emotions.json) · [EmoBank 数据及派生权重 CC BY-SA 4.0 声明](results/emobank-vad.json)

项目使用独立的 Python 3.12 环境 `.venv`。运行时，声画与转写模型从项目内的 `models/` 加载，英文表达强度等小型模型从随代码分发的 `emotion_assistant/assets/` 加载。第三方权重在安装准备阶段下载，文件分析在本机完成。

## 安装与下载

在项目根目录的 PowerShell 中执行。安装脚本优先使用完整的 `requirements-lock.txt`，仅在项目内创建或复用 Python 3.12 `.venv`。

```powershell
.\setup.ps1
# 没有 Python Launcher 时，明确指定本机已有的 Python 3.12：
.\setup.ps1 -PythonExe 'D:\python\python.exe'
```

也可在已存在的项目 `.venv` 中用 `python -m pip install -r requirements-lock.txt` 复现完整依赖。`requirements-base.txt`、`requirements-models.txt` 记录分层的直接依赖，`requirements-lock.txt` 记录本次验证的传递依赖。此次实际安装的 PyTorch/torchaudio 均为 PyPI 2.6.0，`torch.version.cuda` 为 `None`；所有适配器明确使用 CPU。没有显卡也可以运行；本项目尚未用真实设备验证最低配置或实时性能。

下载器仅使用 Python 标准库，直接写入项目 `models/`，不用用户目录下的 Hugging Face 或 ModelScope 缓存。

```powershell
# 默认下载视觉、语音情绪及 VAD
& '.\.venv\Scripts\python.exe' scripts/download_models.py
# 可以单独准备一个模块
& '.\.venv\Scripts\python.exe' scripts/download_models.py --visual
& '.\.venv\Scripts\python.exe' scripts/download_models.py --audio
& '.\.venv\Scripts\python.exe' scripts/download_models.py --asr
```

上述声画和转写权重约 2 GiB，emotion2vec+ seed 原始检查点约 1.12 GB，SenseVoiceSmall 约 0.94 GB。断线后重复原命令，下载器保留 `.part` 并尝试断点续传。完整文件只有通过 SHA256 才会成为正式权重；下载完成写入 `models/manifest.json`。文件已存在时重复执行会校验，无需重新下载。若报告校验不符，先核查并移走该文件再重试，不能跳过校验。

可选的文字复核另用 Ollama 运行 Qwen3 8B，模型约 5.2 GB。该服务独立于 Python 推理环境。便携版启动脚本将模型保存在项目的 `models/ollama/`。实时转写和本地文件共用同一套语义字段与引文校验规则。[启动方式与界面入口](../README.md#本地大模型文字复核) · [模型发布页](https://ollama.com/library/qwen3:8b)

本机验收使用 Ollama v0.40.18 和 `qwen3:8b`。该标签对应的模型清单 SHA256 为 `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`。复现实验时可在本机 Ollama 的 `/api/tags` 响应中核对清单摘要。

这套本机模型也参与两条交互路径。复核一段存在分歧的发言时，它读取经时间对齐的转写、可用声画分数和质量、覆盖率，引用片段须通过原文校验。进入调节聊天后，明确指令先由程序处理；其他表述交给千问识别意图，普通回复可参考本会话最近八条消息。查看以往表述时，助手会核对引用能否在本人的消息中找到。[视频对照与模型指纹](CHSIMS_CONFLICT.md) · [调节对话实验](AI_ASSISTANT_STUDY.md)

英文复核另显示 GoEmotions 官方训练拆分上的域内模型。它对词和相邻词对计算 TF-IDF，再用三类逻辑回归判断发言倾向，适用条件包括英文占比和已知词覆盖。桌面通过标准库读取约 1.66 MiB 的压缩参数，推理无需另装 scikit-learn。监督训练、数据来源、发布摘要及与训练端预测一致性的核查见[同领域基线实验](results/goemotions-linear.json)。

## 固定的官方来源

中文短片可选的自适应融合参数 `emotion_assistant/assets/chsims-adaptive-v2.json` 与 v1 基座的 SHA-256 绑定。用按影视来源留出的训练预测学习类别校准和动态权重。缺文字时，千问与字符分支共用声画策略。桌面可查看每个模型的实际权重与校正前后的首选类别。[训练、验证、缺路实测与使用边界](CHSIMS_ADAPTIVE.md)

中文短片识别另用本地的 **Qwen3-Embedding-0.6B** 提取 1,024 维语义向量，使用 **emotion2vec+ seed** 的 768 维语音向量，并结合原声学、表情分数。仓库分发 CH-SIMS 训练得到的轻量分类参数 `emotion_assistant/assets/chsims-foundation-v1.npz`，桌面只需 NumPy 即可执行分类和缺路加权。首次安装语义编码器用 `.\scripts\start_text_review.ps1 -PullEmbedding`。Ollama 清单 SHA-256 为 `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d`。未启动该模型时，中文原话仍可用等容量的字符分类器。调节聊天和按需复核继续使用原有的 Qwen3:8B。[数据划分、训练与实测](CHSIMS_FOUNDATION.md) · [Qwen 官方说明](https://qwenlm.github.io/blog/qwen3-embedding/)

| 用途 | 模型及版本 | 本地位置 | 实现依据 |
|---|---|---|---|
| 人脸检测 | OpenCV YuNet 2023mar；仓库 `48b10fa505aeb51fbd127fc60a5c660040e823b7` | `models/visual/face_detection_yunet_2023mar.onnx` | [OpenCV 官方模型与许可证](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) |
| M1 表情 | EmotiEffLib `enet_b0_8_best_afew`；`520a051c64cd191521e5934655314e769a319684` | `models/visual/enet_b0_8_best_afew.onnx` | [作者的模型及推理源码](https://github.com/sb-ai-lab/EmotiEffLib/tree/520a051c64cd191521e5934655314e769a319684) |
| M2 语音情绪 | emotion2vec+ seed；HF `7be9a30d52bdc793cc24e6f7d25358d6648927c1` | `models/emotion2vec_plus_seed/` | [作者模型卡、类别和 16 kHz 示例](https://huggingface.co/emotion2vec/emotion2vec_plus_seed/tree/7be9a30d52bdc793cc24e6f7d25358d6648927c1) |
| 可选语音转写（含中文、英文） | SenseVoiceSmall；HF `3847d57b6bdf2dd8875cb1508d2af43d80a16bf7` | `models/SenseVoiceSmall/` | [作者模型卡与本地路径用法](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/tree/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7) |
| 语音活动检测 | Silero VAD v5.1.2；`6478567951ae5c9979ad7b234185b5515f4be7a1` | `models/vad/silero_vad.onnx` | [作者 ONNX 状态与上下文接口](https://github.com/snakers4/silero-vad/blob/6478567951ae5c9979ad7b234185b5515f4be7a1/src/silero_vad/utils_vad.py) |

下载脚本为每个文件固定 SHA256，而不仅固定名称。HF 的两个大权重在国内网络较慢，因此下载器优先尝试同一作者的 [ModelScope emotion2vec+ seed](https://modelscope.cn/models/iic/emotion2vec_plus_seed) 和 [ModelScope SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall)；只有内容完全匹配已固定的 HF SHA256 才接受。ModelScope 的 `master` 本身不是固定版本，校验值才是此镜像的版本约束。失败后尝试 HF 固定提交。清单同时记录规范来源、镜像和实际下载地址。

主要大文件校验值：

| 文件 | SHA256 |
|---|---|
| YuNet | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| EmotiEffLib ONNX | `7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f` |
| emotion2vec+ model.pt | `327e861049c7105a3f8589edfd16543a7cdc0c1926f1b64de975d98e0650cdd3` |
| SenseVoiceSmall model.pt | `833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea` |
| Silero VAD | `2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f` |

短英文音视频的整段强度使用随仓库分发的词回归与字符回归。辅助权重 `emotion_assistant/assets/asr-character-intensity.json.gz` 为 117,051 字节，SHA-256 为 `22db0448d6597475af0568b29563c57c9f3138a11aba1c4c2f12c7e8c26a8f15`。它复用首次转写，推理时无需额外下载模型。训练来源、合成扰动和真实文件的适用边界见专项实验。[真实视频强度实验](ASR_INTENSITY_STUDY.md)

各模型的再分发和使用条件以表中的官方模型仓库、模型卡及许可证为准。

## 中文多模态研究教师

默认研究教师是有序片段监督版 `cmma_segment_supervised`。仓库附带 [冻结权重与校验清单](../research/teacher/segment-supervision-v1/manifest.json)，以及 [七组完整输入和全部缺失条件对照](CHSIMS_TEACHER_SEGMENT_SUPERVISION.md)。

桌面「本地文件」勾选「中文短片融合识别」后，默认选择 GitHub 有序片段教师。勾选转写时使用本机自动转写，取消勾选时移除文字证据。

现场会话启用麦克风并授权转写后，可在实时观察页勾选「发言结束后自动用教师复核」。检测到发言结束，它会自动进入后台，并按发言编号把状态和分数补到「语音片段」。启用摄像头时，教师使用该段发言的同期画面。观察曲线、摄像头和声学线索继续实时刷新。后台同时处理一段，最多等待三段，排满时在对应发言显示「已跳过」。关掉自动复核、撤回转写、暂停或停止会话会取消排队和运行中的任务。短时原始声画用于本地推理，处理后的临时文件会清除。

桌面端会以隔离的 Python 进程运行教师。默认读取本机状态目录的 `.runtime/chsims-teacher`，其中包含 CUDA Python 环境 `venv`、经校验的 Omni 编码器、OCR 及实验校准缓存，运行时还使用项目默认声画模型和本机千问文字向量服务。可用环境变量 `EMOTION_TEACHER_CACHE` 和 `EMOTION_TEACHER_PYTHON` 指定研究缓存和解释器。界面同时保留旧版融合，可手动切换。

本地文件页的「有序片段教师＋千问协同复核（保守改判）」在教师完成初判后，将可用的分路证据交给本机 Qwen3 8B。千问可指定一个可用时段，由 MiniCPM-o 回听原声或 Omni 回看画面，再据返回的分数给出候选。界面显示回看的时段、模型、支持及相反线索。完整输入的候选通过按改判方向校准的证据保护门槛时，界面和导出的正式结果使用该候选。在启动程序前设置 `EMOTION_LIVE_TEACHER_REVIEW=targeted`，可让实时教师后台任务也运行协同复核。需要本机 Ollama 中的 `qwen3:8b`。[协同复核实测和复现方式](CHSIMS_TEACHER_MODEL_REVIEW.md)

研究教师的入口读取准备好的 JSON 特征。它使用 CPU 运行融合与复核，模型特征的提取需要研究环境与对应的音视频、编码器和缓存。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-base.txt -r requirements-teacher.txt
.\.venv\Scripts\python.exe scripts/predict_chsims_teacher.py .runtime\prepared-clip.json
```

输入 `schema` 为 `1`，`condition` 取正式报告中登记的条件标识。完整输入使用 `streams` 和 `source_features`。各字段按相同片段顺序排列。三类分数依次是负向、中性、正向，无法观测的分数以 JSON 的 `null` 记录。

| 完整输入字段 | 内容 |
| --- | --- |
| `streams.prior`、`reference`、`base` | 全段视觉复核后验、复核前参照、基础桌面后验，各为每段三类分数 |
| `streams.modal` | 文字、声音、画面三路分数 |
| `streams.base_cues`、`base_cue_quality`、`base_cue_valid` | 桌面声画线索后验、质量和可用性 |
| `streams.quality`、`eligible` | 原教师定义的 12 项输入质量与完整输入标记 |
| `streams.window_records`、`acoustic_window_records` | 对齐的两半窗视觉和声学记录，未取得的窗口记录为 `null` |
| `source_features.text`、`speech`、`prosody`、`valid` | 2,048 维转写编码、768 维语音向量、91 维韵律特征，以及可用性 |

缺失条件输入只需 `schema`、`condition` 和 `published_scores`。分数由上一教师的相同缺失条件分支以允许的证据重新推理。三路全缺使用 `[null, null, null]` 对应暂缓判断。

### 七组缓存复测

有实验缓存时，可在隔离目录运行以下命令。其中 `$Runtime` 指向已有的 `chsims-teacher` 缓存目录，`$Meta` 指向 CH-SIMS v2.0 作者的 `meta.csv`，`$Out` 指向本地输出目录。缓存包含官方与 CMMA 分组的模型特征及训练、验证和测试的签名回执。仓库中的 [冻结权重目录](../research/teacher/segment-supervision-v1) 按缓存内的相对路径存放，可复制到新建的实验缓存目录对应位置。数据和特征缓存从各数据集和对应的实验准备脚本取得。

```powershell
$Policy = "research/teacher/segment-supervision-v1/cmma-segment-supervision/policy.json"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
.\.venv\Scripts\python.exe scripts/replay_chsims_teacher_source_signal_reference.py `
  --runtime $Runtime --output "$Out/published.json" --registered-desktop-controls
.\.venv\Scripts\python.exe scripts/evaluate_chsims_teacher_segment_supervision.py `
  --runtime $Runtime --meta $Meta --policy $Policy --policy-sha256 87242240e564790750b93dd43c69daaef30042b3c5a35f9cb3c364635b8dfc42 `
  --release-replay "$Out/published.json" --output "$Out/metrics.json" --predictions "$Out/predictions.json" --verify-release-entry
```

复测可追加 `--evidence-dir "$Out/evidence"`，把完整输入的准备特征写到本机，供研究教师入口单独验证。发布指标使用来源隔离的训练和验证流程生成的冻结方案，保留 GitHub 上一版、上一轮本地版和无大模型桌面的对照。

## 推理约定

`emotion_assistant.models.ModelHub` 提供 `load_visual()`、`load_audio()`、`analyze_frame()` 和 `analyze_audio()`。导入模块不会加载 PyTorch 或 FunASR；缺失依赖、权重、校验记录或模型加载失败均返回明确不可用状态。没有模拟情绪分数的替代路径。

视觉输入是 `uint8` BGR 图像。YuNet 仅检测与提供关键点；没有人脸或存在多个人脸时拒识。表情模型按作者 ONNX 实现使用 RGB、224×224 线性缩放、`/255`、ImageNet 均值与标准差、NCHW。直接运行完整 ONNX 分类头，再对 8 个 logits 做一次 softmax；无需安装 EmotiEffLib 的训练框架。Windows 中文路径通过读取模型字节再调用 OpenCV 的缓冲区接口处理。

语音输入必须是已经真正重采样的 16 kHz 单声道 float32 数组，时间戳长度应与样本数一致。FunASR 的 emotion2vec+ 模型执行 utterance 分类，关闭特征文件导出。原始类别分数和统一分布同时保存。SenseVoice 的 SentencePiece 在此 Windows 中文路径下同样需要从字节加载；适配器注册独立的本地 tokenizer 子类实现此操作，不修改第三方包或官方 tokenizer 类。

统一标签映射：`happy/happiness` 为正向；`neutral` 为中性；愤怒、蔑视、厌恶、恐惧、悲伤为负向；惊讶、`other`、`unknown` 和未识别标签保留为不确定。映射保留全部概率质量，不会丢弃“不确定”后制造高置信度分数。分数是可观察线索，未经目标场景校准，不能等同于用户真实心理状态的概率。

当前视觉门控包括单人、最小脸框 70 像素、灰度均值 30–225、拉普拉斯方差至少 25、明显姿态异常。音频门控包括时长、时间戳一致性、有限值、削波比例和音量；少于 2 秒不输出声学情绪。质量指标仅是工程量，不是情绪准确率。阈值为首版初始配置，后续须用授权数据检验和调整。采集层另外使用 Silero VAD 分段；VAD 不验证说话人身份。

ASR 是辅助记录模块。只有 `enable_asr=True` 且调用时 `asr_allowed=True` 才执行转写；未授权时不调用 `generate`。转写中的情绪标签和声学事件标签被去除，不作为另一份独立情绪证据。ASR 失败不让有效的 M2 结果失效。

## 已核查的启动提示

FunASR 1.2.6 加载 emotion2vec+ seed 时会打印 10 项 `miss key in ckpt`，均以 `modality_encoders.AUDIO.decoder.` 开头，涉及 `blocks.0.0` 至 `blocks.3.0` 和 `proj` 的 weight/bias。这是预训练重建 decoder，并非情绪分类输出层 `Emotion2vec.proj`。本次对固定官方检查点逐项核查：185 个其余 state-dict 张量均与已加载模型完全相等，只有上述 10 个未参与推理的 decoder 张量缺失。

依据为本项目安装的官方 FunASR 1.2.6 源码：`models/emotion2vec/model.py:236` 从 `inference()` 调用 `extract_features()`；`:183–188` 使用 `features_only=True, mask=False`；`:249–255` 使用顶层分类 `self.proj` 和 softmax。`models/emotion2vec/base.py:282–304` 的特征前向只调用局部特征与上下文编码；`:419–421` 的 `remove_pretraining_modules()` 明确把 `self.decoder` 作为可删除的预训练模块。可对照 [FunASR 官方 emotion2vec 推理实现](https://github.com/modelscope/FunASR/blob/main/funasr/models/emotion2vec/model.py) 和 [官方预训练模块实现](https://github.com/modelscope/FunASR/blob/main/funasr/models/emotion2vec/base.py)。这里的行号以已锁定的本地 1.2.6 包为准，在线主分支行号可能变化。

另外实际给 decoder 注册了“只要被调用就抛错”的 forward pre-hook，再对官方语音完成一次完整 `generate`：decoder 调用数为 0，推理有效，与未加 hook 的原始类别分数最大绝对差为 0。没有更改模型、检查点或第三方包来隐藏提示。此结论仅针对这 10 项已核查的 decoder 缺项；其他缺项仍应另行检查。

`ffmpeg is not installed` 是 FunASR 导入时对可选文件解码工具的提示。本项目把已重采样的 NumPy 音频数组传入模型，官方 `utils/load_utils.py:122–123` 直接用 `torch.from_numpy` 处理此分支，不调用 FFmpeg；烟测素材由 soundfile 读取。因此当前路径无需另装系统 FFmpeg。相关分支可对照 [官方音频加载源码](https://github.com/modelscope/FunASR/blob/main/funasr/utils/load_utils.py)。

## 检查范围

开发时的模型检查使用官方示例素材，保存在 `.runtime/test_assets/`，结果写入 `reports/model-smoke.json`。该文件只证明列出的模型能完成本地推理及相应门控，不代表摄像头、麦克风真实使用验收，也不证明识别准确率、融合增益、干预有效性或长时间性能。单次延迟记录是烟测过程值，不能写成 P95 或实时性结论。

```powershell
# 默认只使用已存在并校验通过的素材，不联网
& '.\.venv\Scripts\python.exe' scripts/model_smoke.py
# 缺少素材时，显式允许下载三项官方示例（固定校验值）
& '.\.venv\Scripts\python.exe' scripts/model_smoke.py --download-samples
# 另外验证实际 spawn 推理进程、队列收发与进程退出，不打开设备
& '.\.venv\Scripts\python.exe' scripts/model_smoke.py --workers
```

检查包括 M1、M2、ASR 的实际推理，单人/多人/无人脸拒识，以及 Silero VAD 对静音与官方语音的实际分段区间。`--workers` 对视觉和音频分别使用不同的示例会话，不将不相关照片与声音融合。门控和转写授权的快速回归测试在 `tests/test_models.py`，不在每次单元测试中加载大模型。

真实设备验收仍需自愿用户完成一次采集、确认、自评、调节、复测，并检查关闭后设备释放。后续应另做独立会话的延迟统计、质量门控测试与四组消融对照。
