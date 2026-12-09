# anisub-flow 架构与工程规范 (MVP → V2)

> **定位**：生肉番剧（`.mkv` / `.mp4`）全自动中日双语精排 `.ass` 字幕与角色术语对齐管线（与偏重音声 `.lrc/.vtt` 的 `koe-sub` 互补）。  
> **当前算力基线**：支持 **无 GPU 纯 CPU 多核高吞吐模式**（已针对 24 核 AMD EPYC Zen 4 `AVX-512 VNNI` 调优），预留 `device="auto"` 零代码改动无缝切换 **NVIDIA CUDA 独显加速**，并支持 **本机轻量拆轨 ↔ 远端 SSH 算力卸载**。

---

## 一、运行环境实测与算力分层策略

### 1.1 双端环境基线与网络特征

| 维度 | 本机端（Windows 轻客户端） | 远端算力端（Linux CPU 服务器） | 后续扩展（GPU 节点） |
| :--- | :--- | :--- | :--- |
| **硬件算力** | Intel Iris Xe（无 CUDA） | **24 vCPU EPYC 9554 (Zen 4)** · `AVX-512 VNNI/BF16` · 63 GiB RAM | NVIDIA GPU (`CUDA fp16`) |
| **多媒体栈** | `Python 3.12` + `uv`（缺全局 `ffmpeg`，用 `PyAV` 内置解码兜底） | `ffmpeg 6.1.1` + `ffprobe` + `Python 3.12.3` + `uv` 已就绪 | 同左 + CUDA Runtime |
| **网络可达** | 国内直连 DeepSeek；`bgm.tv` 视代理可达 | **`hf-mirror.com` (200)**、**`api.deepseek.com` 直连可达**；通过本地 `7890` 代理自动直通 **`api.bgm.tv` (200)** | 按节点自动探测 |

### 1.2 无卡期 CPU 满血优化与 GPU 平滑升级表

| 管线阶段 | 当前无 GPU 最优配置（24c Zen 4 `AVX-512`） | 单集 24min 预估耗时 | 后续接入 GPU 后自动切换（`device=auto`） |
| :--- | :--- | :--- | :--- |
| **0. 拆音轨与章节提取** | `PyAV` / `ffmpeg` 提取 16kHz 单声道 WAV（执行用）或 24kbps Opus（SSH 传输仅 **~4.5 MB**，省 99.6% 带宽）+ 解析 MKV `Chapters` | 2–5 s | 不变 |
| **1. 抗噪人声分离** | 默认 `onnxruntime` **MDX-Net (`UVR-MDX-NET-Voc_FT.onnx`)** 24 线程，或 `htdemucs (shifts=0)`；日常对话番可 `--no-separation` 直通 | 60–120 s（直通 0 s） | 自动切 `BS-RoFormer` / `htdemucs_ft` (`fp16`，<20 s) |
| **2. VAD + ASR + 词级对齐** | `Silero VAD` 按 `≥1.2s` 静音切 30–60s 语音岛（保留全局绝对偏移）→ `faster-whisper` (`large-v3-turbo`, `int8`, **`num_workers=3, cpu_threads=8`** 吃满 24 核) + `stable-ts` 二次切句对齐 | **90–160 s** | 自动切 `device="cuda", compute_type="float16"` (<25 s) |
| **3. 角色词表 + 滑窗精翻** | 三级词表解析（`bgm.tv` API 缓存 → **DeepSeek 全剧台词预扫自建词表兜底** → 本地覆盖）+ 15 句滑窗两步精翻（并发 2–3 批） | 25–45 s（约 ¥0.05–0.12） | 可选接入本地 `SakuraLLM` (`vLLM` / `llama.cpp`) |
| **4. 双语 + 振假名 ASS** | `pysubs2` 双层描边中下双语 + `pykakasi` 可选汉字振假名 (`--furigana`) + 防撞轴/防闪轴修正 | <2 s | V2 追加关键帧 `MangaOCR` 顶部画面字轴 |

---

## 二、五大核心阶段防翻车工程设计

```mermaid
flowchart LR
    A["生肉 MKV/MP4\n(只读不修改)"] --> B["Stage 1: 拆轨与抗噪\nPyAV/FFmpeg + MDX/Demucs\n(等长时间轴 + MKV章节OP/ED)"]
    B --> C["Stage 2: 毫秒级打轴\nSilero VAD 语音岛并发\nfaster-whisper + stable-ts"]
    C --> D["Stage 3: 角色术语对齐\nbgm.tv / LLM预扫词表\n+ 假名读音纠错映射"]
    D --> E["Stage 4: 滑窗两步精翻\n前5句只读 + 15句强ID绑定\n每批增量落盘 JSONL"]
    E --> F["Stage 5: 精排导出\n中下双语 + 可选振假名\n同名外挂 .zh-ja.ass"]
```

### Stage 1：等长抗噪预处理与 OP/ED 识别（防时间基漂移）
1. **铁律：严禁物理裁剪静音段改变音频总时长**。`01_vocals_16k.wav` 必须与原视频音轨严格等长（采样率 16,000 Hz, 单声道 PCM_S16LE），从根源杜绝后续回映累积误差。
2. **零成本 OP/ED 区间检测**：
   - **优先读容器元数据**：解析 `.mkv` 内嵌 `Chapters`（识别 `OP / Opening / Intro / ED / Ending / Preview` 标签），直接获得帧级精确区间；
   - **声学比例回退**：无章节时，统计伴奏轨与人声轨能量比及 ~89.5s 典型窗口标记 `[song_region]`，默认对 OP/ED 采用歌词低幻觉参数或按 `--skip-op-ed` 跳过。
3. **SSH 轻量远端卸载（`--remote <ssh_target>`）**：
   - 本机无 `ffmpeg` 时通过 `PyAV` 直接从 1.5 GB `.mkv` 抽出 ~8 MB `16kHz FLAC`（无损且体积极小）上传至远端 `/tmp/anisub_worker/<job_id>/`，远端跑完 Stage 1–2 后仅回传 ~150 KB 的 `02_asr.jsonl`，避免跨跳板机搬运 GB 级生肉视频。
   - **安全规范**：远端连接串仅从环境变量 `ANISUB_REMOTE_SSH` 或 `~/.ssh/config` 别名读取，**严禁硬编码进代码仓或日志**。

### Stage 2：急促台词防吞字与尾部防复读打轴
1. **两级 VAD 分块调度（兼顾精度与 24 核并发）**：
   - `Silero VAD` 参数：`threshold=0.45`, `min_speech_duration_ms=180`, `min_silence_duration_ms=300`, **`speech_pad_ms=220`**（前垫 160ms 防声优急促起音吞首字，后留 60ms 防拖尾）。
   - 将相邻间隔 `<1.2s` 的语音段聚合成 30–60s 的 **Macro-Chunk（语音岛）**，携带精确 `chunk_offset_ms` 并发喂入 `faster-whisper` (`num_workers=3, cpu_threads=8`)。
2. **掐断 Whisper 四大幻觉开关与国内镜像防死锁加载**：
   - 模型加载强制注入 `HF_HUB_DISABLE_XET=1`（防止新版 `huggingface_hub` 劫持大文件至境外 `xethub.hf.co` 卡死在 `0B`），优先尝试 `local_files_only=True` 命中本地缓存免联网校验；若 `hf-mirror.com` 触发公共 IP `429` 限流，自动回退代理直连 `huggingface.co`；
   - 强制 `condition_on_previous_text=False`（彻底阻断打斗/BGM 尾部的「ご視聴ありがとうございました」死循环刷屏）；
   - `compression_ratio_threshold=2.2`、`no_speech_threshold=0.6`、`hallucination_silence_threshold=1.5`；
   - 内置番剧高频幻觉黑名单正则过滤（仅当置信度 `avg_logprob < -0.75` 或 `no_speech_prob > 0.5` 时剔除，防止误删真实台词）。
3. **词级切句规整（`stable-ts`）**：
   - 开启 `word_timestamps=True`，按句末助词/停顿 `≥0.35s` 重切长句，确保单条字幕 **日文 ≤ 26 字、时长 0.6s–5.5s**。

### Stage 3：三级韧性角色与术语表构建（适配无代理/内网环境）
鉴于远端服务器无法直连 `api.bgm.tv`（而 `hf-mirror.com` 与 `api.deepseek.com` 直连畅通），设计**三级自动降级链路**，输出统一结构的 `03_glossary.json`：

| 优先级 | 数据源 | 触发条件与核心机制 |
| :--- | :--- | :--- |
| **L0 本地词表** | 剧集目录 `glossary.json` | 同番剧文件夹下第 1 集生成后自动复用，支持人工微调定译，后续集数零请求秒过 |
| **L1 Bangumi API** | `api.bgm.tv/v0`（自动嗅探环境变量与 `127.0.0.1:7890/7897/10809` 代理） | `anitopy` 解析番名 → 若为英文罗马音（如 `Sousou no Frieren`）先经 AniList GraphQL 桥接还原日文原名（`葬送のフリーレン`）→ 搜 Bangumi 条目与 `/characters` 详情 → 拉取中文译名/性别/设定 + `pykakasi` 补齐**平假名读音列** |
| **L2 LLM 全剧预扫兜底** | DeepSeek V3 单次轻量预扫（<¥0.002） | 当 `bgm.tv` 网络不可达且无本地词表时，把 `anitopy` 解析出的番名 + 全集日文台词高频专名/人称摘要喂给 DeepSeek，结合模型内建番剧知识与当集上下文自动生成角色译名、性别、口癖与同音假名纠错表 |

**词表条目结构（含同音纠错映射）**：
```json
{
  "series_title_ja": "葬送のフリーレン",
  "series_title_zh": "葬送的芙莉莲",
  "characters": [
    {
      "ja_name": "フリーレン",
      "ja_kana": "ふりーれん",
      "asr_variants": ["フリレン", "フリー連"],
      "zh_name": "芙莉莲",
      "gender": "female",
      "style_note": "语气平淡冷静，自称「私」，对赞因/休塔尔克直呼其名"
    }
  ],
  "terms": [
    { "ja": "ゾルトラーク", "kana": "ぞるとらーく", "zh": "一般攻击魔法（杀人魔法）" }
  ]
}
```

### Stage 4：滑窗两步精翻与防错行强校验
1. **滑窗上下文结构（消除主语省略翻崩）**：
   - 每次请求包含：`[角色与口癖词表]` + `[前 5 句已完成双语上下文（只读参考）]` + **`[当前 15 句待译批次（带唯一整数 id）]`** + `[后 3 句日文原文预览（辅助判断断句与倒装）]`。
2. **单次 Prompt 内两步思维链（省 Token 且保质量）**：
   - JSON Schema 要求每条返回 `{"id": 104, "ja_fixed": "纠错后日文", "zh": "字幕化中文"}`：
     - `ja_fixed`：仅修正 ASR 同音角色名/专名错字（供双语副轴与振假名使用，未错则原样保留）；
     - `zh`：忠实原意但去除翻译腔、省略冗余代词、单行控制在 **18 个汉字以内**，不加句尾句号（问号/感叹号保留，符合国内一线字幕组规范）。
3. **防并轴/漏行硬门禁**：
   - 严格校验返回数组 `id` 集合与输入 15 条 `100% 一一对应`；若出现漏行或错位，自动切分为 `5 句/批` 二次重试，绝不允许整集时间轴发生一行错位。

### Stage 5：字幕组级双语 + 可选振假名 `.ass` 渲染（MVP 内置 `--furigana`）
1. **画布与双层描边样式（`PlayResX: 1920, PlayResY: 1080`）**：
   - `ZH-Main`（主中轴）：思源黑体 / 霞鹜文楷 Bold `58pt`，白色字面 + 深海蓝黑内描边 (`Outline=2.6`) + 柔化投影 (`Shadow=1.2`)，`MarginV=52`；
   - `JP-Sub`（副日轴）：源柔ゴシック / Yu Gothic Medium `34pt`，微暖灰白，置于中文正下方 (`MarginV=14`) 或上方可配；
   - `JP-Ruby`（振假名层，`--furigana` 开启时生效）：提供两种模式（`--furigana-mode [inline|ruby]`）：
     - `inline`（默认最稳，零字体宽度依赖，适配所有播放器与 `asbplayer`）：`pykakasi` 仅对含汉字词块生成紧凑小字号注音 `魔法{\fs20}(まほう){\r}`，纯假名与片假名不重复注音；
     - `ruby`（进阶排版）：基于字宽估算生成 `JP-Ruby` 独立悬浮层 `\pos(x,y)` 置于日文汉字正上方。
2. **时间轴人体工学后处理**：
   - **防闪轴吸附**：相邻两句间隔 `< 150ms` 时自动微调前句结束时间闭合间隙，消除画面闪烁；
   - **最短驻留**：`< 700ms` 的短促感叹词在不超过下句起点的前提下自动延展至 `800ms`，保证肉眼可读。

---

## 三、工程安全、断点续跑与可观测指标规范

### 3.1 增量落盘与精确断点目录结构
严格遵守**「原视频与已有字幕只读不覆盖 + 分片增量落盘 + 损坏尾行自愈」**准则：
- 默认在视频同级目录创建 `.anisub/<video_stem>_<hash8>/`（可通过 `--work-dir` 指定）：
  ```text
  .anisub/Kusuriya_05_a1b2c3d4/
  ├── state.json            # 记录五阶段状态、配置指纹、总句数、已完成翻译 batch_index
  ├── 01_audio_16k.flac     # 拆轨音频（供重跑或远端传输复用）
  ├── 01_vocals_16k.wav     # 人声分离结果（等长）
  ├── 02_asr.jsonl          # ASR + 词级对齐结果（每行 1 句，含 start_ms/end_ms/ja_raw/confidence）
  ├── 03_glossary.json      # 当集角色与专名术语表
  └── 04_translated.jsonl   # 滑窗翻译增量流（每完成 1 批 15 句立即 flush 落盘）
  ```
- **断网/中断自愈**：
  - 读取 `.jsonl` 时若最后一行因进程强杀出现 `JSONDecodeError`（半截残行），自动截断清理该残行并打印告警，绝不崩溃；
  - 续跑 Stage 4 时读取 `04_translated.jsonl` 已落盘的 `id` 集合，**精确从第一个缺失 `id` 所在批次继续请求 LLM**；
  - 最终输出 `<原视频名>.zh-ja.ass`；若同名字幕已存在且未传 `--overwrite`，自动写入 `<原视频名>.zh-ja.new.ass`。

### 3.2 CLI 三大核心可观测指标（实时与汇总必输出）
每次执行与状态查询（`anisub status <video_or_dir>`）固定输出三大指标表：
1. **当前进度**：`Stage [4/5]` · 已完成批次 `12/21` · 已对齐句数 `180/312 (57.7%)`
2. **字段与对齐完整性**：`ID 对齐率 100%` · `中译非空率 100%` · `角色术语命中 43 次` · `防闪轴修正 28 处`
3. **速度与预计剩余时间（ETA）**：ASR 实时率 `0.11x RTF (9.1x 实时速)` · 翻译吞吐 `4.2 句/s` · Token 费用 `¥0.07` · `ETA 00:31`

---

## 四、仓库模块切分与 CLI 接口设计

### 4.1 目录结构（`uv` + `src/` 标准布局）
```text
anisubflow/
├── pyproject.toml                # 核心轻量依赖 + optional-dependencies: [local-asr, sep, dev]
├── docs/
│   └── ARCHITECTURE.md           # 本架构规范
├── src/anisubflow/
│   ├── cli.py                    # CLI 入口 (run / status / glossary / remote-sync)
│   ├── config.py                 # 配置加载 (环境变量 / TOML / CLI 覆盖，内置 hf-mirror 默认值)
│   ├── models.py                 # SubtitleLine, Glossary, PipelineState 数据结构与 JSONL 自愈读写
│   ├── pipeline.py               # 五阶段编排器、精确断点恢复与三大指标统计器
│   ├── stages/
│   │   ├── s1_preprocess.py      # PyAV/FFmpeg 拆轨、MKV 章节解析、MDX-ONNX/Demucs 分离、SSH 远端卸载
│   │   ├── s2_transcribe.py      # Silero VAD 语音岛切分 + faster-whisper 多核/CUDA + stable-ts 规整
│   │   ├── s3_glossary.py        # anitopy 解析 + Bangumi API + DeepSeek 全剧预扫三级词表构建
│   │   ├── s4_translate.py       # 滑窗两步精翻、同音纠错、强 ID 门禁与批次增量 JSONL 落盘
│   │   └── s5_render_ass.py      # pysubs2 双层描边双语排版、pykakasi 振假名与防闪轴后处理
│   └── remote/
│       └── ssh_worker.py         # 基于标准 ssh/scp 的轻量音轨卸载执行器（零硬编码凭据）
└── tests/
    ├── test_jsonl_checkpoint.py  # 断点续跑、残行自愈与不覆盖原文件测试
    ├── test_sliding_window.py    # 滑窗 ID 强对齐、漏行降级重试测试
    ├── test_glossary.py          # 文件名解析与三级词表回退测试
    └── test_ass_furigana.py      # 双语 ASS 样式、防闪轴与振假名渲染测试
```

### 4.2 典型 PowerShell 执行命令预览
```powershell
# 1. 本机发起：自动拆出 ~8MB 音轨推给远端 24 核服务器做分离+打轴，拉回后生成带振假名的双语 .ass
$env:ANISUB_REMOTE_SSH = "your-ssh-alias-or-spec"
$env:DEEPSEEK_API_KEY = "sk-..."
.\.venv\Scripts\python.exe -m anisubflow.cli run "D:\Anime\[SubsPlease] Kusuriya - 05.mkv" --remote $env:ANISUB_REMOTE_SSH --furigana

# 2. 直接在远端 24 核 Linux 服务器（或未来 GPU 机）独立全流程运行
uv run anisub run "/data/anime/Episode01.mkv" --furigana

# 3. 查看批处理进度、字段完整性与 ETA
.\.venv\Scripts\python.exe -m anisubflow.cli status "D:\Anime"
```

---

## 五、分阶段交付路线图（MVP → V2）

| 里程碑 | 交付范围 | 验收标准 |
| :--- | :--- | :--- |
| **M1 · MVP 核心管线（当前启动目标）** | 五阶段完整闭环 + JSONL 精确断点续跑 + 三级词表（含无代理 LLM 兜底）+ 远端 24 核 CPU 卸载/直跑 + `--furigana` 双语 `.ass` + 单元验收测试集 | ① 远端 24 核无卡环境下 24 分钟生肉 5 分钟内跑通全链路；② 断网强杀重跑零重复计费且 ID 100% 对齐；③ 产出 `.zh-ja.ass` 双层描边与振假名正常渲染，原视频零改动 |
| **M2 · GPU 满血解锁（待显卡就位）** | `device="auto"` 实测激活 `BS-RoFormer` + `faster-whisper fp16` / `Kotoba-Whisper v2` + 可选本地 `SakuraLLM` | 单集总耗时压至 `< 60s`，OP/ED 与激烈战斗场景零尾部复读幻觉 |
| **M3a · 关键帧画面硬字顶部轴（已完成）** | `s3b_signs.py`：`8×4` 网格局部切变驻留检测 + `±80ms` 边界精修 + `PP-OCRv6` ONNX 纯 CPU 日语识别 + 底部硬字幕/台标抑制 + `ZH-Sign/JP-Sign` (`Alignment=8`) 顶部轴（`--signs` 显式开启） | 标题卡/地名卡/手机短信检出率 100%，起止偏差 `≤120ms`，底部重合内嵌台词 0 误重 |
| **M3b · 声纹聚类与追番守护（已完成）** | `s2b_diarize.py`（基频 `F0` + 声道共振峰倒谱凝聚聚类 `--diarize`）+ `watch.py`（`anisub watch` 写稳防抖、`.!qB/.part` 过滤、`duplicates/failures` 独立台账与重试队列） | 男女/多角色换人声纹聚类准确分离且单人独白零误切；目录落盘新番自动挂出同名 `.zh-ja.ass` |
