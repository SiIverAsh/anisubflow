# anisub-flow

生肉番剧（`.mkv` / `.mp4`）全自动中日双语精排 `.ass` 字幕与角色术语对齐管线（与偏音声 `.lrc` 的 `koe-sub` 互补）。

## 核心特性

| 阶段 | 解决痛点 | 实现机制 |
| :--- | :--- | :--- |
| **1. 等长拆轨与抗噪** | 打斗 BGM / OP 歌声干扰、时间基漂移 | `FFmpeg` / `PyAV` 自动优选日语音轨、解析 MKV 章节 OP/ED，可选 `MDX-ONNX` / `htdemucs` / `BS-RoFormer` 样本级等长人声分离 |
| **2. 多核/CUDA 打轴** | 急促台词吞首字、尾部幻觉刷屏 | `Silero VAD` (`speech_pad_ms=220`) 聚合语音岛并发喂入 `faster-whisper`（24 核 CPU `3×8 int8` 或 CUDA `fp16`），词级截断前导静音与切句 |
| **2b. 声纹说话人标记** (`--diarize`) | 多人无画面交替对话易串主语 | 基频 `F0` + 声道共振峰倒谱凝聚层次聚类（内置独白防误切保护），为滑窗精翻注入 `S1/S2` 换人信号 |
| **3. 三级角色词表** | 主语省略翻崩、ASR 同音人名错字 | `L0` 剧集本地复用 → `L1` **Bangumi (`api.bgm.tv`)** 自动拉取角色中文译名/性别/设定并生成平假名读音 → `L2` 无代理时 DeepSeek 全集台词预扫自建词表 |
| **3b. 画面硬字检测** (`--signs`) | 标题卡/地名卡/手机短信漏翻、内嵌硬字幕重复 | `8×4` 分块切变驻留检测 + `±80ms` 边界精修 + `PP-OCRv6` ONNX 日语识别（免 GPU），自动剔除台标水印与底部重合硬字幕，渲染 `Alignment=8` 顶部双层注释轴 |
| **4. 滑窗两步精翻** | 逐句机翻断裂、LLM 漏行并轴错位 | `前5句只读参考 + 15句强ID绑定 + 后3句原文预览`，同音专名纠错 + 18 字内字幕化精翻；不对齐自动降级 `5→1` 重试，**逐批实时 fsync 落盘 `.jsonl`** |
| **5. 双语 + 振假名 ASS** | 白字 `.srt` 丑、微间隙闪轴 | `pysubs2` 1080p 双层描边中下双语（Layer 隔离防跳轴）、`<150ms` 闪轴自动吸附、内置 `--furigana`（`pykakasi` 送假名剥离注音），**原视频零修改** |

架构与算力调优详见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，真番 AB 量化回测与校准数据详见 [`docs/M1_5_BENCHMARK.md`](docs/M1_5_BENCHMARK.md)。

## 快速上手 (Windows PowerShell)

```powershell
# 1. 创建虚拟环境并安装核心包（含本地 ASR 加 asr，含画面硬字 OCR 加 signs）
uv venv
uv pip install -e ".[asr,signs,dev]"

# 2. 单独测试 Bangumi 角色词表自动拉取
.\.venv\Scripts\python.exe -m anisubflow.cli glossary "[SubsPlease] Sousou no Frieren - 01 (1080p).mkv"

# 3. 运行完整双语 + 振假名 + 顶部画面硬字(--signs)字幕管线（支持断网精确续跑）
$env:DEEPSEEK_API_KEY = "sk-..."
.\.venv\Scripts\python.exe -m anisubflow.cli run "D:\Anime\[SubsPlease] Sousou no Frieren - 01.mkv" --furigana --signs

# 4. 查看目录批处理三大指标（进度、完整性、费用与更新时间）
.\.venv\Scripts\python.exe -m anisubflow.cli status "D:\Anime"

# 5. 对照人工参考字幕运行 Ground-Truth 量化评测（Recall / Precision / 首尾字毫秒误差）
.\.venv\Scripts\python.exe -m anisubflow.cli benchmark "ep01.zh-ja.ass" "ref.ja.vtt" --json

# 6. 监听 Ani-RSS / qBittorrent 追番目录（自动跳过 .!qB/.part 与已有熟肉 duplicates，写稳后自动挂出 .zh-ja.ass）
.\.venv\Scripts\python.exe -m anisubflow.cli watch "D:\Anime" --furigana --signs --diarize --skip-op-ed
```
