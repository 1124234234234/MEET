# 会议室智能合规分析系统 · API 接口文档

## 基础信息

- **服务地址**：`http://{host}:{port}`
  - 默认端口取 `config.py` 的 `PORT`（默认 `5001`），也可用环境变量 `PORT` 覆盖
  - 通过 `启动.bat` / `launcher.py` 启动时会自动选一个空闲端口，**以控制台打印的地址为准**
- **数据格式**：JSON（报告类接口返回 HTML）
- **字符编码**：UTF-8
- **跨域**：已启用 CORS；可用环境变量 `CORS_ORIGINS`（逗号分隔）限制来源
- **转写/说话人/合规相关环境变量**（2026-12-25 新增）：
  `ASR_CORRECTIONS_ENABLED`（默认 `true`，关闭后识别结果不纠错）、`ASR_CORRECTIONS_FILE`
  （纠错词表 JSON，默认 `config/asr_corrections.json`）、`SPEAKER_MAX_SPEAKERS_PRESS`
  （发布会说话人上限，默认 `12`；普通会议仍用 `SPEAKER_MAX_SPEAKERS`，默认 `6`）。

统一响应约定：JSON 接口都在响应体里带 `code`、`message`，业务数据放在 `data`。
`code` 与 HTTP 状态码一致（200 成功 / 400 参数错误 / 404 资源不存在 / 413 文件过大 / 500 服务异常）。

---

## 目录

1. [健康检查](#1-健康检查)
2. [语音转写分析（第三方集成）](#2-语音转写分析第三方集成)
3. [会议管理](#3-会议管理)
4. [实时转写（Socket.IO）](#4-实时转写socketio)
5. [知识库管理](#5-知识库管理)
6. [合规检查与自测](#6-合规检查与自测)
7. [评分权重](#7-评分权重)
8. [系统信息](#8-系统信息)
9. [报告生成](#9-报告生成)

---

## 1. 健康检查

### 1.1 服务状态

```
GET /api/health
```

```json
{
  "status": "ok",
  "message": "API service is running",
  "models": {
    "funasr_asr": "D:\\...\\models\\funasr\\iic--speech_paraformer-large...",
    "funasr_vad": "D:\\...\\models\\funasr\\iic--speech_fsmn_vad...",
    "funasr_punc": "D:\\...\\models\\funasr\\iic--punc_ct-transformer...",
    "embedding_model": true,
    "summary_model": true,
    "ready": true
  }
}
```

### 1.2 版本与时间

```
GET /api/v1/health
```

```json
{
  "code": 200,
  "message": "服务正常运行",
  "data": { "timestamp": "2026-10-08T18:00:00", "version": "1.0.0" }
}
```

---

## 2. 语音转写分析（第三方集成）

### 2.1 音频转写与分析（核心接口）

```
POST /api/v1/transcribe
```

**Content-Type**：`multipart/form-data` 或 `application/json`

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `audio` | File | 二选一 | - | 音频文件（表单字段名固定为 `audio`） |
| `audio_base64` | String | 二选一 | - | Base64 编码音频；也支持 `data:audio/wav;base64,...` 前缀 |
| `language` | String | 否 | `zh` | 支持 `zh` `en` `ja` `ko` `fr` `de` `es` `ru` `ar` `pt` |
| `enable_compliance` | Boolean | 否 | `true` | 是否做合规比对（需要知识库中已有启用条目） |
| `enable_diarization` | Boolean | 否 | `false` | 是否做说话人分离（开启后耗时增加，但可得到「谁说了什么」） |

布尔值接受 `true/false`、`1/0`、`yes/no`、`on/off`。
支持格式：`wav` `mp3` `ogg` `flac` `m4a` `webm` `mp4` `aac`；文件小于 1KB 会被拒绝。

**示例**

```bash
# 文件上传
curl -X POST http://127.0.0.1:5001/api/v1/transcribe \
  -F "audio=@meeting.mp3" \
  -F "enable_diarization=true"

# Base64 方式
curl -X POST http://127.0.0.1:5001/api/v1/transcribe \
  -H "Content-Type: application/json" \
  -d '{"audio_base64":"<base64>","language":"zh","enable_compliance":true}'
```

```python
import requests

with open('meeting.mp3', 'rb') as fh:
    resp = requests.post(
        'http://127.0.0.1:5001/api/v1/transcribe',
        files={'audio': ('meeting.mp3', fh, 'audio/mpeg')},
        data={'enable_diarization': 'true'},
        timeout=1800,
    )
print(resp.json())
```

**成功响应**（`code=200`）：

```json
{
  "code": 200,
  "message": "成功",
  "data": {
    "text": "各位同事，大家好。今天我们召开产品销售培训会议。",
    "transcriptions": [
      {
        "speaker": "SPEAKER_00",
        "text": "各位同事，大家好。",
        "start_time": 0.0,
        "end_time": 2.06,
        "confidence": 1.0
      }
    ],
    "segments": [
      { "text": "各位同事，大家好。", "start": 0.0, "end": 2.06, "confidence": 1.0 }
    ],
    "keywords": [
      { "word": "风险等级", "frequency": 2, "score": 0.2292 }
    ],
    "topics": [
      { "topic": "合规审查", "score": 0.72, "semantic_score": 0.68, "keyword_score": 0.9 }
    ],
    "summary": "本次会议围绕合规审查展开讨论，涉及风险等级、投资限制等核心内容。……",
    "sentiment": {
      "sentiment": "neutral",
      "score": 0.5,
      "positive_score": 0.5,
      "negative_score": 0.5
    },
    "action_items": [
      {
        "task": "提交整改报告", "owner": "各部门", "owner_source": "explicit",
        "deadline": "本周五", "speaker": "SPEAKER_00", "time": 12.5,
        "evidence": "请各部门必须在本周五之前提交整改报告。"
      }
    ],
    "decisions": [
      {
        "text": "下周组织一次全员合规培训", "speaker": "SPEAKER_01", "time": 31.2,
        "evidence": "会议决定下周组织一次全员合规培训。"
      }
    ],
    "audio_quality": {
      "noise_reduction": 44.51,
      "snr_before": 34.43,
      "snr_after": 67.23,
      "improvement": 32.8
    },
    "compliance_report": {
      "total_score": 66.47,
      "score_level": "合格",
      "components": {
        "semantic_similarity": 21.2,
        "point_coverage": 12.72,
        "risk_detection": 14.0,
        "keyword_matching": 0.0
      },
      "covered_points": ["风险告知义务"],
      "missing_points": ["投资者风险测评", "风险等级匹配"],
      "risk_keywords_found": ["保本保收益"],
      "risk_time_markers": [
        {
          "keyword": "保本保收益",
          "category": "金融销售风险关键词",
          "start_time": 12.48,
          "end_time": 14.83,
          "text": "请向客户明确说明。",
          "severity": "low"
        }
      ],
      "point_time_markers": [
        {
          "point": "风险告知义务",
          "keyword": "风险告知",
          "source": "理财销售必传要点",
          "start_time": 23.57,
          "end_time": 25.84,
          "text": "关于业绩提醒义务。"
        }
      ],
      "matched_keywords": ["风险"],
      "suggestions": ["以下必传要点未覆盖：投资者风险测评, 风险等级匹配"]
    },
    "speaker_segments": [
      { "speaker": "SPEAKER_00", "start": 0.0, "end": 6.09 },
      { "speaker": "SPEAKER_01", "start": 6.79, "end": 10.91 }
    ],
    "duration": 47.72,
    "language": "zh"
  }
}
```

**字段说明**

| 字段 | 说明 |
| --- | --- |
| `text` | 全文转写（已恢复标点） |
| `transcriptions` | 分句结果，含说话人与起止时间；未开启说话人分离时 `speaker` 统一为 `SPEAKER_00` |
| `segments` | 与 `transcriptions` 对应的分句时间轴（无说话人字段） |
| `compliance_report` | 合规比对结果；未开启合规检查或知识库为空时为 `null` |
| `risk_time_markers` | 风险内容出现的**音视频时间节点**，用于回溯核查 |
| `compliance_report.applicable` | `false` 表示本次会议场景不适用当前合规知识库（如新闻发布会/记者会），未评分 |
| `compliance_report.scenario` / `scenario_label` | 场景键（`press`/`finance`/`general`）与中文标签 |

> **不适用场景**：识别为新闻发布会/记者会的会议不套用金融/保险合规知识库，`compliance_report`
> 中 `applicable=false`、`total_score=null`、`score_level="不适用"`、`components={}`，
> `suggestions` 说明原因；企业产品发布会（`scenario=finance`）仍照常评分。
> `ComplianceReport.to_dict()` 的 `total_score` 对空分数返回 `null`。
| `point_time_markers` | 必传要点被覆盖的时间节点 |
| `action_items` | 待办事项：结构化条目 `{task, owner, owner_source, deadline, speaker, time, evidence}`；`owner` 优先取显式人名，否则取说话人；`owner_source` 为 `explicit`/`speaker`。历史记录中仍可能是字符串，兼容读取 |
| `decisions` | 决议结论：结构化条目 `{text, speaker, time, evidence}`；历史记录中仍可能是字符串 |

**常见错误响应**

```json
{ "code": 400, "message": "请提供音频文件或Base64编码的音频数据" }
{ "code": 400, "message": "不支持的音频格式，支持：aac, flac, m4a, mp3, mp4, ogg, wav, webm" }
{ "code": 400, "message": "audio_base64 不是有效的 Base64 数据" }
{ "code": 413, "message": "上传文件过大，最大允许 256MB" }
{ "code": 500, "message": "转写失败，请查看服务器日志" }
```

---

## 3. 会议管理

### 3.1 获取会议列表

```
GET /api/meetings
```

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `page` | Integer | 否 | 1 | 页码 |
| `page_size` | Integer | 否 | 10 | 每页数量（上限 100） |
| `status` | String | 否 | - | `processing` / `finished` / `failed` |
| `min_score` | Float | 否 | - | 合规评分下限 |
| `max_score` | Float | 否 | - | 合规评分上限 |
| `start_date` | String | 否 | - | 起始日期 `YYYY-MM-DD` |
| `end_date` | String | 否 | - | 结束日期 `YYYY-MM-DD`（含当天） |
| `include_compliance` | Boolean | 否 | `false` | 是否附带合规摘要 `compliance_summary`（报表页用） |

```json
{
  "code": 200,
  "data": [
    {
      "id": 85, "title": "未命名会议", "date": "2026-10-08T17:20:00",
      "duration": 70, "status": "finished", "audio_path": "uploads/xxx_original.m4a",
      "total_score": 71.55, "score_level": "合格",
      "summary": "……", "keywords": [], "topics": [],
      "sentiment": {}, "action_items": [], "decisions": [],
      "audio_quality": { "noise_reduction": 44.5, "snr_before": 34.4,
                         "snr_after": 67.2, "improvement": 32.8 },
      "compliance_summary": {
        "missing_points_count": 4, "risk_keywords_count": 1,
        "suggestions_count": 2, "first_suggestion": "会议内容与政策要求差距较大，建议重新传达"
      },
      "created_at": "2026-10-08T17:20:00"
    }
  ],
  "total": 70, "page": 1, "page_size": 10
}
```

`audio_quality` 与 `compliance_summary` 均可能为 `null`
（未做预处理 / 该会议没有合规报告）。`compliance_summary` 仅在
`include_compliance=true` 时出现，一次查询带出整页的合规摘要，避免前端逐条请求。

### 3.2 上传音频并分析

```
POST /api/meetings
Content-Type: multipart/form-data
```

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `audio_file` | File | 是 | - | 音频文件（表单字段名固定为 `audio_file`） |
| `meeting_title` | String | 否 | 未命名会议 | 会议标题 |
| `enable_diarization` | Boolean | 否 | `true` | 是否做说话人分离 |
| `enable_compliance` | Boolean | 否 | `true` | 是否做合规比对 |

```json
{ "code": 200, "message": "分析已开始", "meeting_id": 86 }
```

分析在后台异步执行，用 3.3 查进度，或用 Socket.IO 的 `analysis_progress` 事件。

### 3.3 查询分析进度

```
GET /api/meetings/{meeting_id}/progress
```

```json
{ "code": 200, "data": { "progress": 55, "message": "正在提取关键词..." } }
```

`progress` 为 `-1` 表示分析失败，`message` 含失败原因。

排队时返回 `status: "queued"`、`queue_position`（在等待队列中的第几位）与 `queue_ahead`
（前方还有几场，含正在跑的那场）；排队不计入分析超时。

### 3.4 获取会议详情

```
GET /api/meetings/{meeting_id}
```

```json
{
  "code": 200,
  "data": {
    "id": 86, "title": "未命名会议", "duration": 44,
    "status": "finished", "total_score": 66.47, "score_level": "合格",
    "summary": "……", "keywords": [], "topics": [], "sentiment": {},
    "action_items": [
      {"task": "提交整改报告", "owner": "各部门", "owner_source": "explicit",
       "deadline": "本周五", "speaker": "SPEAKER_00", "time": 12.5, "evidence": "……"}
    ],
    "decisions": [
      {"text": "下周组织一次全员合规培训", "speaker": "SPEAKER_01", "time": 31.2, "evidence": "……"}
    ],
    "transcriptions": [
      { "id": 1, "speaker": "SPEAKER_00", "text": "……",
        "start_time": 0.0, "end_time": 2.06, "confidence": 1.0, "language": "zh" }
    ],
    "speaker_names": {"SPEAKER_01": "王经理"},
    "minutes_confirmed_at": "2026-12-23T09:40:00",
    "extract_pending": false,
    "compliance_report": { "total_score": 66.47, "score_level": "合格", "detailed_scores": {}, "……": "……" }
  }
}
```

- `speaker_names`：说话人改名映射（未改名时为 `{}`），纪要正文与要点/要求里的说话人、
  `负责人` 会按它显示为「名字（SPEAKER_xx）」；
- `minutes_confirmed_at`：纪要要点人工确认的时间，未确认为 `null`；
- `extract_pending`：是否正在后台用 Qwen 抽取决定/要求（不落库，重启后归 false）；
- `decisions` / `action_items` 条目除 `task/text`、`owner`、`deadline`、`speaker`、`time`、
  `evidence` 外，人工改过的条目还可能带 `human_edited: true`，AI 抽取的带
  `source: "qwen"`。

### 3.5 更新会议信息

```
PUT /api/meetings/{meeting_id}
Content-Type: application/json
```

可传 `title`、`summary`、`total_score`、`location`、`host`、`recorder`，以及
纪要要点相关的字段。请求体不是 JSON 对象时返回 400。

| 字段 | 说明 |
| --- | --- |
| `decisions` | 决定列表，对象数组或 JSON 字符串；每项至少带非空的 `text`（≤200 字），最多 8 条；也可带 `speaker`、`time`、`evidence`、`source`；保存后自动标记 `human_edited: true` |
| `action_items` | 要求列表；每项至少带非空的 `task`（≤200 字），`owner`、`deadline` 各 ≤60 字，最多 10 条；保存后自动标记 `human_edited: true` |
| `speaker_names` | 说话人改名映射对象或 JSON 字符串，最多 50 项；键必须是 `SPEAKER_数字`（如 `SPEAKER_01`），值去空白后最多 30 字，空值忽略 |
| `minutes_confirmed` | `true` 记下确认时间；`false` 取消确认。两者都不传但改了上面任一字段时，旧的人工确认自动作废（需重新确认） |

改了 `decisions` / `action_items` / `speaker_names` 或上述会议信息后，服务会立刻重写
该会议的纪要/概要/全文三份文档（失败只记日志，接口仍返回 200）。

### 3.6 删除会议

```
DELETE /api/meetings/{meeting_id}
```

删除会议记录、转写、合规报告，并清理上传目录中的原始与预处理音频文件。

### 3.7 参会人数与发言分布

```
GET /api/meetings/{meeting_id}/participants
```

```json
{
  "code": 200,
  "data": {
    "participant_count": 2,
    "distribution": {
      "SPEAKER_00": { "duration": 24.1, "count": 9, "percentage": 54.8, "segments": [] },
      "SPEAKER_01": { "duration": 19.9, "count": 9, "percentage": 45.2, "segments": [] }
    }
  }
}
```

### 3.8 重新分析会议

```
POST /api/meetings/{meeting_id}/reanalyze
```

用该会议保存的原始音频重新走一遍完整分析（转写 / 说话人分离 / 摘要 / 合规）。
旧转写与合规结果会被清空，分析期间会议状态为 `processing`，完成后重新写入。
适合「分析失败」或服务中断后恢复成 `failed` 的会议（页面历史列表与详情弹窗的
「重新分析」按钮即调用本接口）。

```json
{
  "code": 200,
  "message": "已开始重新分析",
  "data": { "meeting_id": 12, "status": "processing" }
}
```

- 会议正在分析中：`409`（`该会议正在分析中，请等待完成后再试`）
- 原始音频文件不存在：`409`（`原始音频文件不存在，无法重新分析（可能已被清理或移动）`）
- 会议不存在：`404`

### 3.9 重新抽取纪要要点（Qwen，受约束）

```
POST /api/meetings/{meeting_id}/extract
```

把该会议已入库的转写分句编号后交给本地 Qwen 重新抽取决定/要求/负责人，立即返回
（后台线程执行；CPU 上分钟级会议约 2~4 分钟）。完成后与既有条目去重合并、写库并
刷新会议文档；状态可通过 `GET /api/meetings/{id}` 的 `extract_pending` 查看，
本机同一时刻只跑一个抽取任务（`minutes_extractor` 内有锁 + pending 集合）。

```json
{
  "code": 200,
  "message": "已开始用 AI 重新抽取要点（约 2~4 分钟）",
  "data": { "meeting_id": 104, "extract_pending": true }
}
```

模型只看候选句（线索词 + 前后各 1 句上下文），按 1800 字 / 最多 12 块覆盖整场
（`EXTRACT_MAX_CHUNKS`、`EXTRACT_CHUNK_CHARS` 可调）。模型输出受以下约束，校验不过的条目直接丢弃；
某一类模型成功返回时以校验后的结果替换该类机器条目（人工改过的带 `human_edited`、
已确认的会议不覆盖；全部块都解析失败时本次不改动原要点）：

- `source` 必须是内容依据的那一行行号；缺失/越界时在全部句子里找最贴合、且内容对得上原文的一行；
- 内容与原文的字覆盖率需 ≥ 0.55，原文里的数字（60% → 40%）与中文时间/数量说法
  （下周三、两周…）必须原样出现在依据里；
- 疑问句（？、吗/呢结尾、有没有、是否、能不能…）不算决定或要求；
- **语义门（2026-12-24 新增，2026-12-25 二次收紧）**：依据句本身不像决定/要求的一律丢弃——决定句必须含拍板词
  （决定/定了/原则同意/审议通过/批准/就按…）或“由王经理负责…”的明确分派；要求句必须有
  “必须/务必/请…”这类强要求、明确分派或当场承诺（“我这边周五可以出…”）；
  业绩汇报（“顺利完成…投产”“荣获…奖项”）、政策解读、问答串场（“下面我来回答第二个
  问题”“我来回答折旧的问题”）、看到/了解到、可能/争取/希望这类意向都不算；
  “尽快”不再单独算强要求；承诺要求主语（我/我们/咱们/你/大家）后 10 字内、不跨逗号的
  同一小句里出现“可以/会/能/必须/需要/应该/一定/负责…”或“提交/完成/出/做/跟进/对接/
  推进…”等认领动作，且排除“在推进 / 争取完成 / 希望完成”这种进行时与意向（“由我负责
  对接”算承诺）；用 115 真实样本做的第 3 轮整场重跑为 0 条决定、0 条要求（丢弃 18 条）；
  2026-12-25 再补负向前瞻：`定了/定下来/定好/定一下` 排除前字 `奠/规/制/约/固`（“奠定了”
  不算拍板）、`批准` 排除 `未/不/待`、`同意` 排除 `未/不`；政府发布会 116 场实测中唯一
  误抽的“奠定了坚实的基础”已清掉，`tests/test_minutes_extraction.py` 98/98 通过；
- `owner` 仅接受原文里“由/请/交给/交由/安排 + 人名”或句首/标点后的“王经理负责 / 李总牵头”
  这类指派（人名需通过机构/普通词过滤，如“省级价格主管部门”“其中施工”不算），或该句
  发言人本人的当场承诺（“我这边周五可以出…”→ `SPEAKER_xx`；别的 `SPEAKER_xx` 编号只是
  模型猜测，不认）；`deadline` 必须是原文连续出现且带时间线索的说法（“60个月”这类纯工期不算）；
- 与已有条目字面相似度 ≥ 0.5 视为重复，仅补齐缺失的依据字段；已有条目带
  `human_edited` 或会议已 `minutes_confirmed` 时不再自动改动。

- 会议尚未分析完成：`409`（`会议尚未分析完成，暂不能抽取要点`）
- 纪要要点已人工确认：`409`（`纪要要点已人工确认；如需重新抽取，请先编辑并仅保存一次（取消确认）`）
- 没有转写内容：`400`（`会议没有可用的转写内容`）
- 会议不存在：`404`
- 已有一个抽取任务在跑时再次调用：返回 `200`，`message` 为 `AI 正在抽取中，请稍候`（`extract_pending` 仍为 `true`）

### 3.10 分析队列快照

```
GET /api/analysis-queue
```

返回当前分析队列快照：`max_concurrent`（并发上限）、`running`（运行中，每项 `label` 如
`meeting-115`/`realtime-<sid>`、`elapsed` 运行秒数）、`pending`（等待中，每项 `label`、
`position` 等待队列第几位、`ahead` 前方场数）。上传分析、重新分析、实时录音停止后的整段
重识别共用这个 FIFO 队列，并发上限为 `ANALYSIS_MAX_CONCURRENT`（默认 1）。

```json
{
  "code": 200,
  "data": {
    "max_concurrent": 1,
    "running": [{"meeting": null, "label": "meeting-115", "elapsed": 42.1}],
    "pending": [{"label": "meeting-116", "position": 1, "ahead": 1}]
  }
}
```

---

## 4. 实时转写

内置 Web 页面使用 **HTTP 分块上传 + 轮询**，不依赖 socket.io 的浏览器客户端
（客户端脚本只能从 CDN 加载，离线环境会加载失败；服务端仍保留 Socket.IO 事件，
见 4.3，供已有第三方客户端使用）。

### 4.1 HTTP 接口（页面使用，推荐）

音频要求：**16bit 单声道 PCM**，Base64 编码。采样率由调用方在 `start` 时上报，
后端内部重采样到 16kHz 识别，因此 44.1k/48k 采集也能正确工作。

**开始会话**

```
POST /api/realtime/start
Content-Type: application/json

{ "language": "zh", "sample_rate": 16000, "meeting_title": "实时会议",
  "enable_compliance": true, "hotwords": ["风险等级", "录音录像"] }
```

```json
{ "code": 200, "message": "会话已开始",
  "data": { "session_id": "…", "language": "zh", "sample_rate": 16000,
            "meeting_title": "实时会议", "compliance_enabled": true } }
```

**推送音频块**

```
POST /api/realtime/chunk
Content-Type: application/json

{ "session_id": "…", "audio": "<base64 PCM>" }
```

```json
{ "code": 200, "data": { "accepted": true } }
```

建议每 0.3~1 秒推送一块（页面实现为每 500ms 汇总一次）。该接口**入队即返回**：
识别由后台线程按到达顺序完成，不再在请求里等识别，因此识别慢也不会堵住后续上传。
`data` 为 `{"accepted": true}` 表示已入队；空块返回 `{"accepted": false, "reason": "empty"}`，
会话已关闭返回 `{"accepted": false, "reason": "closed"}`；队列满（默认 600 块）返回 500。
**识别结果不再随 chunk 响应返回**，请通过下面的 `result` 接口取实时快照。会话不存在时返回 404。

**停止并转分析**

```
POST /api/realtime/stop
{ "session_id": "…" }
```

```json
{ "code": 200, "message": "已停止，正在分析",
  "data": { "audio_file": "uploads/…_realtime.wav", "audio_duration": 44.02,
            "text": "…", "transcriptions": [ { "speaker": "SPEAKER_00", "text": "…",
            "start_time": 0.0, "end_time": 2.06 } ], "meeting_title": "实时会议" } }
```

> 返回的 `text` / `transcriptions` 是**实时阶段的文本**（边说边出的中间结果）。
> 停止后会保存整段录音并按文件链路**重新识别一遍**，最终的会议记录、摘要与
> 合规报告都以重转写结果为准（长单元识别更准）；重转写失败才退回实时文本。
> 因此轮询到的 `result.text` 可能比这里返回的文本更好，属预期行为。

**轮询结果**

```
GET /api/realtime/result/{session_id}
```

```json
{ "code": 200, "data": {
    "status": "recording | analyzing | done | failed",
    "progress": 100, "message": "分析完成", "meeting_id": 86,
    "live": { "history": [ { "text": "…", "start": 0.0, "end": 2.1,
                             "speaker": "SPEAKER_00", "confidence": 1.0 } ],
              "partial": { "text": "正在说的这句…", "start": 12.4, "end": 14.0 },
              "compliance": [ { "has_risk": true, "risk_keywords": ["保本保收益"] } ],
              "audio_seconds": 14.2 },
    "result": { "text": "…", "transcriptions": [], "summary": "…", "keywords": [],
                "topics": [], "sentiment": {}, "action_items": [], "decisions": [],
                "compliance_report": {}, "audio_quality": {} } } }
```

- 全程没有有效语音时 `status` 为 `failed`，`meeting_id` 为 `null`，不会产生空会议记录
- 结果保留 1 小时，过期后返回 404
- `result` 仅在 `status=done` 时非空
- 仅 `status=recording` 时带 `live`（实时快照，供页面每 0.8 秒轮询刷新）：
  `history` 是已定稿分句（含最新说话人标注），`partial` 是“识别中”预览
  （只取缓冲尾部最多 6 秒、默认每 1.2 秒更新一次，**不写入分句历史、不参与合规与入库**，
  没有语音或缓冲不足时为 `null`），`compliance` 是实时合规告警累计，`audio_seconds` 是已录时长。
  停止时后端会先等后台识别队列把已收到的音频处理完，再用最终结果做整段重识别。

**放弃会话（页面关闭时调用）**

```
POST /api/realtime/discard
{ "session_id": "…" }
```

### 4.2 音频块事件（`transcription_result.compliance`）字段

| 字段 | 说明 |
| --- | --- |
| `has_risk` | 本段是否命中风险词 |
| `risk_keywords` | 命中的风险词名（便于直接展示） |
| `risk_items` | 明细：`keyword` / `severity` / `start_time` / `end_time` / `text`；语义补充项还带 `category`、`source`（`pattern` 规则语义 / `semantic` 话术模板）、`similarity`、`matched_template` |
| `covered_points` | 本段覆盖到的必传要点：`point` / `keyword` / `start_time` / `end_time`；语义覆盖项还带 `source: "semantic"` 与 `similarity`（与“标题：要点”参照向量的余弦，阈值默认 0.60） |
| `start_time` / `end_time` | 本段文本的时间范围 |

实时语义补充只在向量模型（bge-small-zh-v1.5）可用且 `REALTIME_SEMANTIC_ENABLED=true` 时启用；
风险话术模板阈值默认 0.80，否定/免责/风险提示句不会按语义模板误报；模型不可用时退回关键词 + 规则。

### 4.3 Socket.IO 事件（兼容保留）

| 事件 | 方向 | 载荷 |
| --- | --- | --- |
| `start_transcription` | 客户端 → 服务端 | `{language, enable_compliance, meeting_title, hotwords}` |
| `transcription_started` | 服务端 → 客户端 | `{status, language, compliance_enabled, meeting_title}` |
| `audio_chunk` | 客户端 → 服务端 | `{audio: "<base64>"}` |
| `transcription_result` | 服务端 → 客户端 | `{text, segments, compliance, is_final}` |
| `stop_transcription` | 客户端 → 服务端 | - |
| `transcription_stopped` | 服务端 → 客户端 | `{audio_file, audio_duration, text}` |
| `realtime_analysis_progress` | 服务端 → 客户端 | `{progress, message}`（`-1` 为失败） |
| `transcription_final` | 服务端 → 客户端 | 完整分析结果 + `meeting_id` |
| `error` | 服务端 → 客户端 | `{message}` |

> 注意：Socket.IO 需要客户端库，离线环境下请使用上面的 HTTP 接口。

---

## 5. 知识库管理

### 5.1 获取列表

```
GET /api/knowledge-base?page=1&page_size=10&item_type=policy
```

`item_type` 可选 `policy`（政策）、`meeting_spirit`（会议精神）、`key_points` / `required`（必传要点）、`risk_keywords` / `forbidden`（风险词）。

```json
{
  "code": 200,
  "data": [
    { "id": 3, "title": "理财销售必传要点", "content": "……", "item_type": "key_points",
      "keywords": ["风险测评", "适当性"], "required_points": ["投资者风险测评"],
      "status": "active", "created_at": "2026-07-09T16:00:00", "updated_at": null }
  ],
  "total": 8
}
```

### 5.2 获取单条

```
GET /api/knowledge-base/{item_id}
```

### 5.3 新增条目

```
POST /api/knowledge-base
Content-Type: application/json
```

| 参数名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `title` | String | 是 | 标题 |
| `content` | String | 是 | 内容 |
| `item_type` | String | 否 | 默认 `policy` |
| `keywords` | Array | 否 | 关键词列表 |
| `required_points` | Array | 否 | 必传要点列表 |

### 5.4 上传政策文件自动解析

```
POST /api/knowledge-base
Content-Type: multipart/form-data
```

| 参数名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `file` | File | 是 | 支持 `.txt` `.pdf` `.docx` `.doc` |
| `item_type` | String | 否 | 默认 `policy` |

```json
{
  "code": 200, "message": "上传成功",
  "data": { "id": 9, "title": "……" },
  "parsed": { "title": "……", "keywords": [], "required_points": [], "content_length": 1200 }
}
```

### 5.5 更新 / 删除 / 搜索

```
PUT    /api/knowledge-base/{item_id}     # 可改 title/content/item_type/keywords/required_points/status
DELETE /api/knowledge-base/{item_id}
GET    /api/knowledge-base/search?q=风险
```

---

## 6. 合规检查与自测

### 6.1 获取会议合规报告

```
GET /api/meetings/{meeting_id}/compliance
```

```json
{
  "code": 200,
  "data": {
    "id": 12, "meeting_id": 86, "total_score": 66.47, "score_level": "合格",
    "detailed_scores": { "semantic_similarity": 21.2, "point_coverage": 12.72,
                         "risk_detection": 14.0, "keyword_matching": 0.0 },
    "missing_points": ["投资者风险测评", "风险等级匹配"],
    "risk_keywords": ["保本保收益"],
    "risk_time_markers": [], "point_time_markers": [],
    "matched_keywords": [], "suggestions": [],
    "created_at": "2026-10-08T18:00:00"
  }
}
```

不存在时返回 404。

### 6.2 文本合规自测（调试知识库配置用）

```
POST /api/meetings/test-analyze
Content-Type: application/json
```

```json
{ "text": "本产品保本保收益，绝对安全。" }
```

可选传 `title`（会议标题，用于场景识别；标题含「新闻发布会/新闻办/记者会」等会判为发布会）与
`score_weights` 覆盖本次权重。返回与 `compliance_report` 相同的字段，并额外包含
`applicable`（bool）、`scenario`、`scenario_label`；发布会场景 `total_score=null`、
`score_level="不适用"`，不套用要点模板。

### 6.3 文本摘要自测

> 说明（2026-12-25）：长会议（转写 > 1600 字）的正式分析/后台改写会先尝试“抽象式摘要”——
> 用标题、分章标题、覆盖要点、答记者问问题让 Qwen 改写为一段书面摘要，并经事实门
> （机构名/数字/时间/评价词/口语）核对；不过门自动回落“证据式摘要”（逐句原文摘录），
> 再不行退回抽取式。本自测接口对短文本仍走原单次摘要逻辑。详见技术文档 11.16。

```
POST /api/meetings/test-summary
Content-Type: application/json
```

```json
{ "text": "会议决定下周开展合规培训，请各部门落实整改。" }
```

```json
{
  "code": 200,
  "data": {
    "summary": "……",
    "keywords": [], "topics": [], "sentiment": {},
    "action_items": [
      {"task": "落实整改", "owner": "各部门", "owner_source": "explicit",
       "deadline": "", "speaker": "SPEAKER_00", "time": 0, "evidence": "……"}
    ],
    "decisions": [
      {"text": "下周开展合规培训", "speaker": "SPEAKER_00", "time": 0, "evidence": "……"}
    ]
  }
}
```

---

## 7. 评分权重

### 7.1 获取权重

```
GET /api/score-weights
```

```json
{
  "code": 200,
  "data": [
    { "weight_name": "semantic_similarity", "weight_value": 40, "description": null },
    { "weight_name": "point_coverage", "weight_value": 30, "description": null },
    { "weight_name": "risk_detection", "weight_value": 20, "description": null },
    { "weight_name": "keyword_matching", "weight_value": 10, "description": null }
  ]
}
```

### 7.2 更新权重

```
PUT /api/score-weights
Content-Type: application/json
```

```json
{ "semantic_similarity": 40, "point_coverage": 30, "risk_detection": 20, "keyword_matching": 10 }
```

未提供的项保持原值；不存在的项会被创建。

---

## 8. 系统信息

| 接口 | 说明 |
| --- | --- |
| `GET /api/languages` | 支持的语言（返回 `code -> 名称` 映射） |
| `GET /api/topics` | 主题候选列表 |
| `GET /api/risk-keywords` | 默认风险关键词列表 |
| `GET /api/hardware/status` | 麦克风/扬声器/摄像头检测（无设备或未安装 OpenCV 时字段会标记为不可用） |
| `GET /api/meeting-status` | 采集 5 秒音频，返回当前环境音量（dB）与是否检测到语音 |

---

## 9. 报告生成

### 9.1 会议纪要报告

```
GET /api/reports/meeting-summary/{meeting_id}
```

返回 `text/html`：会议基本信息、参会人数、摘要、关键词、主题、待办事项、决议结论、
合规评分、风险关键词与遗漏要点、改进建议。

> 生成到 `records/<年-月>/<日期_标题_id>/会议纪要.md` 的文档自 2026-12-25 起：长会议
> 正文为「一、会议摘要 → 二、会议内容（按主题分章，每章 2~4 条带时间的要点）→
> （培训要求）→ 会议决定 → 会议要求 → N、问答回顾（发布会/答记者问：问+答要点）」，
> 章号按实际出现的章节连续编号；短会议（转写不足 300 字或无可用结构）保持旧版式
> （摘要 + 决定/要求表 + 附：讨论要点）。有分章/问答时不再重复输出「附：讨论要点」，
> 文末保留「附：合规检查结果」。相关模块 `modules/minutes_outline.py`。
>
> 自 2026-12-25 起：分章要点先由 `modules/outline_rewriter.py` 用 Qwen 按章改写（每章 2~4 条、
> 每条 15~80 字、带 `evidence` 原文摘录），再经与摘要相同的证据核对（摘录须能在该章原文定位、
> 要点中的数字/时刻/单位须出现在摘录片段里），通过后存入 `meeting.minutes_outline`，
> `build_minutes_document` 按章套用并把文末说明改为「分章要点由模型依据转写原文改写并经原文核对」；
> 未通过核对的章退回抽取版。抽取版整句 ≤120 字不再按 72 字硬切，且排除「上升到第二问…」这类串场句。

### 9.2 合规趋势报告

```
GET /api/reports/compliance-trend
```

返回 `text/html`：会议场次、平均分、分数分布（优秀/良好/合格/不合格）、
风险项统计与改进建议。无已完成的会议时返回 404。

### 9.3 周期报表（日报/周报/月报）

```
GET /api/reports/periodic?period=day|week|month
```

`period` 缺省为 `week`，非法值返回 400。返回 `text/html`：按日/周（以周一为桶）/
月汇总每个周期的会议场次、平均合规评分、平均时长、风险项数、遗漏要点数、
发言人数（音频侧按说话人统计，不等同于视频画面识别的人头数），并附总体统计与
改进建议。无已完成的会议时返回 404。

---

## 10. 数据库后端接口（v2，2026-12-24）

> 鉴权：默认 `AUTH_REQUIRED=false`（全部接口免登录，与旧版一致）。设为 `true` 后，除
> `GET /api/health` 与 `POST /api/auth/login` 外的 `/api/*` 都需要登录：
> 请求头 `Authorization: Bearer <token>`，或登录时下发的 HttpOnly Cookie
> `voice_reco_token`。未登录返回 401，权限不足返回 403。
> 角色：`admin`（全部）/ `manager`（业务接口可写，用户管理仅 admin）/ `viewer`（只读）。
> 分页参数统一 `page` / `page_size`，返回 `data / total / page / page_size`。

### 10.1 认证

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/auth/login` | 请求体 `{"username","password"}`；成功返回 `token`、`expires_at`、`user`、`auth_required`，并写入 Cookie；账号停用返回 403 |
| POST | `/api/auth/logout` | 吊销当前 token 并清 Cookie |
| GET | `/api/auth/me` | 返回登录状态、当前用户（未登录为 null）与可选角色 |
| POST | `/api/auth/change-password` | `{"old_password","new_password"}`；改密后其它设备的会话全部失效 |

### 10.2 用户与组织（需要 admin，查看类除外）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET/POST | `/api/users` | 用户列表（`keyword`、`role` 筛选）/ 新建用户（`username` 3~32 位字母数字下划线点短横线、密码≥6 位、`role`、`display_name`、`department_id`、`is_active`）；重名 409 |
| PUT/DELETE | `/api/users/<id>` | 修改显示名 / 角色 / 部门 / 启用状态 / 密码；不能停用自己、不能降级或删除最后一个启用中的 admin（400） |
| GET/POST | `/api/departments` | 部门列表（含 `meeting_count`）/ 新建（`name` 唯一） |
| PUT/DELETE | `/api/departments/<id>` | 修改 / 删除；部门下还有会议时返回 409 |
| GET/POST | `/api/rooms` | 会议室列表 / 新建（`name`、`location`、`department_id`、`capacity`） |
| PUT/DELETE | `/api/rooms/<id>` | 修改 / 删除 |

### 10.3 会议说话人 / 结构化要点 / 风险

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/meetings/<id>/speakers` | 该场会议发言统计：`label`、`display_name`、`talk_seconds`、`segment_count`、`is_present`、`participant_count`（应到）、`attendance_count`（实到，可空） |
| PUT | `/api/meetings/<id>/speakers` | 改名 / 标记实到 / 填人数：`{"speakers":[{"label","display_name","is_present"}],"ignored_labels":["SPEAKER_02"],"participant_count":8,"attendance_count":6}`；`participant_count`、`attendance_count` 需为 0~1000 整数 |
| GET/POST | `/api/meetings/<id>/items` | 该场会议决定 / 行动项列表 / 新增一条（`item_type`: `decision`/`action`，可带 `content`、`owner`、`deadline`、`evidence_time`、`evidence_text`；`source=manual`，状态待确认） |
| GET | `/api/items` | 跨会议查询要点：`type`（decision/action）、`owner`、`status`、`department_id`、`meeting_id`、`keyword` 等筛选 |
| PUT/DELETE | `/api/items/<id>` | 编辑内容 / 负责人 / 截止时间 / 状态（`confirmed` 置为已确认，`pending` 取消确认）；写回 `meeting.decisions` / `meeting.action_items` 并记录 `human_edited`；删除同理 |
| GET | `/api/meetings/<id>/risks` | 该场会议风险与提醒列表（`keyword`、`category`、`severity`、`start_time`、`end_time`、`advisory`、`evidence_text`） |
| GET | `/api/risks` | 跨会议查询风险：`keyword`、`severity`、`advisory`、`department_id`、日期范围、`meeting_id` 等筛选 |

### 10.4 设置 / 任务流水 / 审计 / 报表存档

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/settings` | 当前设置：`data_retention_days`（0=永久）、`analysis_max_concurrent` 等 |
| PUT | `/api/settings` | `{"settings":{"data_retention_days":30,"analysis_max_concurrent":1}}`；修改后同步刷新内存配置（保留天数下次清理生效、并发数下次启动生效）；非法值（负数、非数字）400 |
| GET | `/api/jobs` | 分析任务流水（`meeting_id`、`status`、`progress`、`started_at`、`finished_at`、`meeting_title`） |
| GET | `/api/audit-logs` | 审计日志（`action`、`entity_type`、`entity_id`、`actor_id`、`detail`、`created_at`），支持 `action`、`entity_type` 等筛选 |
| GET | `/api/reports/periodic/saved` | 已存档的日报 / 周报 / 月报列表 |
| GET | `/api/reports/periodic/saved/<id>` | 取回存档内容（含 HTML） |
| DELETE | `/api/reports/periodic/saved/<id>` | 删除存档 |
| GET | `/api/analysis-queue` | 分析队列实时快照（运行中 / 排队列表与位置） |

**会议列表新增筛选**：`GET /api/meetings` 新增 `department_id`、`room_id`（可与原 `status`、
`min_score`、`max_score`、`start_date`、`end_date`、`keyword`、`page`、`page_size` 组合）；
`PUT /api/meetings/<id>` 可修改 `department_id`、`room_id`、`attendance_count`；
`POST /api/meetings/<id>/reanalyze` 以任务队列方式重新分析（清空旧说话人 / 要点 / 风险子表后重建）。

**`advisory` 口径（2026-12-24 起）**：`compliance_risk.advisory=1` 仅表示「偏离主题」类
（提示、不扣分）；「表述不当」「风险词汇表」类为 0，参与扣分。`GET /api/risks?advisory=1`
只返回偏离主题，`advisory=0` 只返回参与扣分的风险；该口径与合规评分一致，历史数据由迁移 v7 回填。

**测试会议清理命令行**（默认预览，删除前建议先备份 `data/`、`records/`、`uploads/`）：

```
python cleanup_test_meetings.py                     # 预览标题含「并发实测」的会议（真实长会议实测类默认保留）
python cleanup_test_meetings.py --apply             # 实际清理（库内记录 + 纪要目录 + 音频）
python cleanup_test_meetings.py --ids 116,117 --apply
python cleanup_test_meetings.py --pattern 临时测试 --pattern 联调 --apply
python cleanup_test_meetings.py --pattern 真实长会议实测 --apply   # 仅当确实要清理长会议实测类时才用
```

**用户管理命令行**（首次开启 `AUTH_REQUIRED=true` 之前需先建管理员）：

```
python manage_users.py create-admin admin 你的密码 [--display-name 管理员] [--dept 技术部]
python manage_users.py reset-password admin 新密码
python manage_users.py list
```

---

## 错误码

| 错误码 | HTTP | 说明 |
| --- | --- | --- |
| 200 | 200 | 成功 |
| 400 | 400 | 请求参数错误（缺参数、格式不支持、Base64 非法、日期格式错误） |
| 401 | 401 | 未登录、token 无效或过期、用户名或密码错误 |
| 403 | 403 | 角色权限不足，或账号已停用 |
| 404 | 404 | 资源不存在（会议/知识库条目/合规报告） |
| 409 | 409 | 冲突：用户名重复、部门下仍有会议等 |
| 413 | 413 | 上传文件超过 `MAX_CONTENT_LENGTH`（默认 256MB） |
| 429 | 429 | 分析队列已满（等待中的任务达到上限） |
| 500 | 500 | 服务内部错误，详见服务器日志 |

---

## 注意事项

1. **音频限制**：单文件最大 256MB；小于 1KB 的文件会被拒绝。
2. **处理耗时**：CPU 推理，识别实时率约 0.1（10 秒音频约 1 秒）；说话人分离与摘要生成会额外增加时间。
3. **模型离线加载**：所有模型从项目 `models/` 目录本地加载，**无需联网**，也不会自动下载；
   模型缺失时识别自动降级到 Whisper，其它分析降级到规则方法。
4. **合规比对依赖知识库**：知识库中没有启用条目时 `compliance_report` 为 `null`。
5. **时间节点可用于回溯**：`risk_time_markers` / `point_time_markers` 中的 `start_time`、`end_time`
   可直接用于定位音视频片段。
