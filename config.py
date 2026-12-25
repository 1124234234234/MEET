import os
import secrets


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _csv_env(name):
    return [value.strip() for value in os.environ.get(name, '').split(',') if value.strip()]


def _env_float(name, default):
    try:
        return float(os.environ.get(name, '') or default)
    except (TypeError, ValueError):
        return float(default)

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or secrets.token_urlsafe(32)
    
    TEMPLATES_AUTO_RELOAD = True
    SEND_FILE_MAX_AGE_DEFAULT = 0
    
    DATA_FOLDER = os.path.join(BASE_DIR, 'data')
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    # 首次部署时这两个目录还不存在：SQLite 不会自己建父目录，
    # 上传接口虽会 makedirs，但库连接在更早的启动阶段就要用到 data/
    os.makedirs(DATA_FOLDER, exist_ok=True)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm', 'mp4', 'aac'}
    
    WHISPER_MODEL = os.environ.get('WHISPER_MODEL') or 'medium'
    VOICE_API_URL = os.environ.get('VOICE_API_URL', '').rstrip('/')
    VOICE_API_TIMEOUT = int(os.environ.get('VOICE_API_TIMEOUT', '1800'))
    # 是否使用大模型生成摘要（关闭后摘要退回 TextRank 抽取式，速度更快、占用更低）
    ENABLE_TEXT_MODELS = os.environ.get('ENABLE_TEXT_MODELS', 'true').lower() in {'1', 'true', 'yes'}
    # 摘要大模型的加载精度：auto（默认，沿用权重自带的 bf16，约 3GB）
    # 或 float32（约 6GB，但本机 torch 的 CPU bf16 矩阵乘是标量实现、慢 100 倍以上，
    # fp32 的预填充快 6.5 倍；只有在空闲内存 ≥8GB 时才值得开，否则会把系统逼进
    # 内存压缩反而更慢）。详见 modules/text_analyzer.py 的 QWEN_LOAD_DTYPE 注释。
    SUMMARY_MODEL_DTYPE = os.environ.get('SUMMARY_MODEL_DTYPE', 'auto')

    # 会议数据保存周期（天）：超过该天数的会议记录、转写、音频与纪要文件将被清理。
    # 0 或负数 = 永久保存（默认）。用 prune_meetings.py 执行清理，支持 --dry-run。
    DATA_RETENTION_DAYS = int(os.environ.get('DATA_RETENTION_DAYS', '0') or 0)

    # 实时转写参数（秒），可按现场对“速度/精准度”的要求调整：
    #   REALTIME_SILENCE_SECONDS        静音多久视为一句话说完（越大分句越长、越慢）
    #   REALTIME_FIRST_UNIT_SECONDS     第一段话的软目标（首句时延，小=快、上下文短）
    #   REALTIME_TARGET_UNIT_SECONDS    后续识别单元的软目标（在停顿处切）
    #   REALTIME_MAX_UNIT_SECONDS       识别单元硬上限（连续说话到此时必须出结果）
    #   REALTIME_MIN_TAIL_SECONDS       停顿切分时留给下一轮的最短尾块
    #   REALTIME_MIN_PAUSE_SECONDS      可用来切分的停顿下限
    #   REALTIME_SPEAKER_REFRESH_SECONDS 实时说话人标注的基础刷新间隔
    REALTIME_SILENCE_SECONDS = _env_float('REALTIME_SILENCE_SECONDS', 0.6)
    REALTIME_FIRST_UNIT_SECONDS = _env_float('REALTIME_FIRST_UNIT_SECONDS', 4.0)
    REALTIME_TARGET_UNIT_SECONDS = _env_float('REALTIME_TARGET_UNIT_SECONDS', 6.0)
    REALTIME_MAX_UNIT_SECONDS = _env_float('REALTIME_MAX_UNIT_SECONDS', 15.0)
    REALTIME_MIN_TAIL_SECONDS = _env_float('REALTIME_MIN_TAIL_SECONDS', 1.5)
    REALTIME_MIN_PAUSE_SECONDS = _env_float('REALTIME_MIN_PAUSE_SECONDS', 0.25)
    REALTIME_SPEAKER_REFRESH_SECONDS = _env_float('REALTIME_SPEAKER_REFRESH_SECONDS', 15.0)

    # 实时会话稳定性（长会议 / 异常退出场景）：
    #   REALTIME_SESSION_IDLE_SECONDS  录音中没有新音频超过这么久就自动清理并删除半截录音
    #                                  （默认 30 分钟；<=0 关闭自动清理）
    #   REALTIME_MAX_SESSIONS          同时存在的实时会话上限，超出拒绝新会话
    REALTIME_SESSION_IDLE_SECONDS = _env_float('REALTIME_SESSION_IDLE_SECONDS', 1800.0)
    REALTIME_MAX_SESSIONS = int(os.environ.get('REALTIME_MAX_SESSIONS', '16') or 16)

    # 整场分析任务（上传分析 / 重新分析 / 实时录音结束后的整段重识别）的并发上限：
    # 默认 1 场，其余按提交先后先进先出排队，进度接口会显示「排队中，前方还有 N 场」。
    # 内存/CPU 更充裕的机器可在启动前设置环境变量 ANALYSIS_MAX_CONCURRENT=2。
    ANALYSIS_MAX_CONCURRENT = max(1, int(os.environ.get('ANALYSIS_MAX_CONCURRENT', '1') or 1))

    # 数据库后端 v2：访问控制。默认 false 保持旧行为（局域网免登录直接使用）；
    # 设 AUTH_REQUIRED=true 后除 /api/health 与 /api/auth/login 外都需要登录，
    # 写操作（POST/PUT/PATCH/DELETE）至少需要 manager 角色，admin 才能管理用户/设置。
    AUTH_REQUIRED = os.environ.get('AUTH_REQUIRED', 'false').lower() in {'1', 'true', 'yes', 'on'}
    AUTH_SESSION_HOURS = _env_float('AUTH_SESSION_HOURS', 12.0)

    # 实时转写的“识别中”预览与实时语义合规：
    #   REALTIME_INTERIM_SECONDS        缓冲里的话还没说定时，隔多久先给一行灰色“识别中”
    #                                   （只做预览，不写入分句历史、不参与合规/落库）
    #   REALTIME_INTERIM_MAX_SECONDS    预览最多取缓冲尾部这么多秒，避免长缓冲重复识别
    #   REALTIME_SEMANTIC_ENABLED       定稿的每句话用本地向量模型比对必传要点与风险话术
    #                                   （关闭或模型不可用时退回关键词/规则级）
    #   REALTIME_SEMANTIC_POINT_THRESHOLD  句子与“标题：要点”参照向量的余弦 >= 该值视为覆盖
    #   REALTIME_SEMANTIC_RISK_THRESHOLD   句子与风险话术模板的余弦 >= 该值且是否定/免责句才告警
    # 阈值依据 2026-12-21 在 bge-small-zh-v1.5 上的标定：正例 0.60~0.92、反例 <=0.543。
    REALTIME_INTERIM_SECONDS = _env_float('REALTIME_INTERIM_SECONDS', 1.2)
    REALTIME_INTERIM_MAX_SECONDS = _env_float('REALTIME_INTERIM_MAX_SECONDS', 6.0)
    REALTIME_SEMANTIC_ENABLED = os.environ.get(
        'REALTIME_SEMANTIC_ENABLED', 'true').lower() in {'1', 'true', 'yes', 'on'}
    REALTIME_SEMANTIC_POINT_THRESHOLD = _env_float('REALTIME_SEMANTIC_POINT_THRESHOLD', 0.60)
    REALTIME_SEMANTIC_RISK_THRESHOLD = _env_float('REALTIME_SEMANTIC_RISK_THRESHOLD', 0.80)

    # 说话人分离的自动估计人数上限（普通会议不超过 6 人；大型会议可调大）
    SPEAKER_MAX_SPEAKERS = int(os.environ.get('SPEAKER_MAX_SPEAKERS', '6') or 6)
    # 发布会/记者会场景的说话人上限：媒体记者轮番提问，普通 6 人上限会把多位
    # 提问者并成同一人（实测 73 分钟发布会：上限 6 → 2 人，上限 12 → 8 人）。
    SPEAKER_MAX_SPEAKERS_PRESS = int(os.environ.get('SPEAKER_MAX_SPEAKERS_PRESS', '12') or 12)
    # 说话人嵌入来源：auto = 有本地 CAM++ 模型就用它，否则退回 MFCC；mfcc = 强制 MFCC
    SPEAKER_EMBED_MODEL = os.environ.get('SPEAKER_EMBED_MODEL', 'auto').lower()
    # 整场说话人分离的嵌入窗口数上限：长音频超过后自动加大窗口步长（1.5s 窗长不变），
    # 避免嵌入/聚类耗时与内存随会议时长暴涨。设 0 关闭自适应。
    SPEAKER_EMBED_MAX_WINDOWS = int(os.environ.get('SPEAKER_EMBED_MAX_WINDOWS', '1200') or 1200)
    # 长音频两阶段分离：第一遍粗步长聚类定人数与声纹质心，第二遍按 VAD 语音
    # 区间细粒度重新归属（边界贴合停顿），精修窗口数上限；设 0 关闭精修。
    SPEAKER_REFINE_MAX_WINDOWS = int(os.environ.get('SPEAKER_REFINE_MAX_WINDOWS', '900') or 900)
    # 整场说话人分离超时保护（秒）：长音频含粗聚类 + 精修。73 分钟发布会实测
    # （提问者上限 12 人）约 245s，默认放宽到 480s；旧值 300s 只在 app.py 里被
    # 误用成函数默认 180s 导致超时，现已统一读取本配置。
    SPEAKER_DIARIZATION_TIMEOUT = int(os.environ.get('SPEAKER_DIARIZATION_TIMEOUT', '480') or 480)

    # ASR 热词（行业词汇增强）：空格分隔，会与知识库关键词合并后交给识别引擎，
    # 同时注册进 jieba 词典（避免「中国人寿」被切成「中国」+「人寿」）。
    # 对应需求「利用行业词汇库建立热词增强的语音识别解码网络」。
    # 可用环境变量覆盖或清空。
    ASR_HOTWORDS = os.environ.get(
        'ASR_HOTWORDS',
        # 合规要点类
        '风险测评 投资者适当性 风险告知书 风险揭示 录音录像 持证上岗 书面确认 '
        '风险等级 承受能力 合规销售 销售话术 整改报告 合规培训 '
        # 禁止表述类（识别出来才能被风险检测命中）
        '保本保收益 零风险 稳赚不赔 绝对安全 保证收益 高收益无风险 '
        # 保险业务类（本项目知识库即金融/保险销售场景）
        '中国人寿 中国人保 中国平安 太平洋保险 新华保险 泰康人寿 '
        '医疗险 重疾险 意外险 寿险 保单 保单体检 理赔 免赔额 保额 保费 '
        '保险责任 免责条款 投保人 被保险人 受益人 健康告知 核保 住院报销',
    )

    # 转写后纠错（modules/asr_postprocess.py）：
    # ASR_CORRECTIONS_ENABLED  总开关，默认开启；关闭后识别结果原样输出
    # ASR_CORRECTIONS_FILE     术语词表（JSON）；为空时使用 config/asr_corrections.json
    ASR_CORRECTIONS_ENABLED = os.environ.get(
        'ASR_CORRECTIONS_ENABLED', 'true').lower() in {'1', 'true', 'yes', 'on'}
    ASR_CORRECTIONS_FILE = os.environ.get('ASR_CORRECTIONS_FILE') or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'config', 'asr_corrections.json')
    
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or 'sqlite:///' + os.path.join(DATA_FOLDER, 'meeting_analysis.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    MAX_CONTENT_LENGTH = 256 * 1024 * 1024
    MAX_PAGE_SIZE = 100
    
    HF_TOKEN = os.environ.get('HF_TOKEN') or ''

    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', '5001'))
    SSL_CERT_FILE = os.environ.get('SSL_CERT_FILE')
    SSL_KEY_FILE = os.environ.get('SSL_KEY_FILE')
    CORS_ORIGINS = _csv_env('CORS_ORIGINS')
    TRUST_PROXY = os.environ.get('TRUST_PROXY', '').lower() in {'1', 'true', 'yes'}
    PRELOAD_MODELS = os.environ.get('PRELOAD_MODELS', 'true').lower() in {'1', 'true', 'yes'}
    # 纪要要点抽取：长会议候选句分块预算（块数上限 / 每块字符数）
    EXTRACT_MAX_CHUNKS = int(os.environ.get('EXTRACT_MAX_CHUNKS', '12') or 12)
    EXTRACT_CHUNK_CHARS = int(os.environ.get('EXTRACT_CHUNK_CHARS', '1800') or 1800)
    
    SCORE_WEIGHTS = {
        'semantic_similarity': 40,
        'point_coverage': 30,
        'risk_detection': 20,
        'keyword_matching': 10
    }
    
    TOPICS = [
        "工作汇报", "项目讨论", "问题解决", "决策制定",
        "进度跟进", "计划安排", "意见交流", "培训学习",
        "风险讨论", "合规审查", "财务预算", "人事安排",
        "客户服务", "产品设计", "技术方案", "市场营销",
        # 业务沟通场景（销售通话、客户拜访等）
        "客户沟通", "产品介绍", "理赔服务", "销售推广",
    ]
    
    RISK_KEYWORDS = ["消极", "反对", "抵制", "抱怨", "不满", "拒绝", "不行", "不可能", "做不到"]
