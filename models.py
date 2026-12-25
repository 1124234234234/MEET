from datetime import datetime
from database import db

class Meeting(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    date = db.Column(db.DateTime, nullable=False, default=datetime.now)
    duration = db.Column(db.Integer)
    status = db.Column(db.String(20), default='processing')
    audio_path = db.Column(db.String(500))
    total_score = db.Column(db.Float)
    score_level = db.Column(db.String(20))
    # 会议梗概信息（文本分析结果）
    summary = db.Column(db.Text)
    keywords = db.Column(db.Text)
    topics = db.Column(db.Text)
    sentiment = db.Column(db.Text)
    # 结构化会议纪要：待办事项与决议结论（对应需求「自动提取待办事项和决议结论」）
    action_items = db.Column(db.Text)
    decisions = db.Column(db.Text)
    # 音频质量报告（降噪量 / 处理前后信噪比），JSON
    audio_quality = db.Column(db.Text)
    # 会议文档目录（会议纪要 / 会议记录概要两份文件的落盘位置）
    documents_dir = db.Column(db.String(500))
    # 会议纪要的公文要素（可人工补充；留空时纪要里显示「（待补充）」）
    location = db.Column(db.String(255))
    host = db.Column(db.String(128))
    recorder = db.Column(db.String(128))
    # 归纳好的纪要正文条目（JSON 列表，分析时由大模型+规则生成并缓存，
    # 重新生成文档时直接复用，不再重复跑模型）
    minutes_body = db.Column(db.Text)
    # 长会议纪要分章要点的模型改写结果（JSON：{"version":1,"chapters":[...]}）；
    # 只有通过原文核对的章节才写入，未写入的章节用抽取版要点
    minutes_outline = db.Column(db.Text)
    # 人工给说话人起的名字（JSON 对象：{"SPEAKER_00": "张经理"}）
    speaker_names = db.Column(db.Text)
    # 人工确认纪要要点（决定/要求/负责人）的时间；未确认为 NULL
    minutes_confirmed_at = db.Column(db.DateTime)
    # —— 数据库后端 v2（2026-12-24）：组织与参会维度 ——
    # 部门 / 会议室：可空（老数据未分类）；location 文本字段保留兼容
    department_id = db.Column(db.Integer, db.ForeignKey('department.id'), nullable=True)
    room_id = db.Column(db.Integer, db.ForeignKey('meeting_room.id'), nullable=True)
    # 声纹检测到的说话人数（自动，分析完成/重新分析时刷新）
    participant_count = db.Column(db.Integer)
    # 人工确认的实到人数（可空；空时页面用 participant_count 估算）
    attendance_count = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    transcriptions = db.relationship('Transcription', backref='meeting', lazy=True)
    compliance_report = db.relationship('ComplianceReport', backref='meeting', uselist=False)
    department = db.relationship('Department', foreign_keys=[department_id], lazy='joined')
    room = db.relationship('MeetingRoom', foreign_keys=[room_id], lazy='joined')

    def to_dict(self):
        import json
        return {
            'id': self.id,
            'title': self.title,
            'date': self.date.isoformat(),
            'duration': int(self.duration) if self.duration else 0,
            'status': self.status,
            'audio_path': self.audio_path,
            'total_score': float(self.total_score) if self.total_score is not None else None,
            'score_level': self.score_level,
            'summary': self.summary or '',
            'keywords': json.loads(self.keywords) if self.keywords else [],
            'topics': json.loads(self.topics) if self.topics else [],
            'sentiment': json.loads(self.sentiment) if self.sentiment else {},
            'action_items': json.loads(self.action_items) if self.action_items else [],
            'decisions': json.loads(self.decisions) if self.decisions else [],
            'audio_quality': json.loads(self.audio_quality) if self.audio_quality else None,
            'documents_dir': self.documents_dir or '',
            'location': self.location or '',
            'host': self.host or '',
            'recorder': self.recorder or '',
            'speaker_names': json.loads(self.speaker_names) if self.speaker_names else {},
            'minutes_confirmed_at': self.minutes_confirmed_at.isoformat() if self.minutes_confirmed_at else None,
            'department_id': self.department_id,
            'department_name': self.department.name if self.department else '',
            'room_id': self.room_id,
            'room_name': self.room.name if self.room else '',
            'participant_count': int(self.participant_count) if self.participant_count is not None else None,
            'attendance_count': int(self.attendance_count) if self.attendance_count is not None else None,
            'created_at': self.created_at.isoformat()
        }

class Transcription(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey('meeting.id'), nullable=False)
    speaker = db.Column(db.String(50))
    text = db.Column(db.Text, nullable=False)
    start_time = db.Column(db.Float)
    end_time = db.Column(db.Float)
    confidence = db.Column(db.Float)
    language = db.Column(db.String(10))
    
    def to_dict(self):
        return {
            'id': self.id,
            'speaker': self.speaker,
            'text': self.text,
            'start_time': float(self.start_time) if self.start_time else 0,
            'end_time': float(self.end_time) if self.end_time else 0,
            'confidence': float(self.confidence) if self.confidence else 0,
            'language': self.language
        }

class KnowledgeBase(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    content = db.Column(db.Text, nullable=False)
    item_type = db.Column(db.String(50), nullable=False)
    keywords = db.Column(db.Text)
    required_points = db.Column(db.Text)
    status = db.Column(db.String(20), default='active')
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)
    
    def to_dict(self):
        import json
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'item_type': self.item_type,
            'keywords': json.loads(self.keywords) if self.keywords else [],
            'required_points': json.loads(self.required_points) if self.required_points else [],
            'status': self.status,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }

class ComplianceReport(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey('meeting.id'), nullable=False)
    # 可空：新闻发布会等场景不适用金融/保险合规知识库，不进行评分（score_level='不适用'）
    total_score = db.Column(db.Float, nullable=True)
    score_level = db.Column(db.String(20))
    detailed_scores = db.Column(db.Text)
    missing_points = db.Column(db.Text)
    risk_keywords = db.Column(db.Text)
    risk_time_markers = db.Column(db.Text)  # 新增：风险内容时间节点
    point_time_markers = db.Column(db.Text)  # 新增：要点时间节点
    matched_keywords = db.Column(db.Text)
    suggestions = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.now)
    
    def to_dict(self):
        import json
        return {
            'id': self.id,
            'meeting_id': self.meeting_id,
            'total_score': float(self.total_score) if self.total_score is not None else None,
            'score_level': self.score_level,
            'detailed_scores': json.loads(self.detailed_scores) if self.detailed_scores else {},
            'missing_points': json.loads(self.missing_points) if self.missing_points else [],
            'risk_keywords': json.loads(self.risk_keywords) if self.risk_keywords else [],
            'risk_time_markers': json.loads(self.risk_time_markers) if self.risk_time_markers else [],
            'point_time_markers': json.loads(self.point_time_markers) if self.point_time_markers else [],
            'matched_keywords': json.loads(self.matched_keywords) if self.matched_keywords else [],
            'suggestions': json.loads(self.suggestions) if self.suggestions else [],
            'created_at': self.created_at.isoformat()
        }

class ScoreWeight(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    weight_name = db.Column(db.String(50), nullable=False)
    weight_value = db.Column(db.Float, nullable=False)
    description = db.Column(db.String(255))
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)
    
    def to_dict(self):
        return {
            'id': self.id,
            'weight_name': self.weight_name,
            'weight_value': self.weight_value,
            'description': self.description
        }


# =====================================================================
# 数据库后端 v2（2026-12-24）
# 说明：原 5 张表（meeting / transcription / knowledge_base /
# compliance_report / score_weight）保留不变；以下为按需求文档补齐的
# 组织、人员、结构化要点、风险明细、报表存档、任务与审计等表。
# 所有“旧数据→新表”的回填由 modules/migrations.py 的版本化迁移完成。
# =====================================================================

class Department(db.Model):
    """部门（数据管理要求：按部门查询 / 部门横向对比）。"""
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(128), nullable=False, unique=True)
    code = db.Column(db.String(64))
    description = db.Column(db.String(255))
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    def to_dict(self):
        return {
            'id': self.id, 'name': self.name, 'code': self.code or '',
            'description': self.description or '', 'is_active': bool(self.is_active),
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }


class MeetingRoom(db.Model):
    """会议室（数据管理要求：按会议室查询）。location 字段保留兼容。"""
    __tablename__ = 'meeting_room'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(128), nullable=False, unique=True)
    location = db.Column(db.String(255))
    capacity = db.Column(db.Integer)
    description = db.Column(db.String(255))
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    def to_dict(self):
        return {
            'id': self.id, 'name': self.name, 'location': self.location or '',
            'capacity': int(self.capacity) if self.capacity is not None else None,
            'description': self.description or '', 'is_active': bool(self.is_active),
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }


class AppUser(db.Model):
    """登录用户。role: admin（系统管理员）/ manager（部门管理）/ viewer（查看）。"""
    __tablename__ = 'app_user'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), nullable=False, unique=True)
    display_name = db.Column(db.String(128))
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='viewer')
    department_id = db.Column(db.Integer, db.ForeignKey('department.id'), nullable=True)
    is_active = db.Column(db.Boolean, default=True)
    last_login_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    department = db.relationship('Department', foreign_keys=[department_id], lazy='joined')

    def to_dict(self):
        return {
            'id': self.id, 'username': self.username,
            'display_name': self.display_name or self.username,
            'role': self.role,
            'department_id': self.department_id,
            'department_name': self.department.name if self.department else '',
            'is_active': bool(self.is_active),
            'last_login_at': self.last_login_at.isoformat() if self.last_login_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class UserSession(db.Model):
    """登录会话：只存 token 的 SHA-256 摘要，不存明文。"""
    __tablename__ = 'user_session'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('app_user.id', ondelete='CASCADE'),
                        nullable=False, index=True)
    token_hash = db.Column(db.String(64), nullable=False, unique=True)
    expires_at = db.Column(db.DateTime, nullable=False)
    revoked_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.now)
    last_used_at = db.Column(db.DateTime)
    ip = db.Column(db.String(64))
    user_agent = db.Column(db.String(255))


class MeetingSpeaker(db.Model):
    """会议里的说话人（由转写按说话人聚合而来，可人工改名/标记是否实到）。"""
    __tablename__ = 'meeting_speaker'
    __table_args__ = (db.UniqueConstraint('meeting_id', 'label', name='uq_meeting_speaker'),)
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey('meeting.id'), nullable=False, index=True)
    label = db.Column(db.String(50), nullable=False)
    display_name = db.Column(db.String(128))
    is_present = db.Column(db.Boolean, default=True, nullable=False)
    talk_seconds = db.Column(db.Float, default=0.0)
    segment_count = db.Column(db.Integer, default=0)
    first_start = db.Column(db.Float)
    last_end = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    def to_dict(self):
        return {
            'id': self.id, 'meeting_id': self.meeting_id, 'label': self.label,
            'display_name': self.display_name or '',
            'is_present': bool(self.is_present),
            'talk_seconds': round(float(self.talk_seconds or 0), 2),
            'segment_count': int(self.segment_count or 0),
            'first_start': self.first_start, 'last_end': self.last_end,
        }


class StructuredItem(db.Model):
    """结构化要点：会议决定 / 会议要求（待办），从 meeting JSON 同步而来，可查询统计。"""
    __tablename__ = 'structured_item'
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey('meeting.id'), nullable=False, index=True)
    item_type = db.Column(db.String(20), nullable=False)   # decision / action
    content = db.Column(db.Text, nullable=False)
    owner = db.Column(db.String(128))
    owner_source = db.Column(db.String(20))
    deadline = db.Column(db.String(60))
    speaker = db.Column(db.String(50))
    evidence = db.Column(db.Text)
    evidence_time = db.Column(db.Float)
    source = db.Column(db.String(20))
    status = db.Column(db.String(20), default='pending', nullable=False)  # pending / confirmed
    sort_order = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    def to_dict(self):
        return {
            'id': self.id, 'meeting_id': self.meeting_id, 'item_type': self.item_type,
            'content': self.content, 'owner': self.owner or '',
            'owner_source': self.owner_source or '', 'deadline': self.deadline or '',
            'speaker': self.speaker or '', 'evidence': self.evidence or '',
            'evidence_time': self.evidence_time, 'source': self.source or '',
            'status': self.status, 'sort_order': int(self.sort_order or 0),
        }


class ComplianceRisk(db.Model):
    """合规风险明细（从 compliance_report.risk_time_markers 同步而来，可检索）。"""
    __tablename__ = 'compliance_risk'
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey('meeting.id'), nullable=False, index=True)
    report_id = db.Column(db.Integer, db.ForeignKey('compliance_report.id'), nullable=True)
    category = db.Column(db.String(50))
    keyword = db.Column(db.String(255))
    text = db.Column(db.Text)
    start_time = db.Column(db.Float)
    end_time = db.Column(db.Float)
    severity = db.Column(db.String(20))
    source = db.Column(db.String(20))
    advisory = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.now)

    def to_dict(self):
        return {
            'id': self.id, 'meeting_id': self.meeting_id, 'report_id': self.report_id,
            'category': self.category or '', 'keyword': self.keyword or '',
            'text': self.text or '',
            'start_time': self.start_time, 'end_time': self.end_time,
            'severity': self.severity or '', 'source': self.source or '',
            'advisory': bool(self.advisory),
        }


class PeriodicReport(db.Model):
    """日报 / 周报 / 月报存档（按周期类型+周期标签唯一，重新生成则覆盖）。"""
    __tablename__ = 'periodic_report'
    __table_args__ = (db.UniqueConstraint('period_type', 'period_label', name='uq_periodic_report'),)
    id = db.Column(db.Integer, primary_key=True)
    period_type = db.Column(db.String(10), nullable=False)   # day / week / month
    period_label = db.Column(db.String(64), nullable=False)  # 2026-12-19 / 2026-12-15~2026-12-21
    title = db.Column(db.String(255))
    stats = db.Column(db.Text)      # JSON：会议数、均分、风险项、遗漏要点等
    html = db.Column(db.Text)       # 存档的报告 HTML
    created_by = db.Column(db.String(64))
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    def to_dict(self, with_html=False):
        import json
        data = {
            'id': self.id, 'period_type': self.period_type,
            'period_label': self.period_label, 'title': self.title or '',
            'stats': json.loads(self.stats) if self.stats else {},
            'created_by': self.created_by or '',
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }
        if with_html:
            data['html'] = self.html or ''
        return data


class SystemSetting(db.Model):
    """系统参数（数据保存周期等可在页面配置的项）。"""
    __tablename__ = 'system_setting'
    key = db.Column(db.String(64), primary_key=True)
    value = db.Column(db.Text)
    description = db.Column(db.String(255))
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    def to_dict(self):
        return {
            'key': self.key, 'value': self.value,
            'description': self.description or '',
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }


class AnalysisJob(db.Model):
    """分析任务流水（队列在内存里，任务状态落库，便于追溯与重启后查看）。"""
    __tablename__ = 'analysis_job'
    id = db.Column(db.Integer, primary_key=True)
    meeting_id = db.Column(db.Integer, db.ForeignKey('meeting.id'), nullable=True, index=True)
    job_type = db.Column(db.String(20), default='analysis')  # analysis / reanalyze
    status = db.Column(db.String(20), default='queued', nullable=False)  # queued/running/done/failed
    progress = db.Column(db.Integer, default=0)
    message = db.Column(db.String(255))
    error = db.Column(db.Text)
    attempts = db.Column(db.Integer, default=1)
    created_at = db.Column(db.DateTime, default=datetime.now)
    started_at = db.Column(db.DateTime)
    finished_at = db.Column(db.DateTime)

    def to_dict(self):
        return {
            'id': self.id, 'meeting_id': self.meeting_id, 'job_type': self.job_type,
            'status': self.status, 'progress': int(self.progress or 0),
            'message': self.message or '', 'error': self.error or '',
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'finished_at': self.finished_at.isoformat() if self.finished_at else None,
        }


class AuditLog(db.Model):
    """操作审计：谁在什么时候改了什么。"""
    __tablename__ = 'audit_log'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=True)
    username = db.Column(db.String(64))
    action = db.Column(db.String(64), nullable=False)
    target_type = db.Column(db.String(32))
    target_id = db.Column(db.String(64))
    detail = db.Column(db.Text)
    ip = db.Column(db.String(64))
    created_at = db.Column(db.DateTime, default=datetime.now)

    def to_dict(self):
        return {
            'id': self.id, 'user_id': self.user_id, 'username': self.username or '',
            'action': self.action, 'target_type': self.target_type or '',
            'target_id': self.target_id or '', 'detail': self.detail or '',
            'ip': self.ip or '',
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
