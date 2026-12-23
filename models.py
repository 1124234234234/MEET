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
    # 人工给说话人起的名字（JSON 对象：{"SPEAKER_00": "张经理"}）
    speaker_names = db.Column(db.Text)
    # 人工确认纪要要点（决定/要求/负责人）的时间；未确认为 NULL
    minutes_confirmed_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, onupdate=datetime.now)

    transcriptions = db.relationship('Transcription', backref='meeting', lazy=True)
    compliance_report = db.relationship('ComplianceReport', backref='meeting', uselist=False)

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
    total_score = db.Column(db.Float, nullable=False)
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
            'total_score': float(self.total_score) if self.total_score is not None else 0,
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
