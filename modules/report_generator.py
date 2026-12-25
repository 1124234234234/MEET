"""
报表生成模块
生成会议统计报表、合规分析报表
支持导出为PDF和Excel格式
"""
from datetime import datetime, timedelta
from io import BytesIO
import json
import html

_PERIOD_LABELS = {'day': '日报', 'week': '周报', 'month': '月报'}

# 各 HTML 生成函数内部的局部变量 html 会遮蔽 html 模块，故用模块级别的别名调用转义函数
_escape_html = html.escape


def _item_display(item):
    """兼容旧字符串条目与新的结构化条目。"""
    if isinstance(item, dict):
        text = str(item.get('text') or item.get('task') or '').strip()
        owner = str(item.get('owner') or '').strip()
        deadline = str(item.get('deadline') or '').strip()
        meta = '，'.join(part for part in (owner, deadline) if part)
        return f'{text}（{meta}）' if meta else text
    return str(item)


def generate_compliance_trend_report(meetings_data):
    """
    生成合规趋势报表
    """
    if not meetings_data:
        return None
    
    total_meetings = len(meetings_data)
    # 只统计有评分的会议：新闻发布会等场景「不适用」合规评分（total_score=None），
    # 不能按 0 分拉低平均分，也不能算进「不合格」。
    scored = [m.get('total_score') for m in meetings_data if m.get('total_score') is not None]
    total_score = sum(scored)
    avg_score = (total_score / len(scored)) if scored else None
    
    score_distribution = {'excellent': 0, 'good': 0, 'pass': 0, 'fail': 0, 'inapplicable': 0}
    for m in meetings_data:
        if m.get('total_score') is None or m.get('score_level') == '不适用':
            score_distribution['inapplicable'] += 1
            continue
        level = m.get('score_level', 'fail')
        if level == '优秀':
            score_distribution['excellent'] += 1
        elif level == '良好':
            score_distribution['good'] += 1
        elif level == '合格':
            score_distribution['pass'] += 1
        else:
            score_distribution['fail'] += 1
    
    def _get(obj, name, default=None):
        # 兼容 SQLAlchemy 模型对象和普通 dict 两种入参
        return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

    risk_count = 0
    missing_points_count = 0
    for m in meetings_data:
        compliance = m.get('compliance_report')
        if compliance:
            risk_raw = _get(compliance, 'risk_keywords')
            missing_raw = _get(compliance, 'missing_points')
            risk_keywords = json.loads(risk_raw) if isinstance(risk_raw, str) and risk_raw else (risk_raw or [])
            missing_points = json.loads(missing_raw) if isinstance(missing_raw, str) and missing_raw else (missing_raw or [])
            risk_count += len(risk_keywords)
            missing_points_count += len(missing_points)
    
    report = {
        'report_time': datetime.now().isoformat(),
        'time_range': {
            'start': min(m.get('date', datetime.now().isoformat()) for m in meetings_data),
            'end': max(m.get('date', datetime.now().isoformat()) for m in meetings_data)
        },
        'statistics': {
            'total_meetings': total_meetings,
            'scored_meetings': len(scored),
            'inapplicable_meetings': score_distribution['inapplicable'],
            'avg_score': round(avg_score, 2) if avg_score is not None else None,
            'avg_duration': round(sum((m.get('duration') or 0) for m in meetings_data) / total_meetings, 0),
            'total_risk_items': risk_count,
            'total_missing_points': missing_points_count,
            'score_distribution': score_distribution
        },
        'trend_data': [
            {
                'date': m.get('date', ''),
                'score': m.get('total_score'),
                'level': m.get('score_level', '')
            } for m in meetings_data
        ],
        'recommendations': generate_recommendations(avg_score, risk_count, missing_points_count)
    }
    
    return report


def generate_recommendations(avg_score, risk_count, missing_points_count):
    """
    根据统计数据生成改进建议。avg_score 为 None 表示没有任何一场有评分，不做分数判断。
    """
    recommendations = []
    
    if avg_score is not None:
        if avg_score < 60:
            recommendations.append('整体合规评分偏低，建议加强合规培训')
        elif avg_score < 80:
            recommendations.append('合规评分有提升空间，建议优化传达流程')
    
    if risk_count > 5:
        recommendations.append('风险内容较多，建议加强风险预警监控')
    
    if missing_points_count > 10:
        recommendations.append('必传要点覆盖不足，建议完善知识库内容')
    
    if not recommendations:
        recommendations.append('整体合规情况良好，继续保持')
    
    return recommendations


def _parse_date(value):
    """把 isoformat 字符串或 datetime 统一成 datetime（解析失败返回 None）。"""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _period_bucket(dt, period):
    """
    按周期把时间归桶：
      day    -> YYYY-MM-DD
      week   -> 以周一为桶（key=周一日期，label=周一~周日）
      month  -> YYYY-MM
    """
    if period == 'day':
        return dt.strftime('%Y-%m-%d'), dt.strftime('%Y-%m-%d')
    if period == 'month':
        return dt.strftime('%Y-%m'), dt.strftime('%Y-%m')
    monday = dt - timedelta(days=dt.weekday())
    sunday = monday + timedelta(days=6)
    return (monday.strftime('%Y-%m-%d'),
            f'{monday.strftime("%Y-%m-%d")}~{sunday.strftime("%Y-%m-%d")}')


def _periodize(meetings_data, period):
    """把会议按周期分组，返回按时间排序的 [(key, label, [meeting, ...])]."""
    buckets = {}
    for meeting in meetings_data:
        dt = _parse_date(meeting.get('date'))
        if dt is None:
            continue
        key, label = _period_bucket(dt, period)
        buckets.setdefault(key, (label, []))[1].append(meeting)
    return [(key, label, items) for key, (label, items) in sorted(buckets.items())]


def generate_periodic_report(meetings_data, period='week'):
    """
    生成日报/周报/月报：按周期汇总会议场次、合规评分走势、风险与遗漏要点、
    发言人数（音频侧只能统计到发言人数，不等同画面头部人数）。
    """
    if period not in _PERIOD_LABELS:
        period = 'week'
    buckets = _periodize(meetings_data, period)
    if not buckets:
        return None

    def _count(items, field):
        return sum(1 for m in items if m.get(field))

    period_rows = []
    total_score = 0
    scored = 0
    total_risk = 0
    total_missing = 0
    total_duration = 0
    for key, label, items in buckets:
        scores = [m.get('total_score') for m in items if m.get('total_score') is not None]
        avg_score = round(sum(scores) / len(scores), 2) if scores else None
        durations = [m.get('duration') or 0 for m in items]
        avg_duration = round(sum(durations) / len(items), 0)
        risk = 0
        missing = 0
        speakers = 0
        for m in items:
            compliance = m.get('compliance_report') or {}
            risk_raw = compliance.get('risk_keywords') or []
            if isinstance(risk_raw, str):
                try:
                    risk_raw = json.loads(risk_raw)
                except ValueError:
                    risk_raw = []
            missing_raw = compliance.get('missing_points') or []
            if isinstance(missing_raw, str):
                try:
                    missing_raw = json.loads(missing_raw)
                except ValueError:
                    missing_raw = []
            risk += len(risk_raw)
            missing += len(missing_raw)
            speakers += len({s.get('speaker') for s in (m.get('transcriptions') or [])
                             if s.get('speaker')})
        total_risk += risk
        total_missing += missing
        total_duration += sum(durations)
        total_score += sum(scores)
        scored += len(scores)
        period_rows.append({
            'period': key,
            'label': label,
            'meetings': len(items),
            'avg_score': avg_score,
            'avg_duration': avg_duration,
            'risk_items': risk,
            'missing_points': missing,
            'speakers': speakers,
        })

    report = {
        'report_time': datetime.now().isoformat(),
        'period': period,
        'period_label': _PERIOD_LABELS[period],
        'time_range': {'start': buckets[0][0], 'end': buckets[-1][0]},
        'statistics': {
            'total_meetings': len(meetings_data),
            'total_periods': len(buckets),
            'avg_score': round(total_score / scored, 2) if scored else 0,
            'avg_duration': round(total_duration / len(meetings_data), 0),
            'total_risk_items': total_risk,
            'total_missing_points': total_missing,
        },
        'period_data': period_rows,
        'recommendations': generate_recommendations(
            round(total_score / scored, 2) if scored else 0, total_risk, total_missing),
    }
    return report


def generate_report_html(report_type, data):
    """
    生成HTML格式报表
    """
    if report_type == 'meeting_summary':
        return _generate_meeting_summary_html(data)
    elif report_type == 'compliance_trend':
        return _generate_compliance_trend_html(data)
    elif report_type == 'periodic':
        return _generate_periodic_report_html(data)
    return '<html><body><h1>未知报表类型</h1></body></html>'


def _generate_meeting_summary_html(data):
    """生成会议摘要HTML报表"""
    html = f"""
    <html>
    <head>
        <title>会议摘要报告 - {_escape_html(str(data['title']))}</title>
        <style>
            body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 40px; }}
            .header {{ border-bottom: 2px solid #667eea; padding-bottom: 20px; margin-bottom: 30px; }}
            .header h1 {{ color: #667eea; }}
            .info-row {{ display: flex; margin-bottom: 12px; }}
            .info-label {{ width: 120px; font-weight: bold; color: #666; }}
            .info-value {{ color: #333; }}
            .section {{ margin-bottom: 30px; }}
            .section-title {{ font-size: 18px; font-weight: bold; color: #667eea; margin-bottom: 15px; padding-bottom: 5px; border-bottom: 1px solid #eee; }}
            .keyword {{ display: inline-block; background: #e8f0fe; padding: 4px 12px; border-radius: 20px; margin: 4px; font-size: 13px; }}
            .topic {{ margin-bottom: 10px; }}
            .topic-name {{ font-weight: bold; }}
            .topic-bar {{ width: 200px; height: 8px; background: #eee; border-radius: 4px; margin-top: 4px; }}
            .topic-fill {{ height: 100%; background: #667eea; border-radius: 4px; }}
            .score-box {{ display: inline-block; padding: 20px; border-radius: 12px; }}
            .score-excellent {{ background: #f6ffed; border: 1px solid #b7eb8f; }}
            .score-good {{ background: #e6f7ff; border: 1px solid #91d5ff; }}
            .score-pass {{ background: #fffbe6; border: 1px solid #ffe58f; }}
            .score-fail {{ background: #fff2f0; border: 1px solid #ffccc7; }}
            .score-na {{ background: #f5f5f5; border: 1px solid #d9d9d9; }}
            .score-value {{ font-size: 36px; font-weight: bold; }}
            .score-excellent .score-value {{ color: #52c41a; }}
            .score-good .score-value {{ color: #1890ff; }}
            .score-pass .score-value {{ color: #faad14; }}
            .score-fail .score-value {{ color: #ff4d4f; }}
            .score-na .score-value {{ color: #8c8c8c; font-size: 28px; }}
            .risk-item {{ background: #fff1f0; padding: 8px; margin: 4px 0; border-radius: 4px; }}
            .missing-item {{ background: #fffbe6; padding: 8px; margin: 4px 0; border-radius: 4px; }}
            .suggestion {{ background: #f6ffed; padding: 8px; margin: 4px 0; border-radius: 4px; }}
            .decision-item {{ background: #e6f7ff; padding: 8px 10px; margin: 4px 0; border-radius: 4px; border-left: 3px solid #1890ff; }}
            .action-item {{ background: #fffbe6; padding: 8px 10px; margin: 4px 0; border-radius: 4px; border-left: 3px solid #faad14; }}
            .muted {{ color: #999; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>会议摘要报告</h1>
            <div class="info-row"><span class="info-label">会议标题:</span><span class="info-value">{_escape_html(str(data['title']))}</span></div>
            <div class="info-row"><span class="info-label">会议时间:</span><span class="info-value">{_escape_html(str(data['date']))}</span></div>
            <div class="info-row"><span class="info-label">会议时长:</span><span class="info-value">{_escape_html(str(data['duration']))} 分钟</span></div>
            <div class="info-row"><span class="info-label">参会人数:</span><span class="info-value">{_escape_html(str(data['participant_count']))} 人</span></div>
        </div>

        <div class="section">
            <div class="section-title">会议摘要</div>
            <p>{_escape_html(str(data['summary']))}</p>
        </div>

        <div class="section">
            <div class="section-title">决议结论</div>
            {''.join([f'<div class="decision-item">{_escape_html(_item_display(d))}</div>' for d in data.get('decisions', [])]) or '<p class="muted">本次会议未提取到决议结论</p>'}
        </div>

        <div class="section">
            <div class="section-title">待办事项</div>
            {''.join([f'<div class="action-item">{_escape_html(_item_display(a))}</div>' for a in data.get('action_items', [])]) or '<p class="muted">本次会议未提取到待办事项</p>'}
        </div>

        <div class="section">
            <div class="section-title">讨论主题</div>
            {''.join([f'<div class="topic"><span class="topic-name">{_escape_html(str(t["topic"]))}</span><div class="topic-bar"><div class="topic-fill" style="width:{_escape_html(str(t["score"]*100))}%"></div></div></div>' for t in data.get('topics', [])])}
        </div>

        <div class="section">
            <div class="section-title">关键词</div>
            {''.join([f'<span class="keyword">{_escape_html(str(k["word"]))} ({_escape_html(str(k["frequency"]))})</span>' for k in data.get('keywords', [])])}
        </div>
        
        <div class="section">
            <div class="section-title">合规评分</div>
            {_get_score_html(data.get('compliance', {}))}
        </div>
    </body>
    </html>
    """
    return html


def _get_score_html(compliance):
    """生成评分HTML"""
    if not compliance:
        return '<p>未进行合规检查</p>'
    
    level_map = {'优秀': 'excellent', '良好': 'good', '合格': 'pass', '不合格': 'fail',
                 '不适用': 'na'}
    level = compliance.get('score_level', '不合格')
    score = compliance.get('total_score')
    if score is None or level == '不适用':
        level = '不适用'
        score_text = '不适用'
        class_name = 'na'
    else:
        score_text = str(score)
        class_name = level_map.get(level, 'fail')
    
    html = f"""
    <div class="score-box score-{class_name}">
        <div class="score-value">{_escape_html(score_text)}</div>
        <div style="color:#666;">{_escape_html(str(level))}</div>
    </div>
    """
    
    if compliance.get('risk_keywords'):
        html += '<div style="margin-top:15px;"><h4>风险内容:</h4>'
        for kw in compliance['risk_keywords']:
            html += f'<div class="risk-item">⚠ {_escape_html(str(kw))}</div>'
        html += '</div>'
    
    if compliance.get('missing_points'):
        html += '<div style="margin-top:15px;"><h4>缺失要点:</h4>'
        for point in compliance['missing_points']:
            html += f'<div class="missing-item">✗ {_escape_html(str(point))}</div>'
        html += '</div>'
    
    if compliance.get('suggestions'):
        html += '<div style="margin-top:15px;"><h4>改进建议:</h4>'
        for suggestion in compliance['suggestions']:
            html += f'<div class="suggestion">→ {_escape_html(str(suggestion))}</div>'
        html += '</div>'
    
    return html


def _generate_compliance_trend_html(data):
    """生成合规趋势HTML报表"""
    stats = data['statistics']
    html = f"""
    <html>
    <head>
        <title>合规趋势报表</title>
        <style>
            body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 40px; }}
            .header {{ border-bottom: 2px solid #667eea; padding-bottom: 20px; margin-bottom: 30px; }}
            .header h1 {{ color: #667eea; }}
            .stat-card {{ display: inline-block; width: 200px; padding: 20px; margin: 10px; border-radius: 12px; text-align: center; }}
            .stat-card-blue {{ background: #e6f7ff; }}
            .stat-card-green {{ background: #f6ffed; }}
            .stat-card-yellow {{ background: #fffbe6; }}
            .stat-card-red {{ background: #fff2f0; }}
            .stat-value {{ font-size: 32px; font-weight: bold; }}
            .stat-label {{ font-size: 14px; color: #666; margin-top: 8px; }}
            .section {{ margin-bottom: 30px; }}
            .section-title {{ font-size: 18px; font-weight: bold; color: #667eea; margin-bottom: 15px; }}
            .distribution-bar {{ height: 30px; background: #eee; border-radius: 4px; margin-bottom: 8px; }}
            .dist-excellent {{ background: #52c41a; }}
            .dist-good {{ background: #1890ff; }}
            .dist-pass {{ background: #faad14; }}
            .dist-fail {{ background: #ff4d4f; }}
            .trend-table {{ width: 100%; border-collapse: collapse; }}
            .trend-table th, .trend-table td {{ border: 1px solid #eee; padding: 10px; text-align: center; }}
            .trend-table th {{ background: #f8f9fa; }}
            .suggestion {{ background: #f6ffed; padding: 10px; margin: 8px 0; border-radius: 4px; border-left: 4px solid #52c41a; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>合规趋势报表</h1>
            <p>统计周期: {_escape_html(str(data['time_range']['start']))} ~ {_escape_html(str(data['time_range']['end']))}</p>
        </div>
        
        <div class="section">
            <div class="section-title">总体统计</div>
            <div class="stat-card stat-card-blue"><div class="stat-value">{_escape_html(str(stats['total_meetings']))}</div><div class="stat-label">会议总数</div></div>
            <div class="stat-card stat-card-green"><div class="stat-value">{_escape_html(str(stats['avg_score'] if stats.get('avg_score') is not None else '--'))}</div><div class="stat-label">平均评分（有评分的 {_escape_html(str(stats.get('scored_meetings', stats['total_meetings'])))} 场）</div></div>
            <div class="stat-card stat-card-yellow"><div class="stat-value">{_escape_html(str(stats['avg_duration']))}</div><div class="stat-label">平均时长(分钟)</div></div>
            <div class="stat-card stat-card-red"><div class="stat-value">{_escape_html(str(stats['total_risk_items']))}</div><div class="stat-label">风险内容总数</div></div>
        </div>
        
        <div class="section">
            <div class="section-title">评分分布</div>
            <div>优秀 ({_escape_html(str(stats['score_distribution']['excellent']))}): <div class="distribution-bar dist-excellent" style="width:{_escape_html(str(stats['score_distribution']['excellent']/stats['total_meetings']*100))}%"></div></div>
            <div>良好 ({_escape_html(str(stats['score_distribution']['good']))}): <div class="distribution-bar dist-good" style="width:{_escape_html(str(stats['score_distribution']['good']/stats['total_meetings']*100))}%"></div></div>
            <div>合格 ({_escape_html(str(stats['score_distribution']['pass']))}): <div class="distribution-bar dist-pass" style="width:{_escape_html(str(stats['score_distribution']['pass']/stats['total_meetings']*100))}%"></div></div>
            <div>不合格 ({_escape_html(str(stats['score_distribution']['fail']))}): <div class="distribution-bar dist-fail" style="width:{_escape_html(str(stats['score_distribution']['fail']/stats['total_meetings']*100))}%"></div></div>
            <div>不适用（发布会等未评分场景） ({_escape_html(str(stats['score_distribution'].get('inapplicable', 0)))}): <div class="distribution-bar" style="width:{_escape_html(str(stats['score_distribution'].get('inapplicable', 0)/stats['total_meetings']*100))}%"></div></div>
        </div>
        
        <div class="section">
            <div class="section-title">改进建议</div>
            {''.join([f'<div class="suggestion">{_escape_html(str(s))}</div>' for s in data.get('recommendations', [])])}
        </div>
    </body>
    </html>
    """
    return html


def _generate_periodic_report_html(data):
    """生成日报/周报/月报 HTML 报表。"""
    stats = data['statistics']
    rows = data.get('period_data') or []

    def _fmt_score(score):
        return '--' if score is None else _escape_html(str(score))

    body_rows = ''
    for row in rows:
        body_rows += (
            '<tr>'
            f'<td>{_escape_html(str(row["label"]))}</td>'
            f'<td>{_escape_html(str(row["meetings"]))}</td>'
            f'<td>{_fmt_score(row["avg_score"])}</td>'
            f'<td>{_escape_html(str(row["avg_duration"]))}</td>'
            f'<td>{_escape_html(str(row["risk_items"]))}</td>'
            f'<td>{_escape_html(str(row["missing_points"]))}</td>'
            f'<td>{_escape_html(str(row["speakers"]))}</td>'
            '</tr>'
        )

    html = f"""
    <html>
    <head>
        <title>{_escape_html(str(data['period_label']))} - 会议室智能合规分析系统</title>
        <style>
            body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 40px; }}
            .header {{ border-bottom: 2px solid #667eea; padding-bottom: 20px; margin-bottom: 30px; }}
            .header h1 {{ color: #667eea; }}
            .stat-card {{ display: inline-block; width: 180px; padding: 16px; margin: 8px; border-radius: 12px; text-align: center; }}
            .stat-card-blue {{ background: #e6f7ff; }}
            .stat-card-green {{ background: #f6ffed; }}
            .stat-card-yellow {{ background: #fffbe6; }}
            .stat-card-red {{ background: #fff2f0; }}
            .stat-value {{ font-size: 28px; font-weight: bold; }}
            .stat-label {{ font-size: 13px; color: #666; margin-top: 6px; }}
            .section {{ margin-bottom: 30px; }}
            .section-title {{ font-size: 18px; font-weight: bold; color: #667eea; margin-bottom: 15px; }}
            .trend-table {{ width: 100%; border-collapse: collapse; }}
            .trend-table th, .trend-table td {{ border: 1px solid #eee; padding: 10px; text-align: center; }}
            .trend-table th {{ background: #f8f9fa; }}
            .suggestion {{ background: #f6ffed; padding: 10px; margin: 8px 0; border-radius: 4px; border-left: 4px solid #52c41a; }}
            .muted {{ color: #999; font-size: 13px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>{_escape_html(str(data['period_label']))}</h1>
            <p>统计周期: {_escape_html(str(data['time_range']['start']))} ~ {_escape_html(str(data['time_range']['end']))}</p>
            <p class="muted">说明：参会人数为音频侧统计的发言人数，不等同于视频画面识别的人头数。</p>
        </div>

        <div class="section">
            <div class="section-title">总体统计</div>
            <div class="stat-card stat-card-blue"><div class="stat-value">{_escape_html(str(stats['total_meetings']))}</div><div class="stat-label">会议总数</div></div>
            <div class="stat-card stat-card-green"><div class="stat-value">{_escape_html(str(stats['avg_score']))}</div><div class="stat-label">平均合规评分</div></div>
            <div class="stat-card stat-card-yellow"><div class="stat-value">{_escape_html(str(stats['avg_duration']))}</div><div class="stat-label">平均时长(分钟)</div></div>
            <div class="stat-card stat-card-red"><div class="stat-value">{_escape_html(str(stats['total_risk_items']))}</div><div class="stat-label">风险内容总数</div></div>
        </div>

        <div class="section">
            <div class="section-title">分周期明细</div>
            <table class="trend-table">
                <thead>
                    <tr>
                        <th>周期</th><th>会议数</th><th>平均合规分</th><th>平均时长(分)</th>
                        <th>风险项</th><th>遗漏要点</th><th>发言人数(合计)</th>
                    </tr>
                </thead>
                <tbody>{body_rows}</tbody>
            </table>
        </div>

        <div class="section">
            <div class="section-title">改进建议</div>
            {''.join([f'<div class="suggestion">{_escape_html(str(s))}</div>' for s in data.get('recommendations', [])])}
        </div>
    </body>
    </html>
    """
    return html
