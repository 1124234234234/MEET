"""
数据库版本化迁移（2026-12-24）

为什么不用 Alembic：本项目是离线单机部署（SQLite + requirements 已固定），
引入新依赖会增加离线安装风险。这里用一张 `schema_migration` 表按版本号
记录已执行的迁移，效果等价于"有序、幂等、可追溯"的迁移脚本，零新依赖。

用法：
    from modules.migrations import run_migrations
    run_migrations()          # app 初始化时调用（db.create_all() 之后）

迁移清单（v1 为历史结构补齐，v2~v6 为数据库后端 v2 新增，v7 为数据修正）：
  v1 legacy_meeting_columns  老库补齐会议表的 action_items/decisions/... 列
  v2 meeting_org_columns     会议表新增部门/会议室/参会人数列与索引
  v3 backfill_speakers       按转写回填 meeting_speaker 与 participant_count
  v4 backfill_structured     回填 structured_item（决定/要求）
  v5 backfill_compliance_risks 回填 compliance_risk（风险明细）
  v6 default_settings        写入 system_setting 默认项（数据保存周期）
  v7 fix_risk_advisory       修正 compliance_risk.advisory：仅“偏离主题”为仅提示
"""
import json
import re

from sqlalchemy import inspect, text

from database import db

SCHEMA_VERSION = 9

# 与历史 meeting_store.ensure_schema() 完全一致的列（老库兼容）
_LEGACY_MEETING_COLUMNS = [
    ('action_items', 'TEXT'),
    ('decisions', 'TEXT'),
    ('audio_quality', 'TEXT'),
    ('documents_dir', 'TEXT'),
    ('location', 'TEXT'),
    ('host', 'TEXT'),
    ('recorder', 'TEXT'),
    ('minutes_body', 'TEXT'),
    ('minutes_outline', 'TEXT'),
    ('speaker_names', 'TEXT'),
    ('minutes_confirmed_at', 'DATETIME'),
]

_NEW_MEETING_COLUMNS = [
    ('department_id', 'INTEGER'),
    ('room_id', 'INTEGER'),
    ('participant_count', 'INTEGER'),
    ('attendance_count', 'INTEGER'),
]


def _table_exists(name):
    try:
        return name in inspect(db.engine).get_table_names()
    except Exception:
        return False


def _column_names(table):
    if not _table_exists(table):
        return set()
    return {column['name'] for column in inspect(db.engine).get_columns(table)}


def _add_columns(table, columns):
    existing = _column_names(table)
    added = []
    for name, column_type in columns:
        if name in existing:
            continue
        db.session.execute(text(f'ALTER TABLE {table} ADD COLUMN {name} {column_type}'))
        added.append(name)
    if added:
        db.session.commit()
        print(f'[数据库迁移] {table} 补充字段: {", ".join(added)}')
    return added


# ---------------------------------------------------------------------------
# 迁移函数
# ---------------------------------------------------------------------------

def _m1_legacy_meeting_columns():
    if not _table_exists('meeting'):
        return
    _add_columns('meeting', _LEGACY_MEETING_COLUMNS)


def _m2_meeting_org_columns():
    if not _table_exists('meeting'):
        return
    _add_columns('meeting', _NEW_MEETING_COLUMNS)
    for index, column in (
        ('ix_meeting_department_id', 'department_id'),
        ('ix_meeting_room_id', 'room_id'),
        ('ix_meeting_date', 'date'),
    ):
        db.session.execute(text(
            f'CREATE INDEX IF NOT EXISTS {index} ON meeting ({column})'))
    db.session.commit()


def _m3_backfill_speakers():
    if not _table_exists('meeting_speaker'):
        return
    from models import Meeting
    from modules import db_sync

    for meeting in Meeting.query.order_by(Meeting.id).all():
        try:
            db_sync.sync_meeting_speakers(meeting, commit=False)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            print(f'[数据库迁移] 回填说话人失败 meeting={meeting.id}: {exc}')


def _m4_backfill_structured():
    if not _table_exists('structured_item'):
        return
    from models import Meeting
    from modules import db_sync

    for meeting in Meeting.query.order_by(Meeting.id).all():
        try:
            db_sync.sync_meeting_items(meeting, commit=False)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            print(f'[数据库迁移] 回填要点失败 meeting={meeting.id}: {exc}')


def _m5_backfill_compliance_risks():
    if not _table_exists('compliance_risk'):
        return
    from models import Meeting
    from modules import db_sync

    for meeting in Meeting.query.order_by(Meeting.id).all():
        try:
            db_sync.sync_compliance_risks(meeting, commit=False)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            print(f'[数据库迁移] 回填风险明细失败 meeting={meeting.id}: {exc}')


def _m6_default_settings():
    if not _table_exists('system_setting'):
        return
    from models import SystemSetting

    defaults = [
        ('data_retention_days', '', '会议数据保存天数，0 表示不自动清理'),
        ('analysis_max_concurrent', '', '整场分析并发上限（需重启生效）'),
    ]
    for key, value, description in defaults:
        if SystemSetting.query.get(key) is None:
            db.session.add(SystemSetting(key=key, value=value, description=description))
    db.session.commit()


def _m7_fix_risk_advisory():
    """修正历史同步记录：只有“偏离主题”类是仅提示，其余风险参与扣分。"""
    if not _table_exists('compliance_risk'):
        return
    db.session.execute(text(
        "UPDATE compliance_risk SET advisory = "
        "CASE WHEN category = '偏离主题' THEN 1 ELSE 0 END"))
    db.session.commit()


def _m8_add_minutes_outline():
    """2026-12-25：长会议分章要点的模型改写结果（minutes_outline）字段。"""
    if not _table_exists('meeting'):
        return
    _add_columns('meeting', [('minutes_outline', 'TEXT')])


def _m9_allow_null_compliance_score():
    """2026-12-25：合规评分允许为空。

    新闻发布会/记者会不套用金融/保险合规知识库，结果记为「不适用」
    （total_score 为 NULL，score_level='不适用'）。SQLite 不支持直接修改列约束，
    按官方推荐方式重建表：新建表 → 复制数据 → 删除旧表 → 重命名。
    重建期间不开启外键强制（本项目连接未开 PRAGMA foreign_keys），
    compliance_risk.report_id 里保存的 id 在复制后保持不变。
    """
    if not _table_exists('compliance_report'):
        return
    columns = inspect(db.engine).get_columns('compliance_report')
    target = next((c for c in columns if c['name'] == 'total_score'), None)
    if target is None or target.get('nullable', True):
        return  # 已经是可空（新库建表即为可空），或表结构没有 total_score
    row = db.session.execute(text(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='compliance_report'"
    )).fetchone()
    ddl = (row[0] if row else '') or ''
    new_ddl = re.sub(r'(?i)(total_score\s+FLOAT)\s+NOT NULL', r'\1', ddl, count=1)
    if not new_ddl or new_ddl == ddl:
        print('[数据库迁移] compliance_report.total_score 约束未改动（DDL 无法匹配，跳过）')
        return
    new_table = '_compliance_report_v9'
    new_ddl = re.sub(
        r'(?im)^\s*CREATE\s+TABLE\s+["`\[]?compliance_report["`\]]?',
        f'CREATE TABLE {new_table}', new_ddl, count=1)
    names = ', '.join(f'"{c["name"]}"' for c in columns)
    db.session.execute(text(f'DROP TABLE IF EXISTS {new_table}'))
    db.session.execute(text(new_ddl))
    db.session.execute(text(
        f'INSERT INTO {new_table} ({names}) SELECT {names} FROM compliance_report'))
    db.session.execute(text('DROP TABLE compliance_report'))
    db.session.execute(text(f'ALTER TABLE {new_table} RENAME TO compliance_report'))
    db.session.commit()
    print('[数据库迁移] compliance_report.total_score 已允许为空（不适用场景）')


MIGRATIONS = [
    (1, 'legacy_meeting_columns', _m1_legacy_meeting_columns),
    (2, 'meeting_org_columns', _m2_meeting_org_columns),
    (3, 'backfill_speakers', _m3_backfill_speakers),
    (4, 'backfill_structured', _m4_backfill_structured),
    (5, 'backfill_compliance_risks', _m5_backfill_compliance_risks),
    (6, 'default_settings', _m6_default_settings),
    (7, 'fix_risk_advisory', _m7_fix_risk_advisory),
    (8, 'add_minutes_outline', _m8_add_minutes_outline),
    (9, 'allow_null_compliance_score', _m9_allow_null_compliance_score),
]


# ---------------------------------------------------------------------------
# 执行入口
# ---------------------------------------------------------------------------

def get_applied_versions():
    """返回已执行的迁移版本集合（表不存在时返回空集合）。"""
    try:
        if not _table_exists('schema_migration'):
            return set()
        rows = db.session.execute(text('SELECT version FROM schema_migration')).fetchall()
        return {int(row[0]) for row in rows}
    except Exception:
        try:
            db.session.rollback()
        except Exception:
            pass
        return set()


def run_migrations(verbose=True):
    """
    依次执行尚未应用的迁移；单个迁移失败只回滚自己并记录日志（不阻塞启动），
    已成功的迁移会被记录，下次启动只重试失败的那个。
    返回 {'applied': [本次执行的版本], 'skipped': [...], 'failed': [...]}
    """
    result = {'applied': [], 'skipped': [], 'failed': []}
    try:
        db.session.execute(text(
            'CREATE TABLE IF NOT EXISTS schema_migration ('
            'version INTEGER PRIMARY KEY, name VARCHAR(100), applied_at DATETIME)'))
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        print(f'[数据库迁移] 无法创建 schema_migration 表: {exc}')
        result['failed'].append('init')
        return result

    applied = get_applied_versions()
    for version, name, func in MIGRATIONS:
        if version in applied:
            result['skipped'].append(version)
            continue
        try:
            func()
            db.session.execute(text(
                'INSERT INTO schema_migration (version, name, applied_at) '
                'VALUES (:version, :name, :applied_at)'),
                {'version': version, 'name': name,
                 'applied_at': __import__('datetime').datetime.now().isoformat(
                     sep=' ', timespec='seconds')})
            db.session.commit()
            result['applied'].append(version)
            if verbose:
                print(f'[数据库迁移] 已执行 v{version} {name}')
        except Exception as exc:
            db.session.rollback()
            result['failed'].append(version)
            print(f'[数据库迁移] v{version} {name} 失败（下次启动重试）: {exc}')
    return result


def default_retention_days(fallback=0):
    """读取 system_setting 中的 data_retention_days，读不到返回 fallback。"""
    try:
        from models import SystemSetting
        row = SystemSetting.query.get('data_retention_days')
        if row is None or row.value in (None, ''):
            return int(fallback or 0)
        return max(0, int(row.value))
    except Exception:
        return int(fallback or 0)
