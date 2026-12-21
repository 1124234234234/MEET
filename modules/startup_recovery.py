"""
启动自愈：程序异常退出后，未完成的会议不会永远卡在「处理中」。

场景：上传或实时会议的分析在后台线程里跑，服务被强制关闭、进程崩溃或被重启时，
线程随进程一起消失；数据库里该会议仍是 status='processing'，既没有失败提示，
也没有重跑入口，用户只能看到一场永远「处理中」的会议。

启动时（main() 里、开始监听前）调用 recover_interrupted_meetings(app)：
  1. 找出所有 status='processing' 的会议 —— 服务刚启动，不可能有分析线程在跑，
     它们一定是上次没跑完的残留；
  2. 改写为 failed，摘要为空时写明中断原因；
  3. 重新生成该会议的三份文档（至少注明分析未完成），刷新 documents_dir；
  4. 返回被恢复的会议 id 列表，便于日志与测试。

注意：本项目按单进程部署（Flask 开发服务器 / socketio.run 单进程）。若将来改成
多进程/多 worker 部署，这个「启动即判定为残留」的假设需要改成按心跳判断。
"""
from datetime import datetime

INTERRUPTED_SUMMARY = ('分析未完成：服务在分析过程中中断（程序被关闭或异常退出）。'
                       '请点击「重新分析」重试。')


def recover_interrupted_meetings(app):
    """
    把上次中断遗留下来的「处理中」会议标成失败并刷新文档。

    必须在服务开始监听前调用；返回被恢复的会议 id 列表。
    """
    from models import db, Meeting, Transcription
    from modules import minutes_writer

    recovered = []
    with app.app_context():
        try:
            stale = (Meeting.query.filter_by(status='processing')
                     .order_by(Meeting.id).all())
        except Exception as exc:
            print(f'[启动恢复] 查询未完成会议失败: {exc}')
            return recovered
        stale_ids = [meeting.id for meeting in stale]
        for meeting_id in stale_ids:
            try:
                meeting = Meeting.query.get(meeting_id)
                if meeting is None or meeting.status != 'processing':
                    continue
                meeting.status = 'failed'
                if not (meeting.summary or '').strip():
                    meeting.summary = INTERRUPTED_SUMMARY
                db.session.commit()
            except Exception as exc:
                db.session.rollback()
                print(f'[启动恢复] 会议 {meeting_id} 标记失败时出错: {exc}')
                continue
            try:
                segments = [t.to_dict() for t in
                            Transcription.query.filter_by(meeting_id=meeting_id)
                            .order_by(Transcription.start_time).all()]
                stored = minutes_writer.write_documents(meeting, segments, compliance=None)
                if stored and stored.get('directory'):
                    meeting.documents_dir = stored['directory']
                    db.session.commit()
            except Exception as exc:
                db.session.rollback()
                print(f'[启动恢复] 会议 {meeting_id} 刷新文档失败: {exc}')
            recovered.append(meeting_id)
            print(f'[启动恢复] 会议 {meeting_id} 上次分析被中断，已标记为失败，可点击「重新分析」')
        if recovered:
            print(f'[启动恢复] 共恢复 {len(recovered)} 场未完成会议: {recovered} '
                  f'({datetime.now().strftime("%Y-%m-%d %H:%M:%S")})')
        return recovered
