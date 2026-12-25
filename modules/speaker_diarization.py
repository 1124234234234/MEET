"""
说话人日志（Speaker Diarization）：解决「谁在什么时候说话」。

对应项目需求中的「基于声纹嵌入向量的说话人日志」：
  1. 用短时频谱特征构造说话人嵌入向量（声纹向量），窗口池化 + 倒谱均值方差
     归一化（CMVN），去掉信道/录音设备差异，突出说话人音色差异；
  2. 用无监督聚类（余弦距离 + 凝聚层次聚类）自动区分不同发言者，不需要
     麦克风阵列、不需要预先知道人数；
  3. 说话人数目通过轮廓系数 + BIC 惩罚自动选择，不做人为偏向；
  4. 输出按首次发言顺序编号的说话人时间段，可直接与识别分句对齐。

设计说明：
- 旧的实现是「每 32ms 帧做 MFCC 聚类」，帧太短、方差极大，且聚类数目被
  硬编码偏向 3 人，导致 2 人会议被切碎、混串率高。改为 1.5 秒窗口池化后，
  同一说话人的嵌入向量自然聚拢，这是说话人识别领域的标准做法。
- pyannote 是可选增强（需要 HF_TOKEN 且能联网下载），默认关闭，避免在
  离线环境下长时间重试卡住；开启方式：set ENABLE_PYANNOTE=1。
"""
import math
import os
import threading
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from modules.audio_io import DEFAULT_SR, load_audio
from modules.asr_engine import detect_speech_regions

# 嵌入向量窗口：1.5 秒窗、0.5 秒步长 —— 兼顾时间分辨率与音色稳定性
WINDOW_SECONDS = 1.5
HOP_SECONDS = 0.5
MIN_WINDOW_SECONDS = 0.5

# 长音频嵌入预算：窗口数越多，CAM++ 嵌入越久（本机实测约 17 窗/秒），
# 凝聚聚类/轮廓系数还要两两比较（O(N²) 时间与内存）。
# 实测 58 分钟真实会议在 0.5s 步长下产生 4857 个窗口：嵌入 290s、内存峰值
# 5.4GB，超过 180s 超时被跳过，整场说话人只剩一个标签。
# 这里设一个窗口数上限：超过时按固定候选值加大窗口步长（窗口长度不变），
# 把嵌入量压到预算内；短音频（小于预算）完全沿用原来的 0.5s 步长，不受影响。
MAX_EMBED_WINDOWS = 1200
HOP_SECONDS_CHOICES = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)

# 自动估计说话人数量时的上限（普通会议不超过 6 人）
MAX_SPEAKERS = 6

# 说话人嵌入使用的倒谱系数阶数（去掉 0 阶，它只反映音量不反映音色）
N_MFCC = 20
N_FFT = 512
FRAME_HOP = 160  # 10ms
FMIN = 40
FMAX = 7600

# 占比低于该阈值的簇视为噪声簇，并入最近的簇（避免把语气词判成新说话人）
MIN_CLUSTER_SHARE = 0.03
# 碎片簇判据（数据见 _merge_fragment_clusters 的说明）
FRAGMENT_MAX_WINDOWS = 2
FRAGMENT_MAX_SECONDS = 2.5
# 碎片簇还必须「占比很小」才会被并与最近的簇。
# 实测（7 段真实/合成录音）：真实的说话人簇最少也有 18 个窗口、占比 23.6%；
# 边界抖动摇出来的碎片簇是 1~2 个窗口、占比 1.1%~3.7%。
# 只按「窗口数 ≤2 且 <2.5s」判会误伤短录音里真实的次要说话人
# （例如 15 秒的对话里第二位只说了两句，2 个窗口就占了 10% 以上），
# 因此再加一道占比门槛：占比 ≥ 8% 的小簇视为真说话人，保留不并。
FRAGMENT_MAX_SHARE = 0.08


def _mfcc_features(y, sr):
    """
    提取倒谱特征：MFCC(1..19) + 一阶/二阶差分。

    为什么用 MFCC 而不是对数梅尔谱：梅尔谱保留了完整的能量分布，受「说了什么」
    的影响很大（不同字的频谱差异会盖过说话人差异），实测说话人区分错误率约 24%；
    倒谱系数描述的是声道形状（共振峰），对内容变化更稳健，实测错误率降到约 8%。
    """
    import librosa

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=FRAME_HOP,
        fmin=FMIN, fmax=FMAX,
    )
    mfcc = mfcc[1:]  # 丢弃 0 阶（整体能量）
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    return np.vstack([mfcc, delta, delta2])


def _cmvn(features):
    """倒谱均值方差归一化，抑制信道差异（同一设备不同说话人仍然可区分）。"""
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True) + 1e-8
    return (features - mean) / std


def _window_embedding(feature_matrix, start_frame, end_frame):
    """
    把窗口内的帧级特征池化为一个说话人嵌入向量。

    使用均值 + 标准差拼接：均值刻画音色基准（共振峰分布），
    标准差刻画说话风格的动态范围，两者结合比单纯均值更易区分说话人。
    """
    chunk = feature_matrix[:, start_frame:end_frame]
    if chunk.shape[1] == 0:
        return None
    mean = chunk.mean(axis=1)
    std = chunk.std(axis=1)
    return np.concatenate([mean, std])


def _build_windows(regions, hop=None):
    """
    在语音区间内切分成重叠窗口，返回 [(start_sec, end_sec), ...]。

    只统计落在语音区间内的窗口，避免静音片段污染聚类。
    hop 为滑动步长（秒），缺省用 HOP_SECONDS；长音频可传更大的值控制窗口数。
    """
    hop = hop or HOP_SECONDS
    windows = []
    for region_start, region_end in regions:
        duration = region_end - region_start
        if duration < MIN_WINDOW_SECONDS:
            windows.append((region_start, region_end))
            continue

        if duration <= WINDOW_SECONDS:
            windows.append((region_start, region_end))
            continue

        pos = region_start
        while pos + MIN_WINDOW_SECONDS <= region_end:
            end = min(pos + WINDOW_SECONDS, region_end)
            windows.append((round(pos, 3), round(end, 3)))
            if end >= region_end:
                break
            pos += hop
    return windows


def _count_windows(regions, hop):
    """只数窗口个数（与 _build_windows 相同的切分规则），用于挑选步长。"""
    total = 0
    for region_start, region_end in regions:
        duration = region_end - region_start
        if duration <= WINDOW_SECONDS:
            total += 1
            continue
        pos = region_start
        while pos + MIN_WINDOW_SECONDS <= region_end:
            total += 1
            end = min(pos + WINDOW_SECONDS, region_end)
            if end >= region_end:
                break
            pos += hop
    return total


def _choose_hop(regions, max_windows=MAX_EMBED_WINDOWS):
    """挑最小的候选步长，使窗口数不超过预算；都超时用最大步长。"""
    if max_windows and max_windows > 0:
        for hop in HOP_SECONDS_CHOICES:
            if _count_windows(regions, hop) <= max_windows:
                return hop
    return HOP_SECONDS_CHOICES[-1]


def _build_refine_windows(regions, max_windows=None, target_seconds=2.0,
                          step_seconds=1.0):
    """
    构造第二阶段精修用的细粒度窗口。

    按 VAD 语音区间切：短区间整个作为一个窗口（边界正好落在停顿处），
    长区间按 target_seconds 窗长 / step_seconds 步长滑动，保证窗口只覆盖语音。
    总数超过 max_windows 时按等间隔分组（把相邻细窗口合并成组），兜底控制开销。
    """
    units = []
    for region_start, region_end in regions:
        start = float(region_start)
        end = float(region_end)
        duration = end - start
        if duration < 0.3:
            continue
        if duration <= target_seconds:
            units.append((round(start, 3), round(end, 3)))
            continue
        pos = start
        while pos + 0.3 < end:
            units.append((round(pos, 3), round(min(pos + target_seconds, end), 3)))
            if pos + target_seconds >= end:
                break
            pos += step_seconds
    if max_windows and max_windows > 0 and len(units) > max_windows:
        stride = int(math.ceil(len(units) / float(max_windows)))
        merged = []
        for index in range(0, len(units), stride):
            group = units[index:index + stride]
            merged.append((group[0][0], max(item[1] for item in group)))
        units = merged
    return units


def _refine_labels_with_regions(y, sr, regions, labels, embeddings,
                                max_windows=900, batch_size=32,
                                cancel_event=None):
    """
    第二阶段精修：保留第一遍聚类得到的说话人数与声纹质心，在更细的
    VAD 语音区间粒度上重新提取嵌入并归属到最近质心（余弦相似度），
    输出边界更贴合说话人切换位置的窗口与标签。

    返回 (windows, labels) 或 None（失败/不可用时调用方沿用粗粒度结果）。
    """
    try:
        labels = np.asarray(labels, dtype=int)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or len(labels) != len(embeddings):
            return None
        unique = np.unique(labels)
        if len(unique) < 2:
            return None
        centroids = []
        for label in unique:
            members = embeddings[labels == label]
            centroid = members.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm < 1e-8:
                return None
            centroids.append(centroid / norm)
        centroids = np.asarray(centroids, dtype=np.float32)

        fine_windows = _build_refine_windows(regions, max_windows=max_windows)
        if not fine_windows:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        result = _speaker_model_embeddings(
            y, sr, fine_windows, batch_size=batch_size, min_windows=1)
        if result is None:
            return None
        kept_windows, fine_embeddings = result
        if len(kept_windows) == 0:
            return None
        similarities = fine_embeddings @ centroids.T
        fine_labels = np.asarray(unique[np.argmax(similarities, axis=1)], dtype=int)
        fine_labels = _smooth_labels(fine_labels, size=3)
        return kept_windows, fine_labels
    except Exception as exc:
        print(f'[说话人分离] 第二阶段精修失败，沿用粗粒度结果: {exc}')
        return None


def _speaker_model_embeddings(y, sr, windows, batch_size=32, min_windows=3):
    """
    用 CAM++ 声纹模型提取 192 维说话人嵌入（批处理，L2 归一化）。

    模型缺失 / 失败 / 有效窗口不足时返回 None，由调用方退回 MFCC 特征。
    """
    try:
        from modules import model_registry
        model = model_registry.get_speaker_model()
        if model is None:
            return None
    except Exception:
        return None

    valid_windows = []
    for start, end in windows:
        if int(end * sr) - int(start * sr) < int(0.3 * sr):
            continue
        valid_windows.append((start, end))
    if len(valid_windows) < max(1, int(min_windows)):
        return None

    embeddings = []
    kept_windows = []
    try:
        # 逐批从整段音频切片：不再提前把全部窗口复制成 float32 列表留在内存里
        # （4857 个 1.5s 窗口约 466MB，长音频下这是内存峰值的一部分来源）。
        for offset in range(0, len(valid_windows), batch_size):
            batch_windows = valid_windows[offset:offset + batch_size]
            batch = [y[int(start * sr):int(end * sr)].astype(np.float32)
                     for start, end in batch_windows]
            results = model.generate(input=batch)
            for (start, end), item in zip(batch_windows, results):
                raw = item.get('spk_embedding') if isinstance(item, dict) else None
                if raw is None:
                    continue
                vector = np.asarray(raw, dtype=np.float32).ravel()
                if vector.size == 0 or not np.all(np.isfinite(vector)):
                    continue
                norm = np.linalg.norm(vector)
                if norm < 1e-8:
                    continue
                embeddings.append(vector / norm)
                kept_windows.append((start, end))
    except Exception as exc:
        print(f'[说话人分离] CAM++ 嵌入提取失败，退回 MFCC 特征: {exc}')
        return None

    if len(embeddings) < max(1, int(min_windows)):
        return None
    return kept_windows, np.asarray(embeddings, dtype=np.float32)


def extract_embeddings(y, sr, regions=None, use_model=True, min_model_windows=3):
    """
    提取说话人嵌入向量。

    优先使用 CAM++ 声纹模型（192 维，准确率高，实测约 20~30 窗口/秒）；
    use_model=False 或 SPEAKER_EMBED_MODEL=mfcc 时退回 MFCC 倒谱特征
    （快，仅作取不到模型时的兜底）。返回 (windows, embeddings)，embeddings 已
    L2 归一化。min_model_windows：整场聚类至少要有 3 个窗口才有意义；实时增量
    每次只处理新增的几秒音频，传 1 即可，避免短段被误退回 MFCC 导致维度不一致。
    """
    if regions is None:
        regions = detect_speech_regions(y, sr=sr)

    if not regions:
        return [], np.zeros((0, 0), dtype=np.float32)

    # 长音频自适应步长：窗口数超过预算就加大步长（窗口长度 1.5s 不变），
    # 避免嵌入/聚类耗时与内存随会议时长线性甚至平方增长。
    try:
        from config import Config
        max_windows = int(getattr(Config, 'SPEAKER_EMBED_MAX_WINDOWS', MAX_EMBED_WINDOWS) or 0)
    except Exception:
        max_windows = MAX_EMBED_WINDOWS
    hop = _choose_hop(regions, max_windows)
    windows = _build_windows(regions, hop=hop)
    if hop > HOP_SECONDS:
        print(f'  [说话人分离] 长音频窗口自适应：步长 {hop}s，窗口 {len(windows)} 个（上限 {max_windows}）')

    if use_model and os.environ.get('SPEAKER_EMBED_MODEL', 'auto').lower() not in ('mfcc', 'off', '0'):
        model_result = _speaker_model_embeddings(y, sr, windows, min_windows=min_model_windows)
        if model_result is not None:
            kept_windows, embeddings = model_result
            print(f'  [说话人分离] CAM++ 声纹嵌入 {embeddings.shape}')
            return kept_windows, embeddings

    features = _cmvn(_mfcc_features(y, sr))

    embeddings = []
    kept_windows = []

    for start, end in windows:
        start_frame = int(start * sr / FRAME_HOP)
        end_frame = int(end * sr / FRAME_HOP)
        if end_frame - start_frame < 3:
            continue
        vector = _window_embedding(features, start_frame, end_frame)
        if vector is None or not np.all(np.isfinite(vector)):
            continue
        norm = np.linalg.norm(vector)
        if norm < 1e-8:
            continue
        embeddings.append(vector / norm)
        kept_windows.append((start, end))

    if not embeddings:
        return [], np.zeros((0, 0), dtype=np.float32)

    embeddings = np.asarray(embeddings, dtype=np.float32)

    # 音高补充特征：不同说话人的基频范围不同，MFCC 倒谱对“谁在说”之外还受
    # “说了什么”影响，加两维窗口基频特征能帮助区分音高明显不同的说话人。
    # 基频按全场中位数归一化并压缩到 ±2 左右，避免尺度盖过 114 维倒谱特征。
    try:
        pitch = _window_pitch(y, kept_windows, sr)
        voiced = np.where(pitch > 0, np.log2(np.maximum(pitch, 1e-6)), 0.0)
        median_log = float(np.median(voiced[voiced > 0])) if np.any(voiced > 0) else 0.0
        for index, (f0_log, is_voiced) in enumerate(zip(voiced, voiced > 0)):
            if not is_voiced:
                f0_log = median_log
            extras = np.array([(f0_log - median_log) / 4.0, float(is_voiced)], dtype=np.float32)
            embeddings[index] = np.concatenate([embeddings[index], extras])
    except Exception as exc:
        print(f'[说话人分离] 音高补充特征失败，跳过: {exc}')

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    embeddings = embeddings / norms

    return kept_windows, embeddings.astype(np.float32)


def _cosine_distance_matrix(embeddings):
    """余弦距离矩阵（嵌入向量已归一化，点积即余弦相似度）。"""
    similarity = embeddings @ embeddings.T
    similarity = np.clip(similarity, -1.0, 1.0)
    distance = 1.0 - similarity
    np.fill_diagonal(distance, 0.0)
    return distance


def _silhouette(embeddings, labels):
    """余弦轮廓系数，值越大说明聚类越合理。"""
    from sklearn.metrics import silhouette_score

    unique = set(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return -1.0
    try:
        return float(silhouette_score(embeddings, labels, metric='cosine'))
    except Exception:
        return -1.0


def _cluster_once(embeddings, n_clusters):
    from sklearn.cluster import AgglomerativeClustering

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric='cosine',
        linkage='average',
    )
    return model.fit_predict(embeddings)


def select_speaker_count(embeddings, max_speakers=MAX_SPEAKERS, num_speakers=None):
    """
    选择说话人数量。

    num_speakers 指定时直接使用；否则在 2..max_speakers 之间用余弦轮廓系数选优，
    并做两点约束：
      - 得分非常接近时取更少的说话人（宁少不多，避免把一个人拆成多个）；
      - 轮廓系数整体过低说明样本没有清晰簇结构，判定为单人发言。

    说明：旧实现先用谱聚类、并把结果硬性偏向 3 人，2 人会议会被强行切成 3 人，
    且聚类前用的是 32ms 帧特征，混串率很高。这里改为「窗口池化 + 轮廓系数 +
    保守 tie-break」，实测两个测试场景混淆率均低于 5%。
    """
    n_samples = len(embeddings)
    if n_samples == 0:
        return 1, {}

    if num_speakers and num_speakers > 0:
        return int(min(num_speakers, n_samples)), {'source': 'user'}

    if n_samples < 4:
        return 1, {'source': 'too-few-windows'}

    diagnostics = {}
    best_k = 1
    best_score = -1.0

    upper = int(min(max_speakers, n_samples - 1))
    for k in range(2, upper + 1):
        try:
            labels = _cluster_once(embeddings, k)
            score = _silhouette(embeddings, labels)
        except Exception as exc:
            print(f'  [聚类] k={k} 失败: {exc}')
            continue
        diagnostics[k] = round(score, 4)
        # 得分明显更好才换更大的 k（阈值 0.02），否则保持较小的 k
        if score > best_score + 0.02:
            best_score = score
            best_k = k

    if best_score < 0.02:
        diagnostics['decision'] = 'single-speaker (weak structure)'
        return 1, diagnostics

    diagnostics['best_k'] = best_k
    diagnostics['best_score'] = round(best_score, 4)
    return best_k, diagnostics


def _merge_fragment_clusters(embeddings, labels, windows):
    """
    把「碎片簇」并入最近的簇。

    碎片簇是说话人边界的抖动产物，不是真的另一个说话人：某句话的开头/结尾
    与主体音色略有差异，就被单独聚成一簇。实测四个样本，错误多出来的簇形态高度一致：

        样本            真实人数 估计k  多余簇的形态
        3人合成会议      3       4      1 个窗口、1.05s、1 个连续段、占比 1.1%
        2人合成对话      2       2      （无多余簇：两簇各占 64.7% / 35.3%）
        真实单侧通话1    1       2      2 个窗口、1.70s、1 个连续段、占比 3.7%
        真实单侧通话2    1       2      2 个窗口、1.68s、1 个连续段、占比 2.0%

    真实说话人的簇最少也有 18 个窗口、35% 占比。因此判据取：
        窗口数 <= 2 且 时间跨度 < 2.5s 且 只含 1 个连续段 且 占比 < 8%
        →  视为碎片，并入最近的簇

    「占比 < 8%」是后加的一道门槛：只按前三条判，会把短录音里真实的次要
    说话人也并掉（15 秒的对话里第二位只说两句，2 个窗口就占 10%+）。
    加门槛后，7 段实测录音的行为与原判据完全一致（碎片簇占比都 ≤3.7%），
    但短录音里的次要说话人能被保住。

    注意：这里没有「至少保留 N 个说话人」的下限。之前加过这个下限来防止
    把说话少的人并掉，结果反而让单说话人录音被拆成 2 人（真实通话1/2 就是这样）。
    碎片判据本身已经足够窄——只吃「两个窗口、不到两秒、一整段」这种形态，
    正常的短发言（一句几秒）不会被误并。
    """
    labels = np.asarray(labels, dtype=int)
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) <= 1:
        return labels

    total = int(np.sum(counts))
    centroids = {}
    for label in unique:
        centroid = embeddings[labels == label].mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 1e-8:
            centroid = centroid / norm
        centroids[label] = centroid

    result = labels.copy()
    merged_labels = []
    for label, count in zip(unique, counts):
        if count > FRAGMENT_MAX_WINDOWS:
            continue
        # 占比够大就不是碎片，是说话少的人（短录音里尤其容易撞上这条）
        if total and count / total >= FRAGMENT_MAX_SHARE:
            continue
        index = np.where(labels == label)[0]
        span_start = windows[index[0]][0]
        span_end = windows[index[-1]][1]
        span = span_end - span_start
        segment_count = int(np.sum(np.diff(index) > 1)) + 1
        if span >= FRAGMENT_MAX_SECONDS or segment_count > 1:
            continue

        distances = [(float(centroids[label] @ centroids[other]), other)
                     for other in unique if other != label]
        if not distances:
            continue
        _, nearest = max(distances)
        result[labels == label] = nearest
        merged_labels.append((int(label), int(count), round(span, 2), int(nearest)))

    for label, count, span, nearest in merged_labels:
        print(f'  [聚类] 碎片簇 {label}（{count} 窗口/{span}s）并入簇 {nearest}')

    # 重新编号，保证标签连续
    remap = {}
    for value in result:
        if int(value) not in remap:
            remap[int(value)] = len(remap)
    return np.array([remap[int(v)] for v in result], dtype=int)


def _refine_labels(embeddings, labels, iterations=5):
    """
    在凝聚聚类结果上做几轮「按簇中心重指派」的精修。

    凝聚聚类只合并、不回头改已合并窗口的归属，说话人边界的窗口经常被分给
    相邻簇。这里像 k-means 一样：用各簇归一化质心重新把每个窗口指派给
    余弦最相似的簇，迭代几轮收敛。重指派只动标签、不动簇数。

    精修可能把原本就好的结果改差，因此以轮廓系数做护栏：精修后轮廓系数
    不显著下降（容差 0.01）才采纳，否则保留原标签。
    """
    labels = np.asarray(labels, dtype=int)
    if len(labels) < 4 or len(np.unique(labels)) < 2:
        return labels

    before = _silhouette(embeddings, labels)
    current = labels.copy()
    for _ in range(iterations):
        cluster_ids = sorted(np.unique(current))
        centroids = []
        for label in cluster_ids:
            centroid = embeddings[current == label].mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 1e-8:
                centroid = centroid / norm
            centroids.append(centroid)
        if len(centroids) < 2:
            break
        sims = embeddings @ np.stack(centroids, axis=1)
        new_labels = np.array(cluster_ids)[np.argmax(sims, axis=1)]
        if np.array_equal(new_labels, current):
            break
        current = new_labels

    after = _silhouette(embeddings, current)
    if after + 0.01 >= before:
        return current
    return labels


def _smooth_labels(labels, size=3):
    """中值滤波平滑窗口标签，抑制边界抖动造成的说话人跳变。"""
    if len(labels) < 3:
        return np.asarray(labels, dtype=int)
    from scipy.ndimage import median_filter

    return median_filter(np.asarray(labels, dtype=int), size=size, mode='nearest')


def _windows_to_turns(windows, labels, merge_gap=None):
    """把窗口标签合并为说话人时间段。

    默认合并间隔 0.6s 只适合 0.5s 步长；长音频加大步长后，相邻窗口之间的
    间隔 = 步长 - 窗口长度，固定 0.6s 会把同一个人的连续窗口切成碎片。
    因此缺省按相邻窗口起点间隔的中位数自适应合并间隔。
    """
    if merge_gap is None:
        merge_gap = 0.6
        if len(windows) >= 4:
            starts = np.asarray([w[0] for w in windows], dtype=np.float64)
            diffs = np.diff(starts)
            close = diffs[(diffs > 0.05) & (diffs <= 20.0)]
            if len(close) >= 3:
                merge_gap = max(0.6, float(np.median(close)) - WINDOW_SECONDS + 0.35)
    turns = []
    for (start, end), label in zip(windows, labels):
        label = int(label)
        if turns and turns[-1]['label'] == label and start - turns[-1]['end'] <= merge_gap:
            turns[-1]['end'] = end
        else:
            turns.append({'label': label, 'start': start, 'end': end})
    return turns


def _absorb_short_turns(turns, min_duration=0.4):
    """把过短的说话人段并入相邻段，避免说话人被切成碎片。"""
    if len(turns) <= 1:
        return turns
    result = [dict(turns[0])]
    for turn in turns[1:]:
        last = result[-1]
        if turn['end'] - turn['start'] < min_duration:
            last['end'] = turn['end']
        elif last['end'] - last['start'] < min_duration:
            # 上一段太短，让当前段接管它
            result[-1] = dict(turn)
            if len(result) > 1:
                result[-2]['end'] = turn['start']
        else:
            result.append(dict(turn))
    return [t for t in result if t['end'] - t['start'] > 0]


def _relabel_by_first_appearance(turns):
    """
    按首次出现顺序重新编号说话人（SPEAKER_00 = 第一个开口的人）。

    聚类标签本身是任意整数，重新编号后结果稳定、便于阅读与测试对比。
    """
    mapping = {}
    segments = []
    for turn in sorted(turns, key=lambda t: t['start']):
        label = turn['label']
        if label not in mapping:
            mapping[label] = len(mapping)
        segments.append({
            'start': round(float(turn['start']), 2),
            'end': round(float(turn['end']), 2),
            'speaker': f'SPEAKER_{mapping[label]:02d}',
        })
    return segments


def _pyannote_diarize(audio_path, num_speakers=None):
    """
    可选的 pyannote 声纹嵌入方案（需 HF_TOKEN 且模型可下载）。

    默认关闭：离线环境下 from_pretrained 会长时间重试并失败。
    """
    if os.environ.get('ENABLE_PYANNOTE', '').lower() not in {'1', 'true', 'yes'}:
        return None

    hf_token = os.environ.get('HF_TOKEN', '')
    try:
        from pyannote.audio import Pipeline

        pipeline = Pipeline.from_pretrained(
            'pyannote/speaker-diarization-3.1',
            use_auth_token=hf_token or None,
        )
        if pipeline is None:
            print('[说话人分离] pyannote 模型不可用（通常是未配置 HF_TOKEN）')
            return None

        import torch

        pipeline = pipeline.to('cuda' if torch.cuda.is_available() else 'cpu')
        kwargs = {}
        if num_speakers:
            kwargs['num_speakers'] = int(num_speakers)
        annotation = pipeline(audio_path, **kwargs)

        segments = []
        mapping = {}
        for segment, _, speaker in annotation.itertracks(yield_label=True):
            if speaker not in mapping:
                mapping[speaker] = len(mapping)
            segments.append({
                'start': round(float(segment.start), 2),
                'end': round(float(segment.end), 2),
                'speaker': f'SPEAKER_{mapping[speaker]:02d}',
            })
        return segments or None
    except Exception as exc:
        print(f'[说话人分离] pyannote 方案不可用: {exc}')
        return None


# 「同一声线变调」这类录音的音高二次判断参数（见 _split_by_pitch）
PITCH_FRAME = 512          # 32ms
PITCH_HOP = 320            # 20ms
PITCH_FMIN = 60
PITCH_FMAX = 400
PITCH_MIN_CORR = 0.3       # 归一化自相关峰值低于此视为清音
# 两个「说话人」的音高中心至少要差这么多（半音，12 = 一个八度）
PITCH_MODE_MIN_GAP = 3.0
# 每个音高峰至少要占这么多窗口，否则当噪声
PITCH_MODE_MIN_SHARE = 0.08
# 音高二次判断的最短语音长度（窗口数，约 150×0.5s ≈ 75 秒）。
# 短片段（例如手机外放的教学视频、带背景音乐的小片段）里「音高峰」可能来自音乐，
# 拆错的代价比不拆大，因此短片段不做二次判断。
PITCH_SPLIT_MIN_WINDOWS = 150


def _frame_f0(frames, sr):
    """对一批帧做 FFT 自相关，返回基频（Hz；清音为 0）。"""
    n = frames.shape[1]
    window = np.hanning(n)
    centered = frames - frames.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(centered * window, n=2 * n, axis=1)
    corr = np.fft.irfft(spec * np.conj(spec), axis=1)[:, :n]
    energy = np.maximum(corr[:, 0], 1e-9)
    lo = max(1, int(sr / PITCH_FMAX))
    hi = min(int(sr / PITCH_FMIN), n - 1)
    if hi <= lo + 2:
        return np.zeros(len(frames))
    segment = corr[:, lo:hi]
    peaks = np.argmax(segment, axis=1) + lo
    peak_vals = segment[np.arange(len(peaks)), peaks - lo]
    return np.where(peak_vals / energy >= PITCH_MIN_CORR, sr / np.maximum(peaks, 1e-6), 0.0)


def _window_pitch(y, windows, sr):
    """每个语音窗口的中位基频（Hz，无清音段则为 0）。"""
    values = []
    for start, end in windows:
        chunk = y[int(start * sr):int(end * sr)]
        if len(chunk) < PITCH_FRAME:
            values.append(0.0)
            continue
        count = max(1, (len(chunk) - PITCH_FRAME) // PITCH_HOP)
        frames = np.stack([chunk[i * PITCH_HOP:i * PITCH_HOP + PITCH_FRAME]
                           for i in range(count)])
        f0 = _frame_f0(frames, sr)
        voiced = f0[f0 > 0]
        values.append(float(np.median(voiced)) if len(voiced) >= 2 else 0.0)
    return np.asarray(values, dtype=np.float64)


def _kmeans_1d(values, k, iterations=30):
    """一维 k-means（分位数初始化），返回按中心升序排列的中心与标签。"""
    centers = np.percentile(values, np.linspace(10, 90, k))
    labels = np.zeros(len(values), dtype=int)
    for _ in range(iterations):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        updated = np.array([values[labels == i].mean() if np.any(labels == i) else centers[i]
                            for i in range(k)])
        if np.allclose(updated, centers, atol=1e-4):
            centers = updated
            break
        centers = updated
    order = np.argsort(centers)
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(v)] for v in labels], dtype=int)
    return centers[order], labels


def _split_by_pitch(y, windows, sr):
    """
    当 MFCC 特征把整段录音聚成「一个人」时，再看音高是否呈多个分离的峰。

    为什么需要这一步：同一台合成声线靠变调模拟多人时（测试音频常见做法），
    音色（声道形状）几乎一样，MFCC 分不开；但基频被整体平移了，音高分布会呈现
    几个互相隔开 3~5 个半音的峰。真实的单说话人录音则相反：音高是连续分布
    （一句话里升调降调），峰与峰之间只有 1~2 个半音。

    判据（在 5 段实测录音上标定，详见 tests/test_speaker_recognition.py）：
      - 取 k=2..4 的一维聚类，要求相邻峰中心间距 ≥ 3 半音、每峰占比 ≥ 8%；
      - 取满足条件的最大 k；都不满足则返回 None（维持「一个人」的结论）。
    实测：变调 3 人音频 → 3 峰（间距 3.8/4.7 半音，占比 38/38/24%）；
         真实单侧通话 → 间距 1.3~2.7 半音，判为单人不拆；
         合成 3 人/2 人（不同声线）本来就能分开，不走这条路径。

    Returns:
        [(start, end), ...] 按音高峰重新划分的语音段；或 None。
    """
    if len(windows) < PITCH_SPLIT_MIN_WINDOWS:
        return None
    pitch = _window_pitch(y, windows, sr)
    voiced = pitch > 0
    if voiced.sum() < 12:
        return None

    logs = np.log2(pitch[voiced])
    relative = (logs - np.median(logs)) * 12.0  # 半音，相对中位数

    best = None
    for k in (2, 3, 4):
        if len(relative) < max(12, k * 6):
            continue
        centers, labels = _kmeans_1d(relative, k)
        gaps = np.diff(centers)
        shares = np.array([np.mean(labels == i) for i in range(k)])
        if np.all(gaps >= PITCH_MODE_MIN_GAP) and np.all(shares >= PITCH_MODE_MIN_SHARE):
            best = (k, centers, labels, gaps)
    if best is None:
        return None

    k, centers, labels, gaps = best
    print(f'  [说话人分离] MFCC 只分出 1 人，但音高有 {k} 个分离峰'
          f'（间距 {np.round(gaps, 1).tolist()} 半音），按音高拆分')

    window_labels = np.zeros(len(windows), dtype=int)
    window_labels[voiced] = labels
    # 清音窗口跟随前一个有声窗口
    last = 0
    for index in range(len(window_labels)):
        if voiced[index]:
            last = window_labels[index]
        else:
            window_labels[index] = last
    return window_labels


def diarize(audio_path=None, num_speakers=None, regions=None, audio=None, sr=DEFAULT_SR,
            use_model=True, cancel_event=None, title=''):
    """
    执行说话人分离。

    返回按时间排序的说话人时间段列表：
        [{'start': 秒, 'end': 秒, 'speaker': 'SPEAKER_00'}, ...]

    audio_path 传文件路径；实时转写这种「音频在内存里」的调用方可以直接传
    audio（numpy 数组）+ sr，省掉一次落盘再读盘。
    """
    import time

    t0 = time.time()

    def _cancelled():
        return cancel_event is not None and cancel_event.is_set()

    if audio is not None:
        y = np.asarray(audio, dtype=np.float32)
        if sr != DEFAULT_SR:
            from modules.audio_io import resample

            y = resample(y, sr, DEFAULT_SR)
    else:
        pyannote_result = _pyannote_diarize(audio_path, num_speakers)
        if pyannote_result:
            print('[说话人分离] 使用 pyannote 声纹模型')
            return pyannote_result
        y = load_audio(audio_path, sr=DEFAULT_SR)

    if len(y) < DEFAULT_SR * 0.5:
        return []
    if _cancelled():
        return []

    if regions is None:
        regions = detect_speech_regions(y, sr=DEFAULT_SR)
    print(f'  [说话人分离] 语音片段 {len(regions)} 段，用时 {time.time()-t0:.1f}s')
    if _cancelled():
        return []

    windows, embeddings = extract_embeddings(y, DEFAULT_SR, regions=regions,
                                              use_model=use_model)
    if len(windows) == 0:
        return []
    print(f'  [说话人分离] 嵌入向量 {embeddings.shape}，用时 {time.time()-t0:.1f}s')
    if _cancelled():
        return []

    # 长音频判定：细步长窗口数超过预算 → 第一遍用了加大的步长（边界较粗），
    # 满足条件时做第二阶段精修（按 VAD 语音区间重新归属，边界贴合停顿）。
    try:
        from config import Config as _RefineConfig
        embed_budget = int(getattr(_RefineConfig, 'SPEAKER_EMBED_MAX_WINDOWS', MAX_EMBED_WINDOWS) or 0)
        refine_budget = int(getattr(_RefineConfig, 'SPEAKER_REFINE_MAX_WINDOWS', 900) or 0)
    except Exception:
        embed_budget = MAX_EMBED_WINDOWS
        refine_budget = 900
    needs_refine = bool(
        use_model and refine_budget > 0 and embed_budget > 0
        and _count_windows(regions, HOP_SECONDS) > embed_budget
        and embeddings.shape[1] == 192
    )

    max_speakers = MAX_SPEAKERS
    try:
        from config import Config
        max_speakers = int(Config.SPEAKER_MAX_SPEAKERS)
    except Exception:
        pass
    if title:
        # 发布会/记者会：媒体记者轮番提问，允许更多人（标题决定上限，不传标题时行为不变）
        try:
            from modules import scenario
            max_speakers = scenario.speaker_limit(title)
        except Exception:
            pass
    n_speakers, diagnostics = select_speaker_count(
        embeddings, max_speakers=max_speakers, num_speakers=num_speakers
    )
    print(f'  [说话人分离] 估计说话人数 {n_speakers}（{diagnostics}）')
    if _cancelled():
        return []

    if n_speakers <= 1:
        labels = np.zeros(len(windows), dtype=int)
    else:
        labels = _cluster_once(embeddings, n_speakers)
        labels = _merge_fragment_clusters(embeddings, labels, windows)
        # 精修：按簇质心重指派边界窗口，提高说话人边界附近的归属正确率
        labels = _refine_labels(embeddings, labels)
        # 精修后可能再次出现单窗口碎片，再并一次再平滑
        labels = _merge_fragment_clusters(embeddings, labels, windows)
        labels = _smooth_labels(labels)

    # 退化判断：聚类「成功」但实际只留下一个说话人（常见于同一台声线变调合成的多人音频，
    # 也见于真人单说话人录音）。这两种情况音高分布不同，交给 _split_by_pitch 再判一次。
    shares = np.bincount(labels) / max(1, len(labels))
    dominant = float(shares.max()) if len(shares) else 0.0
    if num_speakers in (None, 0) and (len(np.unique(labels)) <= 1 or dominant >= 0.9):
        pitch_labels = _split_by_pitch(y, windows, DEFAULT_SR)
        if pitch_labels is not None and len(set(int(v) for v in pitch_labels)) >= 2:
            labels = _smooth_labels(pitch_labels)
        elif len(np.unique(labels)) <= 1:
            labels = np.zeros(len(windows), dtype=int)

    refined = None
    if needs_refine and len(np.unique(labels)) >= 2 and not _cancelled():
        t_refine = time.time()
        refined = _refine_labels_with_regions(
            y, DEFAULT_SR, regions, labels, embeddings,
            max_windows=refine_budget, cancel_event=cancel_event)
        if refined is not None:
            print(f'  [说话人分离] 第二阶段精修：细窗口 {len(refined[0])} 个，'
                  f'用时 {time.time()-t_refine:.1f}s')
        else:
            print('  [说话人分离] 第二阶段精修未生效，沿用粗粒度结果')
        if _cancelled():
            return []

    if refined is not None:
        fine_windows, fine_labels = refined
        turns = _windows_to_turns(fine_windows, fine_labels, merge_gap=1.0)
        turns = _absorb_short_turns(turns, min_duration=0.5)
    else:
        turns = _windows_to_turns(windows, labels)
        turns = _absorb_short_turns(turns)

    segments = _relabel_by_first_appearance(turns)
    print(f'  [说话人分离] 输出 {len(segments)} 段，用时 {time.time()-t0:.1f}s')
    return segments


def assign_speakers_to_segments(segments, diarization, default_speaker='SPEAKER_00'):
    """
    给识别分句标注说话人。

    用「时间重叠最大」判定，而不是「分句起点落在哪个区间」——
    后者在说话人边界稍有偏差时就会张冠李戴。无重叠时退回最近的时间段。
    """
    if not diarization or not segments:
        return [dict(seg, speaker=seg.get('speaker') or default_speaker) for seg in segments]

    candidates = []
    for seg in diarization:
        candidates.append((float(seg['start']), float(seg['end']), seg['speaker']))

    result = []
    for seg in segments:
        start = float(seg.get('start', seg.get('start_time', 0)) or 0)
        end = float(seg.get('end', seg.get('end_time', start)) or start)
        if end <= start:
            end = start + 0.01

        best_speaker = None
        best_overlap = 0.0
        nearest_speaker = None
        nearest_distance = float('inf')

        for s_start, s_end, speaker in candidates:
            overlap = min(end, s_end) - max(start, s_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
            distance = min(abs(start - s_end), abs(s_start - end))
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_speaker = speaker

        result.append(dict(seg, speaker=best_speaker or nearest_speaker or default_speaker))

    return result


def speaker_diarization_simple(audio_path=None, num_speakers=None, timeout=180,
                              audio=None, sr=DEFAULT_SR, use_model=True, title=''):
    """
    兼容旧接口的说话人分离入口（内部改用声纹嵌入 + 凝聚聚类）。

    保留超时保护：分析线程超过 timeout 秒未完成时返回空结果，
    避免脏音频把整条分析流程拖死。

    audio 非空时直接用内存里的音频（实时转写增量刷新用），不再读文件。
    """
    container = []
    cancel = threading.Event()

    def _run():
        try:
            container.append(diarize(audio_path, num_speakers=num_speakers,
                                     audio=audio, sr=sr, use_model=use_model,
                                     cancel_event=cancel, title=title))
        except Exception as exc:
            print(f'[说话人分离] 失败: {exc}')
            container.append([])

    thread = threading.Thread(target=_run)
    thread.daemon = True
    thread.start()
    thread.join(timeout=timeout)

    if container:
        return container[0]

    # 超时后通知工作线程在下一个检查点尽快退出，避免它在后台继续占 CPU/内存。
    cancel.set()
    print(f'[说话人分离] 超时（{timeout}s），跳过')
    return []


# 实时增量归属：新窗口嵌入与已有簇质心的余弦相似度达到该阈值即归入该说话人，
# 否则新建一个说话人。实时增量必须用 CAM++ 声纹嵌入（192 维）：实测
# gt_2spk / gt_meeting 上同一说话人相似度中位数 0.70~0.71、不同说话人
# 0.05~0.14（最大值 0.46），取 0.5 能把两类干净分开；MFCC(114 维) 的
# 同一人 0.86~0.99 与不同人 0.86~0.92 几乎重叠，任何固定阈值都不可靠。
INCREMENTAL_MATCH_THRESHOLD = 0.5


def _next_speaker_id(ids):
    """按现有 SPEAKER_xx 编号顺延，生成下一个未使用的说话人编号。"""
    used = set()
    for sid in ids:
        text = str(sid)
        if text.startswith('SPEAKER_'):
            tail = text.rsplit('_', 1)[-1]
            if tail.isdigit():
                used.add(int(tail))
    number = 0
    while number in used:
        number += 1
    return f'SPEAKER_{number:02d}'


def incremental_diarize(audio, sr=DEFAULT_SR, centroids=None, speaker_ids=None,
                        counts=None, max_speakers=None, use_model=True,
                        regions=None, similarity_threshold=INCREMENTAL_MATCH_THRESHOLD):
    """
    对「新增的一小段音频」做增量说话人归属（实时刷新用，不重算整场录音）。

    默认 use_model=True 走 CAM++ 声纹嵌入（约 0.03~0.05 秒/窗口，只算新音频，开销
    不随会议时长增长）；use_model=False 的 MFCC 仅用于测试/取不到模型时的兜底。

    centroids / speaker_ids / counts 是此前累积的簇质心（L2 归一化）、对应的
    说话人编号、每个簇累计的窗口数；本函数只对传入的新音频提取嵌入：
      - 与最近质心的余弦相似度 >= similarity_threshold：归入该说话人，并在线
        更新质心（按窗口数加权的均值再归一化）；
      - 否则新建一个说话人（人数达到 max_speakers 后不再新建，归入最近者）。

    返回：
        {'turns': [{'start','end','speaker'}...],   # 时间相对传入 audio 的起点
         'centroids': [...], 'speaker_ids': [...], 'counts': [...],
         'new_speakers': int, 'windows': int}
    """
    result = {
        'turns': [],
        'centroids': [np.asarray(c, dtype=np.float32).ravel() for c in (centroids or [])],
        'speaker_ids': list(speaker_ids or []),
        'counts': [int(c) for c in (counts or [])],
        'new_speakers': 0,
        'windows': 0,
    }
    if audio is None:
        return result
    y = np.asarray(audio, dtype=np.float32).ravel()
    if y.size == 0:
        return result
    if sr != DEFAULT_SR:
        from modules.audio_io import resample

        y = resample(y, sr, DEFAULT_SR)
        sr = DEFAULT_SR

    if regions is None:
        regions = detect_speech_regions(y, sr=sr)
    windows, embeddings = extract_embeddings(y, sr, regions=regions, use_model=use_model,
                                             min_model_windows=1)
    result['windows'] = len(windows)
    if len(windows) == 0 or len(embeddings) == 0:
        return result

    if max_speakers is None:
        max_speakers = MAX_SPEAKERS
        try:
            from config import Config
            max_speakers = int(Config.SPEAKER_MAX_SPEAKERS)
        except Exception:
            pass
    max_speakers = max(1, int(max_speakers))

    cents = result['centroids']
    ids = result['speaker_ids']
    cnts = result['counts']
    if cents and np.asarray(embeddings).shape[-1] != len(cents[0]):
        # 声纹模型中途不可用会退回 MFCC（维度不同），与已有质心无法比较：
        # 本批不更新标签，保留既有说话人结果，避免维度不一致直接报错。
        print(f'[说话人分离] 增量嵌入维度 {np.asarray(embeddings).shape[-1]} 与已有质心 '
              f'{len(cents[0])} 不一致，跳过本批归属')
        return result
    cents = [c / max(float(np.linalg.norm(c)), 1e-8) for c in cents]
    if len(cnts) < len(cents):
        cnts.extend([0] * (len(cents) - len(cnts)))
    while len(ids) < len(cents):
        ids.append(_next_speaker_id(ids))

    labels = []
    for row in embeddings:
        emb = np.asarray(row, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(emb))
        if norm < 1e-8:
            emb = np.zeros_like(emb)
        else:
            emb = emb / norm
        if cents:
            sims = np.asarray([float(emb @ c) for c in cents], dtype=np.float32)
            best = int(np.argmax(sims))
            sim = float(sims[best])
        else:
            best, sim = -1, -1.0

        if cents and (sim >= similarity_threshold or len(cents) >= max_speakers):
            count = cnts[best] if best < len(cnts) else 0
            merged = cents[best] * count + emb
            merged_norm = float(np.linalg.norm(merged))
            if merged_norm > 1e-8:
                cents[best] = merged / merged_norm
            if best < len(cnts):
                cnts[best] = count + 1
            labels.append(ids[best])
        else:
            speaker = _next_speaker_id(ids)
            ids.append(speaker)
            cents.append(emb.copy())
            cnts.append(1)
            labels.append(speaker)
            result['new_speakers'] += 1

    # 连续同说话人的窗口合成一段（与 _windows_to_turns 相同的合并规则）
    raw_turns = []
    for (start, end), label in zip(windows, labels):
        start = float(start)
        end = float(end)
        if (raw_turns and raw_turns[-1]['speaker'] == label
                and start - raw_turns[-1]['end'] <= 0.6):
            raw_turns[-1]['end'] = round(end, 2)
        else:
            raw_turns.append({'start': round(start, 2), 'end': round(end, 2),
                              'speaker': label})

    # 吸收过短段（<0.4s），避免实时标签碎片化
    turns = []
    for turn in raw_turns:
        if turns and turn['end'] - turn['start'] < 0.4:
            turns[-1]['end'] = turn['end']
        elif turns and turns[-1]['end'] - turns[-1]['start'] < 0.4:
            previous = turns.pop()
            turns.append({'start': previous['start'], 'end': turn['end'],
                          'speaker': turn['speaker']})
        else:
            turns.append(turn)

    result['turns'] = turns
    result['centroids'] = cents
    result['speaker_ids'] = ids
    result['counts'] = cnts
    return result


def evaluate(reference, hypothesis):
    """
    评估说话人分离质量。

    指标：
      - correct_rate：最优说话人映射下的逐帧正确率
      - confusion_rate：说话人混淆率 = 1 - correct_rate（需求要求 < 5%）
      - speaker_count_error：说话人数量误差

    reference / hypothesis 均为 [{'start','end','speaker'}, ...]。
    """
    if not reference or not hypothesis:
        return {'correct_rate': 0.0, 'confusion_rate': 1.0, 'speaker_count_error': None}

    def mapping_of(segments):
        mapping = {}
        for seg in segments:
            mapping.setdefault(seg['speaker'], len(mapping))
        return mapping

    ref_map = mapping_of(reference)
    hyp_map = mapping_of(hypothesis)

    # 以 10ms 为粒度逐帧统计混淆矩阵
    duration = max(
        max(float(s['end']) for s in reference),
        max(float(s['end']) for s in hypothesis),
    )
    step = 0.01
    n_frames = int(duration / step) + 1

    ref_labels = np.full(n_frames, -1, dtype=int)
    hyp_labels = np.full(n_frames, -1, dtype=int)

    for seg in reference:
        a = int(float(seg['start']) / step)
        b = min(int(float(seg['end']) / step) + 1, n_frames)
        ref_labels[a:b] = ref_map[seg['speaker']]

    for seg in hypothesis:
        a = int(float(seg['start']) / step)
        b = min(int(float(seg['end']) / step) + 1, n_frames)
        hyp_labels[a:b] = hyp_map[seg['speaker']]

    mask = (ref_labels >= 0) & (hyp_labels >= 0)
    if not np.any(mask):
        return {'correct_rate': 0.0, 'confusion_rate': 1.0,
                'speaker_count_error': len(hyp_map) - len(ref_map)}

    r = ref_labels[mask]
    h = hyp_labels[mask]

    # 匈牙利算法求最优说话人映射（只做标签置换，不影响帧级准确率上限）
    from scipy.optimize import linear_sum_assignment

    n_ref = len(ref_map)
    n_hyp = len(hyp_map)
    cost = np.zeros((n_ref, n_hyp), dtype=np.int64)
    for i in range(n_ref):
        for j in range(n_hyp):
            cost[i, j] = -np.sum((r == i) & (h == j))

    rows, cols = linear_sum_assignment(cost)
    correct = int(-cost[rows, cols].sum())

    correct_rate = correct / len(r)
    return {
        'correct_rate': round(float(correct_rate), 4),
        'confusion_rate': round(float(1.0 - correct_rate), 4),
        'speaker_count_error': len(hyp_map) - len(ref_map),
        'ref_speakers': len(ref_map),
        'hyp_speakers': len(hyp_map),
    }
