# Research Log

Инженерный дневник проекта. Гипотезы → эксперименты → результаты → выводы.
Даты — фактические (когда проводился эксперимент).

---

## Sync (v0.1, ноябрь 2026)

### Гипотеза
Band-pass фильтр (300–3000 Гц) + FFT cross-correlation + медиана по окнам
10 сек даст точность выравнивания < 10 мс на реальных записях с 3 камер.

### Метод
- Извлечение аудио: FFmpeg → 16 kHz mono WAV.
- Band-pass: Butterworth 4-го порядка, 300–3000 Гц (голосовой диапазон).
- Cross-correlation: `scipy.signal.fftconvolve` (FFT, быстро).
- Окна: 10 сек с шагом 5 сек, медиана сдвигов (робастна к выбросам).
- Confidence: `(peak - mean) / peak` — насколько пик выделяется на фоне.

### Результаты
- **Сдвиги:** −6.93 сек (камера 2), −6.93 сек (камера 3) относительно камеры 1.
- **Confidence:** 0.95 (высокая).
- **Время:** ~5 сек на 18.5 мин аудио (FFT быстрый).

### График
![Sync analysis](images/sync_analysis.png)

### Ограничения
- При сильном эхе/шуме confidence падает (< 0.5) — нужно больше окон или другой фильтр.
- Окно < 5 сек даёт ложные пики (мало данных для корреляции).
- Не тестировалось на записях с разными микрофонами (см. Future work: audio enhancement).

### Вывод
Метод работает для v0.1. Точность достаточная для выравнивания видео
(погрешность < 1 кадра при 50 fps).

---

## Diarization (v0.3, ноябрь 2026)

### Гипотеза
pyannote/speaker-diarization-3.1 найдёт 2–3 спикеров на реальном подкасте
(18.5 мин, 3 камеры) с точностью, достаточной для автоматического монтажа.

### Метод
- Модель: `pyannote/speaker-diarization-3.1` (через `pyannote.audio 4.1.1`).
- Аудио: `output/audio_0.wav` (18:30, 16 kHz mono).
- Обход torchcodec: `torchaudio.load()` → передача `{"waveform": ...}` в pipeline.
  (torchcodec не работает в WSL2 из-за NPP из CUDA — см. Known issues.)
- Параметры: `num_speakers=None` (авто), `num_speakers=3` (ручной).

### Результаты

**Авто (`num_speakers=None`):**
- Сегментов: **217**.
- Спикеров: **2** (SPEAKER_00: 07:57, SPEAKER_01: 11:00).
- Время: ~66 сек на 18.5 мин (≈0.06× realtime на RTX 3050).

**С `num_speakers=3`:**
- Сегментов: **252**.
- Спикеров: **3** (SPEAKER_00: 07:40, SPEAKER_01: 10:28, SPEAKER_02: **00:49**).
- Третий спикер говорит мало (49 сек) — авто его «схлопывает» с одним из двух.

### Ручная проверка
- **Тайминги совпадают с видео** (проверено на 0–5, 14–55, 320–325 сек).
- **Overlap подтверждён** на 4–10 сек (два спикера одновременно).
- **Монолог 14–55 сек** — реально один человек, но разбит на 3 сегмента
  паузами >0.4 сек. Это нормально (pyannote режет по паузам).

### Overlap
- **96 зон**, суммарно **57.8 сек** (5.2% записи).
- Большинство < 0.5 сек — дребезг на границах переключений.
- Реальный overlap (>1 сек) — 2–3 зоны (например, 8.50–10.46 сек, 2.0 сек).

![Diarization overlap](images/diarization_overlap.png)

### Известные ограничения
1. **torchcodec warning** — `libnppicc.so.12` не найден. Обходим через `torchaudio.load()`.
   Warning остаётся в выводе (косметика, fix в v0.9).
2. **Микросегменты** (<0.5 сек) — ~21% сегментов. Дребезг кластеризации.
   В v0.4 — фильтрация (`min_segment_duration_sec`).
3. **Overlap-дребезг** — 96 зон, но большинство <0.5 сек. Реальный overlap — 2–3 зоны.
4. **Авто не видит третьего** (49 сек — мало данных для кластера).
   В v0.4 — эмбеддинги + Qdrant (RAG по голосу) решат это.
5. **VRAM:** ~1.6 GB (pyannote 3.1). `community-1` на 4.x — ~9.5 GB peak (не тестировали на 8 GB).

### Вывод
v0.3 достаточно для монтажа: тайминги точные, overlap детектится.
Улучшения (микросегменты, третий спикер) — в v0.4 (эмбеддинги + Qdrant).

---

## Сравнение моделей (v0.5, план)

### Гипотеза
WeSpeaker R34 vs ECAPA-VoxCeleb vs pyannote/embedding — какая модель даёт
лучший EER на русских подкастах?

### Метод
- Датасет: 5–10 подкастов (dev/test/demo split).
- Пары «свой-свой» / «свой-чужой» → EER (Equal Error Rate).
- Метрики: EER, DER, время, VRAM.

### Результаты
_(заполнить после v0.5)_

---

## Known issues (на 2026-11-30)

| Issue | Влияние | Fix |
|---|---|---|
| torchcodec warning | Косметика (stderr) | v0.9 (filterwarnings в app/__init__.py) |
| Микросегменты <0.5 сек | ~21% сегментов — дребезг | v0.4 (фильтрация) |
| Overlap-дребезг | 96 зон, но большинство <0.5 сек | v0.4 (флаг is_overlap) |
| Авто не видит третьего | 49 сек — мало данных | v0.4 (Qdrant + RAG) |
| `format_timestamp` в `diarization.py` | Не критично, но не чисто | refactor: move to `app/utils/time.py` |

---

## Future work

### v0.4: Speaker identification via RAG (Qdrant)
- WeSpeaker R34 (эмбеддинги голоса).
- Qdrant: коллекция `voices`, multi-vector на человека.
- Identify: per-cluster (дефолт) / per-segment (`--precise`).
- Фильтрация микросегментов, флаг `is_overlap`.

### v0.5: Model comparison
- WeSpeaker R34 vs ECAPA vs pyannote/embedding.
- EER на парах «свой-свой» / «свой-чужой».
- Графики: гистограммы косинусов, EER-кривые.

### v0.6: Transcription (русский)
- **GigaAM v3** (SOTA для русского, WER 3.9–6.95%) + pyannote (диаризация).
- **MOSS 0.9B** (end-to-end, 90 мин за проход) — альтернатива.
- Слияние по времени: word-level timestamps + пересечение с диаризацией.
- SRT-субтитры с именами спикеров.

### v0.6.5: Audio enhancement lab
- Beamforming (pyroomacoustics), ICA (FastICA), SepFormer (speechbrain).
- Метрики: SNR, DER, WER, время, VRAM.
- Результаты — в `docs/AUDIO_ENHANCEMENT.md`.

### v0.7: Face detection + camera selection
- InsightFace (SCRFD + ArcFace).
- Multi-signal score: face_size, sharpness, frontality, lighting, stability.
- Минимальная длина шота 2 сек, гистерезис.
- Fallback на общий план при отсутствии лиц.

### v0.8: Render + cuts.json
- FFmpeg: склейка по cuts.json.
- EDL (CMX 3600) для DaVinci Resolve.

### v0.9: FastAPI + HTMX
- Веб-интерфейс: загрузка, прогресс, ручное назначение имён спикеров.
- Страница сравнения моделей.

### v1.0: Production
- Docker, документация, EDL → Resolve.
- Offline mode (HF_HUB_OFFLINE=1).

### v1.1: Context-aware switching (research)
- Реакции, эмоции, ритм диалога.
- Сравнение с baseline (speaker-driven) на метриках.

### v1.x: Habr article
- Структура: проблема → существующие решения → наш подход →
  архитектура → эксперименты → результаты → что не получилось → future.
- Цель: показать, что локальный AI-монтажёр решает боль людей
  (ручной монтаж подкаста — часы рутины).