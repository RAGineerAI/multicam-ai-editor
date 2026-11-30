# Architecture

Локальный AI-монтажёр для многокамерных подкастов. Всё работает локально:
никаких облаков, никаких API-ключей (кроме HF_TOKEN для скачивания моделей).

## Pipeline (целевой, до v1.0)
sync → diarize → embed → identify → transcribe → face → cuts → render → API
│ │ │ │ │ │ │ │
│ │ │ │ │ │ │ └─ v0.9 FastAPI + HTMX
│ │ │ │ │ │ └─ v0.8 FFmpeg склейка
│ │ │ │ │ └─ v0.7 детекция лиц + выбор камеры
│ │ │ │ └─ v0.6 Whisper/GigaAM + субтитры
│ │ │ └─ v0.4 Qdrant: идентификация спикеров (RAG по голосу)
│ │ └─ v0.4 WeSpeaker/ECAPA: эмбеддинги голоса
│ └─ v0.3 pyannote: кто когда говорил
└─ v0.1 FFT cross-correlation: выравнивание камер

**Статус:** v0.3 (sync + diarization + CLI + визуализация).

## Структура проекта
multicam-ai-editor/
├── app/
│ ├── core/
│ │ ├── config.py # pydantic-settings, .env
│ │ └── logging.py # (v0.4) общий setup логгера
│ ├── services/
│ │ ├── sync.py # v0.1: выравнивание камер
│ │ └── diarization.py # v0.3: pyannote wrapper
│ ├── cli/
│ │ └── diarize.py # v0.3: multicam-diarize
│ ├── utils/
│ │ └── cache.py # v0.3: SHA256-кэш
│ ├── api/ # v0.9: FastAPI
│ ├── static/ # v0.9: HTMX
│ └── templates/ # v0.9: Jinja2
├── scripts/
│ └── visualize_diarization.py # v0.3: графики для RESEARCH.md
├── tests/
│ ├── fixtures/ # короткие WAV для тестов
│ ├── test_cache.py # v0.3: 11 тестов
│ └── test_diarization.py # (v0.4) unit + integration
├── docs/
│ ├── ARCHITECTURE.md # этот файл
│ ├── RESEARCH.md # инженерный дневник
│ └── images/ # графики для RESEARCH.md
├── output/ # runtime (gitignore)
│ ├── audio_.wav # извлечённое аудио
│ ├── aligned_cam_.mp4 # выровненные видео
│ ├── cache/<sha256>/ # кэш артефактов
│ │ └── diarization.json
│ └── sync_result.json
├── uploads/ # исходники (gitignore)
├── models/ # веса моделей (gitignore)
│ └── (HF_HOME → сюда)
├── pyproject.toml # PEP 621, extras
├── requirements.txt # legacy, «всё сразу»
└── .env.example # шаблон (HF_TOKEN и т.д.)

## Структура данных

### `output/sync_result.json` (v0.1)
```json
{
  "shifts_samples": [0, -110880, ...],
  "shifts_seconds": [0, -6.93, ...],
  "confidences": [1.0, 0.95, ...],
  "sample_rate": 16000,
  "num_videos": 3
}
```
### `output/cache/<sha256>/diarization.json` (v0.3)
```json
{
  "version": 1,
  "created_at": "2026-11-24T...",
  "num_speakers": 2,
  "num_segments": 217,
  "segments": [
    {"start": 0.32, "end": 0.74, "speaker": "SPEAKER_01"},
    ...
  ],
  "model": "pyannote/speaker-diarization-3.1",
  "audio": "output/audio_0.wav"
}
```
### `output/cuts.json` (v0.8, план)
```json
{
  "version": 1,
  "min_shot_duration_sec": 2.0,
  "camera_groups": [
    {"id": "closeup_speaker1", "cameras": ["cam1", "cam2"], "type": "closeup"},
    {"id": "wide", "cameras": ["cam3"], "type": "wide"}
  ],
  "cuts": [
    {
      "start": 0.0, "end": 4.2, "camera": "cam1",
      "group": "closeup_speaker1", "speaker": "SPEAKER_00",
      "score": 0.87, "reason": "face_size=0.9, sharpness=0.8"
    }
  ]
}
```
Ключевое: reason — строка (не enum), score — число (для сравнения baseline vs intelligent).

Ключевые решения
1. Кэш по SHA256, а не по имени файла
Проблема: имя ненадёжно (переименование, копирование, обрезание).
Решение: SHA256(содержимое) → output/cache/<hash>/. Один и тот же файл → один кэш, независимо от имени.

2. Диаризация по одному эталонному аудио
Физика: камеры синхронны, звук один. Не надо диаризировать каждую камеру — достаточно одной (лучший SNR).
Реализация: audio_0.wav (v0.3). В v0.4 — выбор эталона по SNR (pick_reference_audio()).

3. pyannote 4.x + обход torchcodec
Проблема: torchcodec требует NPP из CUDA, которого нет в WSL2.
Решение: torchaudio.load() → передача {"waveform": ..., "sample_rate": ...} в pipeline. torchcodec не вызывается.
Warning остаётся (см. RESEARCH.md, known issues) — косметика, fix в v0.9.

4. Авто-выбор модели по длине
< 30 мин → speaker-diarization-3.1 (быстрее, стабильнее).
>= 30 мин → speaker-diarization-community-1 (лучше на длинных).
Порог: settings.diarization_long_threshold_sec (настраивается в .env).

5. Overlap: сохраняем, а не «разруливаем»
pyannote выдаёт пересекающиеся сегменты (два спикера одновременно). Мы не убираем их — сохраняем в JSON. В v0.7 используем для выбора камеры (overlap → общий план). В v0.4 — фильтруем из эмбеддингов (не засоряем базу).

6. JSON в секундах, форматирование — на выводе
start: 74.48 (float, секунды). Для человека — format_timestamp() → 01:14.480. JSON — машиночитаемый, без _str дублирования.

7. CLI — тонкая обёртка над сервисами
app/cli/diarize.py — только argparse + кэш + вывод. Вся логика — в app/services/diarization.py. Легко тестировать, легко переиспользовать в FastAPI (v0.9).


## Release process

После каждого релиза (v0.3, v0.4, ...):

1. **Обновить** `docs/RESEARCH.md` — результаты, известные ограничения.
2. **Обновить** `README.md` — статус, roadmap.
3. **Обновить** `github.com/RAGineerAI/ai-roadmap` — статус проекта 3.5 (%, ✅/🟡/⏳).
4. **Push** в оба репозитория.
5. **Проверить** профиль GitHub: README, pinned repos, bio.

**Правило:** коммит в `multicam-ai-editor` → коммит в `ai-roadmap` (статус). Два пуша подряд, иначе roadmap устареет.

## Future work (кратко)

| Версия | Что | Зачем |
|---|---|---|
| v0.4 | WeSpeaker + Qdrant | Идентификация спикеров (RAG по голосу) |
| v0.5 | Сравнение 3 моделей эмбеддингов | EER, выбор лучшей |
| v0.6 | GigaAM v3 + pyannote / MOSS | Транскрипция + субтитры (русский) |
| v0.6.5 | Audio enhancement lab | Beamforming / ICA / SepFormer |
| v0.7 | Face detection + выбор камеры | Интеллектуальный монтаж |
| v0.8 | FFmpeg рендер + cuts.json | Готовое видео |
| v0.9 | FastAPI + HTMX | Веб-интерфейс |
| v1.0 | EDL → DaVinci Resolve | Интеграция с NLE |
| v1.1 | Context-aware switching | Реакции, эмоции (исследование) |
| v1.x | Habr article | Статья по проекту |

**Подробно** — в `docs/RESEARCH.md`.
