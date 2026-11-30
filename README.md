# multicam-ai-editor

[![Status](https://img.shields.io/badge/status-v0.3_(_diarization_)-blue.svg)]()
[![Python](https://img.shields.io/badge/Python-3.12-green.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8_+_CUDA12.8-ee4c2c.svg)]()
[![pyannote](https://img.shields.io/badge/pyannote.audio-4.1.1-orange.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Локальный AI-монтажёр для многокамерных подкастов. Автоматически выравнивает
камеры по звуку, определяет кто когда говорит, и (в планах) собирает готовое
видео с переключением камер по говорящему.

**Всё работает локально:** никаких облаков, никаких API-ключей (кроме
HF_TOKEN для однократного скачивания моделей).

## Статус

**v0.3** — диаризация работает:

- ✅ **Синхронизация** камер по аудио (FFT cross-correlation, точность < 1 кадра).
- ✅ **Диаризация** (pyannote: кто когда говорил, overlap детектится).
- ✅ **CLI** (`multicam-diarize`) с кэшем по SHA256.
- ✅ **Визуализация** overlap для анализа.
- ⏳ **v0.4** — идентификация спикеров через RAG (Qdrant + WeSpeaker).
- ⏳ **v0.6** — транскрипция на русском (GigaAM v3) + субтитры.
- ⏳ **v0.7** — детекция лиц + интеллектуальный выбор камеры.
- ⏳ **v1.0** — рендер + интеграция с DaVinci Resolve (EDL).

Полный roadmap — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) и
[github.com/RAGineerAI/ai-roadmap](https://github.com/RAGineerAI/ai-roadmap).

## Установка

### 1. Зависимости (Python 3.12+)

```bash
# Базовые + диаризация
pip install -e ".[diarization]"
**Важно:** `torch` с CUDA устанавливается **отдельно** (иначе pip поставит CPU-версию):

# Проверь версию CUDA: nvidia-smi
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```
### 2. HF_TOKEN

Модели pyannote — «gated» на Hugging Face. Нужно:

1. Принять условия:
    
    - [https://huggingface.co/pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
    - [https://huggingface.co/pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
    - [https://huggingface.co/pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
2. Создать токен (Read): [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Скопировать `.env.example` → `.env` и вписать:
    
    ```text
    HF_TOKEN=hf_...
    ```
### 3. Offline mode (после первого запуска)

После того как модели скачались (первый запуск), можно работать без сети:

```bash
# В .env:
HF_HUB_OFFLINE=1
```
## Использование
### Диаризация (v0.3)
```bash
# Извлечь аудио из видео
ffmpeg -y -i uploads/cam1.mp4 -vn -acodec pcm_s16le -ar 16000 -ac 1 output/audio_0.wav
# Диаризация (авто-определение числа спикеров)
multicam-diarize --audio output/audio_0.wav
# Если знаешь число спикеров (точнее)
multicam-diarize --audio output/audio_0.wav --num-speakers 3
# Только сводка (без сегментов)
multicam-diarize --audio output/audio_0.wav --quiet
# Игнорировать кэш, пересчитать
multicam-diarize --audio output/audio_0.wav --force
```
**Вывод:**
```text
Cache hit: output/cache/<sha256>/diarization.json
Сегментов: 217
Спикеры (суммарная длительность):
  SPEAKER_00: 07:57.006
  SPEAKER_01: 11:00.943
```
**Кэш:** результат сохраняется в `output/cache/<sha256(audio)>/diarization.json`.  
Повторный запуск — мгновенный.
### Визуализация (для анализа)
```bash
python scripts/visualize_diarization.py output/cache/<sha256>/diarization.json
# → docs/images/diarization_overlap.png
```
Показывает overlap (одновременную речь двух спикеров) — система это видит.

## Документация

- [docs/ARCHITECTURE.md](https://docs/ARCHITECTURE.md) — пайплайн, структура, ключевые решения.
- [docs/RESEARCH.md](https://docs/RESEARCH.md) — инженерный дневник (гипотезы, эксперименты, графики).
- [docs/images/](https://docs/images/) — графики (sync, overlap).
## Стек

- **Python 3.12**, **FastAPI** (v0.9), **pydantic-settings**.
- **FFmpeg**, **scipy**, **numpy** — синхронизация.
- **[pyannote.audio](https://pyannote.audio/)** — диаризация.
- **WeSpeaker** (v0.4), **Qdrant** (v0.4) — идентификация спикеров (RAG по голосу).
- **GigaAM v3** (v0.6) — транскрипция на русском.
- **InsightFace** (v0.7) — детекция лиц.
- **Docker** (v1.0).
## Лицензия

MIT
## Автор

**RAGineerAI** — [GitHub](https://github.com/RAGineerAI)