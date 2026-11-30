"""
Визуализация синхронизации для документации.
Создаёт графики: сигналы, кросс-корреляция, уверенность.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from app.services.sync import load_audio_short, bandpass_filter, find_shift


def main():
    Path("docs/images").mkdir(parents=True, exist_ok=True)
    
    # 1. Загружаем аудио (первые 10 секунд для наглядности)
    a1 = load_audio_short("output/audio_0.wav", max_seconds=10)
    a2 = load_audio_short("output/audio_1.wav", max_seconds=10)
    
    # 2. Фильтруем
    f1 = bandpass_filter(a1)
    f2 = bandpass_filter(a2)
    
    # 3. Находим сдвиг
    shift, conf = find_shift(a1, a2)
    
    # 4. График 1: Сигналы до и после фильтрации
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    t = np.arange(len(a1)) / 16000
    
    axes[0].plot(t, a1, label="Cam 1 (сырой)", alpha=0.7, color="#2ecc71")
    axes[0].plot(t, a2, label="Cam 2 (сырой)", alpha=0.7, color="#3498db")
    axes[0].set_title("До фильтрации (шум + голос)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(t, f1, label="Cam 1 (фильтр)", color="#2ecc71")
    axes[1].plot(t, f2, label="Cam 2 (фильтр)", color="#3498db")
    axes[1].set_title("После Band-pass фильтра (только голос)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 5. График кросс-корреляции
    from scipy.signal import fftconvolve
    corr = fftconvolve(f1, f2[::-1], mode="full")
    lags = np.arange(-len(f2) + 1, len(f1))
    
    axes[2].plot(lags / 16000, corr, color="#e74c3c")
    axes[2].axvline(x=shift / 16000, color="black", linestyle="--", label=f"Пик: {shift/16000:.2f} сек")
    axes[2].set_title(f"Кросс-корреляция (уверенность: {conf:.2f})")
    axes[2].set_xlabel("Сдвиг (сек)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("docs/images/sync_analysis.png", dpi=150, bbox_inches="tight")
    print("✅ График сохранён: docs/images/sync_analysis.png")


if __name__ == "__main__":
    main()