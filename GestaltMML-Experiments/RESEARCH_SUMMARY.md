# Резюме исследований: GestaltMML и Qwen3.5 на GMDB v1.1.0

Сравнение **ViLT (GestaltMML)** и **Qwen3.5-2B + Unsloth** на данных GMDB v1.1.0.  
Источники метрик: `qwen35_unsloth/results/*.json`.

---

## Два протокола сплита

| Сплит | Скрипт / ноутбук | Train | Test | Классов |
|-------|------------------|-------|------|---------|
| **Unified** | `prepare_splits.py` | 1249 | 333 | 307 |
| **Notebook** | `GestaltMML_Training.ipynb` / `prepare_splits_notebook.py` | 10602 | 378 | 581 |

Сплиты **не совпадают** (пересечение test ≈ 3 image_id). Прямое сравнение метрик между ними некорректно без унификации — см. `qwen35_unsloth/results/split_comparison.json`.

---

## Unified split (333 test, 307 синдромов)

Единый `train.csv` / `test.csv` для ViLT и Qwen (`run_unified_experiments.sh`).

| Модель | Top-1 | Top-5 |
|--------|-------|-------|
| ViLT (`train_vilt.py`) | 8.1% | 10.2% |
| Qwen3.5 SFT (LoRA) | **60.7%** | 60.7% |
| Qwen3.5 linear probe (LoRA backbone) | **67.0%** | **80.8%** |

**Вывод:** на unified-сплите Qwen (особенно linear probe) сильно опережает ViLT, обученный тем же скриптом на тех же CSV. ViLT в ноутбуке на другом сплите показывает иные цифры (см. ниже).

---

## Notebook split (378 test, 581 класс)

Сплит как в оригинальном `GestaltMML_Training.ipynb` (`run_notebook_split_experiments.sh`).

| Модель | Top-1 | Top-5 |
|--------|-------|-------|
| ViLT | **73.3%** | 82.0% |
| Qwen3.5 SFT | 48.7% | 48.7% |
| Qwen3.5 linear probe | **78.0%** | **89.2%** |

**Вывод:** linear probe на эмбеддингах Qwen — лучший результат на notebook-сплите. SFT по генерации названия слабее ViLT на этом сплите.

---

## Рекомендации

1. **Сравнение моделей:** использовать **один сплит** (`prepare_splits.py` или `prepare_splits_notebook.py`), не смешивать метрики.
2. **Максимум качества на Qwen:** `linear_probe.py` после LoRA-обучения.
3. **ViLT baseline:** ноутбук `GestaltMML_Training.ipynb` или `train_vilt.py` на выбранном сплите.
4. **Деплой:** `inference.py` / `GestaltMML_Inference.ipynb` (ViLT, веса отдельно).

---

## Ограничения

- Метрики — held-out retrieval/classification на GMDB v1.1.0; не клиническая валидация на внешней когорте.
- Qwen SFT: top-5 = top-1 (предсказание одной строки названия).
- ViLT unified (8% top-1) — короткое обучение скриптом `train_vilt.py` (10 эпох); ноутбук использует другой объём данных и аугментации.

---

*Репозиторий: GestaltMML-Experiments.*
