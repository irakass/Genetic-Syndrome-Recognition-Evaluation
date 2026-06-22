# Отчёт: выборки GMDB для GestaltMatcher-Arc и GestaltMML

Сводка по **GestaltMatcher Database (GMDB) v1.1.0**: сколько синдромов и изображений использовались при обучении и тестировании в репозиториях **GestaltMatcher-Experiments** (face retrieval) и **GestaltMML-Experiments** (ViLT + Qwen3.5).

Источник цифр: метаданные GMDB v1.1.0 (`gmdb_metadata_v1.1.0/`, `gmdb_crops/`).

---

## 1. GMDB v1.1.0 — общая картина

| Показатель | Значение |
|------------|----------|
| Все записи в `image_metadata_v1.1.0.tsv` | **10 980** изображений |
| Выровненные кропы `*_aligned.jpg` | **10 980** изображений |
| Уникальных синдромов | **581** |
| Частых (frequent) синдромов | **275** |
| Редких (rare) синдромов | **306** |

---

## 2. GestaltMatcher-Experiments (face retrieval)

**Задача:** fine-tuning face-моделей (ArcFace, Buffalo_L, AdaFace, LVFace) и поиск похожих случаев по эмбеддингам лица (retrieval).

### 2.1. Обучение

Официальные сплиты GMDB: `gmdb_train_images_v1.1.0.csv`, `gmdb_val_images_v1.1.0.csv`.  
Классификационная голова — только **275 частых синдромов** (`lookup_table_gmdb_v1.1.0.txt`).

| Сплит | Изображения | Синдромы |
|-------|-------------|----------|
| **Train** | **7 787** | **275** |
| **Val** | **1 007** | **275** |
| **Итого train + val** | **8 794** | **275** |

Редкие синдромы (306) **не участвуют в обучении**.

### 2.2. Тестирование (retrieval)

Протокол из `evaluate_ensemble.py`: четыре сценария **FF / RR / FA / RA**.

| Сценарий | Описание | Test | Gallery | Синдромы в test |
|----------|----------|------|---------|-----------------|
| **FF** | частые → частые | **882** | **8 794** | 275 |
| **RR** | редкие → редкие | **3 864** (10-fold CV, **~386** на фолд) | **9 226** (~923 на фолд) | 306 |
| **FA** | частые → все | **882** | **10 103** | 275 |
| **RA** | редкие → все | **~386** на фолд | **10 103** | 306 |

Rare test разбит на **10 фолдов** (`split` в `gmdb_rare_test_images_v1.1.0.csv`).

---

## 3. GestaltMML-Experiments (ViLT + Qwen3.5)

**Задача:** мультимодальная диагностика — лицо + демография + клинический текст (HPO / OMIM).

### 3.1. Notebook split (ViLT + Qwen3.5)

`prepare_splits_notebook.py` → `data/train_notebook.csv`, `data/test_notebook.csv`  
`run_notebook_split_experiments.sh` (логика сплита как в `GestaltMML_Training.ipynb`)

ViLT и Qwen3.5 на **одних и тех же CSV** — **один test**.

| | Изображения | Синдромы |
|--|-------------|----------|
| **Train** | **10 602** | **581** |
| **Test** | **378** | **581** |

Test: записи с клиническими признаками (`present_features`), ~**одна десятая** изображений на синдром.

| Модель | Скрипт | Train / Test |
|--------|--------|--------------|
| ViLT | `train_vilt.py` | `train_notebook.csv` / `test_notebook.csv` |
| Qwen3.5 linear probe | `linear_probe.py` | те же CSV |

**Результаты на общем test (378 изображений):**

| Модель | Top-1 | Top-5 |
|--------|-------|-------|
| ViLT | **73,3%** | **82,0%** |
| Qwen3.5 linear probe | **78,0%** | **89,2%** |

Метрики: `GestaltMML-Experiments/qwen35_unsloth/results/notebook_split_metrics_summary.json`

---

## 4. Сравнение проектов

| | GestaltMatcher-Experiments | GestaltMML-Experiments |
|--|--------------------------|----------------------|
| **Модальность** | Только лицо | Лицо + текст |
| **Обучение** | 8 794 изображений, **275** синдромов | 10 602 изображений, **581** синдромов |
| **Тест** | 882 (freq) + 3 864 rare (CV) | **378** изображений |
| **ViLT top-1 / Qwen top-1** | — | **73,3%** / **78,0%** (linear probe) |

---

## 5. Связанные файлы

| Репозиторий | Документация / метрики |
|-------------|------------------------|
| `GestaltMatcher-Experiments` | `RESEARCH_SUMMARY.md`, `data/README.md` |
| `GestaltMML-Experiments` | `RESEARCH_SUMMARY.md`, `projects/README.md`, `qwen35_unsloth/results/notebook_split_metrics_summary.json` |

---

*Июнь 2026. GMDB v1.1.0.*
