# Qwen3.5 + Unsloth (GestaltMML)

Отдельный пайплайн для LoRA-дообучения **Qwen3.5 VLM** через [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune) на данных GMDB. **Исходные файлы репозитория не изменяются** — всё лежит в `qwen35_unsloth/`.

## Окружение

```bash
cd qwen35_unsloth
bash setup_env.sh
conda activate gestalt_mml_env
pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
```

Требуется **GPU** с достаточным VRAM (для `unsloth/Qwen3.5-2B` + bf16 LoRA ориентир ~5–10 GB). QLoRA (4-bit) для Qwen3.5 Unsloth не рекомендует.

## Шаги

```bash
# 0) Скачать модель (один раз; иначе train.py может упасть по таймауту HF)
bash download_model.sh
# Альтернатива при медленном HF: pip install modelscope && export UNSLOTH_USE_MODELSCOPE=1

# 1) CSV train/test из metadata + projects/gmdb_crops
python prepare_splits.py              # полный датасет
python prepare_splits.py --max-samples 128   # быстрый поднабор

# 2) LoRA обучение
python train.py
python train.py --smoke-test          # 8 примеров, 3 шага

# 3) Метрики на test.csv (SFT: генерация названия)
python evaluate.py
python evaluate.py --smoke-test

# 4) Linear probe на эмбеддингах VLM (сопоставимо с ViLT: top-k по классам)
python linear_probe.py                    # LoRA-бэкбон + sklearn logistic regression
python linear_probe.py --base-only        # замороженный базовый Qwen3.5
python linear_probe.py --smoke-test
python linear_probe.py --force-embed      # пересчитать кэш эмбеддингов
```

Или одной командой (smoke по умолчанию):

```bash
SMOKE=0 bash run_pipeline.sh   # полный прогон
bash run_pipeline.sh           # smoke: 64 train samples, 3 train steps, 3 eval
```

## Выходы

| Путь | Описание |
|------|----------|
| `data/train.csv`, `data/test.csv` | image_path, text, syndrome_id, syndrome_name |
| `checkpoints/qwen35_lora/` | LoRA адаптер |
| `results/metrics.json` | top1 / top5 accuracy (SFT, по названию) |
| `results/predictions.csv` | предсказания SFT по тесту |
| `results/linear_probe_metrics_lora.json` | top1 / top5 linear probe (LoRA backbone) |
| `results/linear_probe_predictions_lora.csv` | предсказания linear probe |
| `checkpoints/linear_probe_lora.joblib` | scaler + logistic regression |
| `results/linear_probe_cache/` | кэш эмбеддингов train/test |

## Конфиг

Параметры в `config.yaml`: модель, LoRA, batch, пути к GMDB.

## Сравнение с ViLT (GestaltMML)

| | ViLT (ноутбук) | Qwen3.5 SFT | Qwen3.5 linear probe |
|--|----------------|-------------|----------------------|
| Задача | классификация по logits | генерация названия | эмбеддинг VLM → linear |
| Метрики | top-k по logits | top-1/5 по строке | top-1/5 по классу |
| Классы | ~528–581 (disease_dict) | строковое имя | 307 синдромов в train |

`linear_probe.py` — отдельный эксперимент на тех же `train.csv` / `test.csv`, без дообучения VLM (только sklearn на frozen embeddings).

## Сравнение с ViLT и проверка сплитов

```bash
python compare_splits.py              # отчёт в results/split_comparison.json
python compare_splits.py --export-vilt  # data/train_vilt.csv, test_vilt.csv (логика ноутбука)
```

**Вывод:** Qwen и ViLT сейчас учатся на **разных** test-наборах. Подробности — в `results/split_comparison.json`.

| | Qwen (`prepare_splits.py`) | ViLT (`GestaltMML_Training.ipynb`) |
|--|---------------------------|-------------------------------------|
| Пул | 1582 изображения с `*_aligned.jpg` | то же GMDB gallery, в ноутбуке без фильтра crops |
| Test | **333** (≥1 на синдром, ~10%, seed=42) | **13** на v1.1.0 (только `present_features` + `len//10`; в старом прогоне ноутбука было 379) |
| Train | 1249 | 1569 (весь пул минус test) |
| Пересечение test | 3 image_id из 333 | |

Метрики ViLT из ноутбука (другой снимок данных): top-1 **75%**, top-10 **85%**.  
Qwen на текущем сплите: SFT top-1 **60%**, linear probe top-1 **67%**.

### Сплит GestaltMML_Training.ipynb (оригинальный)

Пул gallery как в ноутбуке (rare `split==1`, frequent — все `image_id` из CSV), test из `present_features` + `len//10` → **10602 train / 378 test**.

```bash
python prepare_splits_notebook.py   # data/train_notebook.csv, test_notebook.csv
bash run_notebook_split_experiments.sh
```

Результаты: `results/notebook_split_metrics_summary.json`, чекпоинты `checkpoints/vilt_notebook/`, `qwen35_lora_notebook/`.

### Единый сплит (ViLT + Qwen)

Все модели на одних `data/train.csv` и `data/test.csv`:

```bash
conda activate gestalt_mml_env
SMOKE=0 bash run_unified_experiments.sh
# или по шагам:
python train_vilt.py
python train.py && python evaluate.py
python linear_probe.py --force-embed
```

| Путь | Описание |
|------|----------|
| `checkpoints/vilt/model.pt` | веса ViLT (307 классов из train) |
| `results/vilt_metrics.json` | top-1 / top-5 ViLT |
| `results/unified_metrics_summary.json` | сводка ViLT + Qwen SFT + linear probe |
| `logs/` | логи полного прогона |
