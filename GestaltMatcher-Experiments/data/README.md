# Данные (не включены в репозиторий)

Каталог `data/` в git не хранится — только этот файл. Скачайте **GestaltMatcher Database (GMDB)** отдельно (доступ по запросу, см. [GestaltMatcher Database](https://www.medrxiv.org/content/10.1101/2023.06.06.23290887v3)) и разложите файлы по структуре ниже.

## Ожидаемая структура

```
data/
├── GestaltMatcherDB/
│   └── v1.1.0/                    # версия датасета для экспериментов в этом репозитории
│       ├── gmdb_metadata/         # сплиты train/val/test, метаданные синдромов
│       ├── gmdb_images/           # исходные изображения (полный размер, опционально)
│       └── gmdb_crops/            # выровненные лица 112×112 (*_aligned.jpg) — для обучения и retrieval
├── gallery_encodings/             # эмбеддинги галереи (результат predict.py)
├── gallery_encodings_compare/     # эмбеддинги для сравнения моделей (validate_*.py)
└── encodings/                     # прочие эмбеддинги
```

## Быстрая установка (v1.1.0)

Если у вас есть архивы `gmdb_*_v1.1.0.tar.gz`, распакуйте их из корня репозитория:

```bash
mkdir -p data/GestaltMatcherDB/v1.1.0
tar -xzf gmdb_metadata_v1.1.0.tar.gz -C data/GestaltMatcherDB/v1.1.0/
tar -xzf gmdb_images_v1.1.0.tar.gz   -C data/GestaltMatcherDB/v1.1.0/   # опционально
tar -xzf gmdb_crops_v1.1.0.tar.gz    -C data/GestaltMatcherDB/v1.1.0/
```

После распаковки в `gmdb_metadata/` должны появиться файлы вроде:

- `gmdb_train_images_v1.1.0.csv`
- `gmdb_val_images_v1.1.0.csv`
- `gmdb_frequent_test_images_v1.1.0.csv`
- `gmdb_rare_test_images_v1.1.0.csv`
- `image_metadata_v1.1.0.tsv`

В `gmdb_crops/` — файлы вида `{image_id}_aligned.jpg` (112×112).

## Сборка `gmdb_crops` из исходников

Если есть только `gmdb_images/`, постройте кропы через `crop_align.py`:

```bash
python crop_align.py \
  --data data/GestaltMatcherDB/v1.1.0/gmdb_images \
  --save_dir data/GestaltMatcherDB/v1.1.0/gmdb_crops
```

Для `crop_align.py` нужен детектор `saved_models/Resnet50_Final.pth` (см. `saved_models/README.md`).

## Пути в скриптах

По умолчанию большинство скриптов используют `--data_dir ./data` и `--dataset_version v1.1.0`. Изображения читаются из `GestaltMatcherDB/{version}/gmdb_crops/`. Примеры:

```bash
python train_gm_arc.py --data_dir ./data --dataset_version v1.1.0 ...
python validate_all_models_same_split.py --data_dir data --dataset_version v1.1.0
```
