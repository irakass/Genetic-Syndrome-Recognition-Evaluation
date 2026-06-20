# Данные и артефакты (не включены в репозиторий)

Каталог `projects/` в git не хранится — только этот файл. Разместите здесь **GestaltMatcher Database (GMDB) v1.1.0** и вспомогательные файлы для обучения ViLT и Qwen.

## Ожидаемая структура

```
projects/
├── gmdb_metadata_v1.1.0/          # метаданные GMDB (CSV/TSV)
│   ├── image_metadata_v1.1.0.tsv
│   ├── gmdb_frequent_gallery_images_v1.1.0.csv
│   ├── gmdb_frequent_test_images_v1.1.0.csv
│   ├── gmdb_rare_gallery_images_v1.1.0.csv
│   ├── gmdb_rare_test_images_v1.1.0.csv
│   └── omim_summarized_1.0.9.json  # или симлинк на ../../omim_summarized_1.0.9.json
├── gmdb_crops/                    # кропы лиц (*_aligned.jpg) — для ViLT и Qwen
├── gmdb_images_v1.1.0/            # исходные изображения (опционально)
├── hp.json                        # словарь HPO: https://hpo.jax.org/app/data/ontology
├── Model/                         # обученные веса ViLT
│   └── ViLT_GMDB_optimal_9_1_1.1.0/
│       └── model.pt
├── gallery_encodings/             # эмбеддинги (если используются)
└── encodings/
```

## Быстрая установка

Доступ к GMDB: [db.gestaltmatcher.org](https://db.gestaltmatcher.org).

Если архивы лежат рядом с репозиторием (как в `genetic_syndromes_research/`):

```bash
mkdir -p projects/gmdb_metadata_v1.1.0 projects/gmdb_crops

tar -xzf gmdb_metadata_v1.1.0.tar.gz -C projects/gmdb_metadata_v1.1.0/
tar -xzf gmdb_crops_v1.1.0.tar.gz    -C projects/
# при необходимости:
tar -xzf gmdb_images_v1.1.0.tar.gz   -C projects/
```

Скачайте HPO-онтологию:

```bash
wget -O projects/hp.json https://purl.obolibrary.org/obo/hp.json
```

Публичный `omim_summarized_1.0.9.json` уже есть в корне репозитория; для ноутбука можно скопировать или сослаться:

```bash
cp omim_summarized_1.0.9.json projects/gmdb_metadata_v1.1.0/
```

## Пути в коде

| Компонент | Путь к данным |
|-----------|----------------|
| `GestaltMML_Training.ipynb` | `./projects/gmdb_crops`, `./projects/gmdb_metadata_v1.1.0/` |
| `qwen35_unsloth/config.yaml` | `projects/gmdb_metadata_v1.1.0/`, `projects/gmdb_crops` |
| `inference.py` | веса ViLT: `projects/Model/.../model.pt` или скачать [релиз WGLab](https://github.com/WGLab/GestaltMML/releases) |

После размещения данных для Qwen выполните:

```bash
cd qwen35_unsloth
python prepare_splits.py
```
