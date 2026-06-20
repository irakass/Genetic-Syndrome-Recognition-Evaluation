# Веса моделей (не включены в репозиторий)

В git хранятся только `*_meta.json` с гиперпараметрами чекпоинтов. Сами веса (`.pth`, `.pt`, `.onnx`, `.zip`) нужно скачать отдельно.

## Детектор лиц (crop & align)

| Файл | Назначение |
|------|------------|
| `Resnet50_Final.pth` | RetinaFace для `crop_align.py` |

## Базовые pretrained-модели (InsightFace / Glint360K)

| Файл | Назначение |
|------|------------|
| `glint360k_r50.onnx` | База для ArcFace R50 |
| `glint360k_r100.onnx` | База для ArcFace R100, ансамбли |
| `buffalo_l.zip` | InsightFace Buffalo_L (распаковать в эту папку) |

Ссылки: [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)

## Fine-tuned чекпоинты (после обучения)

Имена файлов совпадают с `lookup_table_gmdb_*.txt` в корне репозитория. Примеры для v1.1.0:

- `s1_glint360k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_last_model.pth`
- `s2_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_last_model.pth`
- `s4_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_best_model.pt`

AdaFace / LVFace / Buffalo_L — каталоги `adaface/`, `lvface/` и соответствующие `.pth` / `.pt` рядом с meta-файлами.
