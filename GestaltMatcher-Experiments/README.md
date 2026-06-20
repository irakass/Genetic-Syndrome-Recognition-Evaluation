# GestaltMatcher Face Experiments

Fine-tuning и сравнение face-моделей на **GestaltMatcherDB v1.1.0**: ArcFace, Buffalo_L, AdaFace, LVFace.  
Форк экспериментального кода на базе [GestaltMatcher-Arc](https://github.com/igsb/GestaltMatcher-Arc).

**Результаты:** [`RESEARCH_SUMMARY.md`](RESEARCH_SUMMARY.md), [`all_models_retrieval_summary.csv`](all_models_retrieval_summary.csv), [`model_ensemble_metrics_study.xlsx`](model_ensemble_metrics_study.xlsx)

## Окружение

Проверенное conda-окружение: **`gestalt_matcher_env`** (Python 3.12, PyTorch 2.9.0, CUDA 12.8, GPU серии RTX 50).

```bash
conda create -n gestalt_matcher_env python=3.12 -y
conda activate gestalt_matcher_env
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Данные и веса (не в git)

| Каталог | Содержимое | Инструкция |
|---------|------------|------------|
| `data/` | GMDB v1.1.0, эмбеддинги | [`data/README.md`](data/README.md) |
| `saved_models/` | ArcFace, AdaFace, LVFace, Buffalo, детектор | [`saved_models/README.md`](saved_models/README.md) |

Изображения для обучения: `data/GestaltMatcherDB/v1.1.0/gmdb_crops/` (`*_aligned.jpg`, 112×112).

## Основные скрипты

| Скрипт | Назначение |
|--------|------------|
| `train_gm_arc.py` | Fine-tune ArcFace (R50 / R100) |
| `train_gm_buffalo_l.py` | Fine-tune InsightFace Buffalo_L |
| `train_gm_adaface.py` | Fine-tune AdaFace IR-101 |
| `train_gm_lvface.py` | Fine-tune LVFace (T / L) |
| `crop_align.py` | Кроп и выравнивание из `gmdb_images/` (нужен `Resnet50_Final.pth`) |
| `predict.py` | Эмбеддинги одной модели или ансамбля |
| `evaluate_ensemble.py` | Retrieval-метрики на GMDB (протокол FF/RR/FA/RA) |
| `validate_all_models_same_split.py` | Единая оценка всех чекпоинтов → CSV |
| `validate_arcface_buffalo_ensemble.py` | Оценка кастомных ансамблей |
| `evaluate.py` | Поиск ближайших синдромов/генов для case-эмбеддингов |

Shell-обёртки (train + validate): `run_arc_s4_r100_e100_validate.sh`, `run_buffalo_s2_validate.sh`, `run_validate_s2_lvface_l.sh`.  
В скриптах путь к conda: `~/miniconda3/etc/profile.d/conda.sh` — поправьте под свою установку.

## Быстрый старт

```bash
conda activate gestalt_matcher_env
cd GestaltMatcher-Experiments

# ArcFace R100, session 4, 100 эпох
python train_gm_arc.py --paper_model b --epochs 100 --session 4 \
  --dataset gmdb --dataset_version v1.1.0 --data_dir ./data --local --device cuda

# единая retrieval-оценка всех моделей в saved_models/
python validate_all_models_same_split.py --data_dir data --dataset_version v1.1.0 --device cuda
```

## Примеры

**AdaFace (session 2):**
```bash
python train_gm_adaface.py --session 2 --epochs 100 \
  --dataset_version v1.1.0 --data_dir ./data --local --device cuda
```

**Ансамбль ArcFace + Buffalo + AdaFace:**
```bash
python validate_arcface_buffalo_ensemble.py \
  --adaface_path s2_adaface_ir101_webface12m_512d_gmdb__v1.1.0_bs32_size112_channels3_best_model.pt \
  --buffalo_path s2_buffalo_l_w600k_r50_512d_gmdb__v1.1.0_bs64_size112_channels3_last_model.pth
```

**Эмбеддинги и оценка одного кейса:**
```bash
python predict.py --model_a_path s2_glint360k_r100_512d_gmdb__v1.1.0_bs128_size112_channels3_last_model.pth \
  --model_b_path None --model_c_path None --save_as_pickle \
  --data demo_images/cdls_demo.png --save_dir data/demo_test/ --output_name test.pkl

python evaluate.py --metadata_dir data/GestaltMatcherDB/v1.1.0/gmdb_metadata \
  --gallery_input data/gallery_encodings/GMDB_gallery_encodings_v1.1.0.pkl \
  --case_input data/demo_test/test.pkl --output_dir demo_output --output_file demo.json --top_n all
```

## Структура репозитория

```
├── train_gm_*.py          # обучение по архитектурам
├── predict.py             # инференс / эмбеддинги
├── validate_*.py          # batch-оценка экспериментов
├── evaluate*.py           # retrieval и case-level evaluate
├── lib/                   # модели, датасеты, RetinaFace
├── lookup_table_gmdb_*.txt
├── saved_models/*_meta.json
└── data/README.md         # куда положить GMDB
```

## References

1. **GestaltMatcher**: Hsieh, T.-C. et al. (2022). Nature Genetics, 54(3), 349-357. [link](https://www.nature.com/articles/s41588-021-01010-x)
2. **GestaltMatcher-Arc**: Hustinx, A. et al. (2023). WACV. [link](https://openaccess.thecvf.com/content/WACV2023/papers/Hustinx_Improving_Deep_Facial_Phenotyping_for_Ultra-Rare_Disorder_Verification_Using_Model_WACV_2023_paper.pdf)
3. **GestaltMatcher Database**: Lesmann, H. et al. (2024). medRxiv. [link](https://www.medrxiv.org/content/10.1101/2023.06.06.23290887v3)

## License

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](http://creativecommons.org/licenses/by-nc/4.0/)

Код GestaltMatcher-Arc — CC BY-NC 4.0 (см. [`LICENSE.md`](LICENSE.md)).
