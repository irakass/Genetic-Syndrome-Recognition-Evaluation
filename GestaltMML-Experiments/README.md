# GestaltMML Experiments

Эксперименты по **GestaltMML** (ViLT) и расширению **Qwen3.5 + Unsloth** на GMDB v1.1.0.  
Основано на [WGLab/GestaltMML](https://github.com/WGLab/GestaltMML).

**Результаты:** [`RESEARCH_SUMMARY.md`](RESEARCH_SUMMARY.md), [`qwen35_unsloth/results/unified_metrics_summary.json`](qwen35_unsloth/results/unified_metrics_summary.json)

## Что не в git

| Каталог | Содержимое | Инструкция |
|---------|------------|------------|
| `projects/` | GMDB, кропы, HPO, веса ViLT | [`projects/README.md`](projects/README.md) |
| `qwen35_unsloth/checkpoints/` | LoRA / ViLT чекпоинты | [`qwen35_unsloth/checkpoints/README.md`](qwen35_unsloth/checkpoints/README.md) |
| `qwen35_unsloth/data/` | train/test CSV (генерируются) | [`qwen35_unsloth/data/README.md`](qwen35_unsloth/data/README.md) |

## Окружения

Два стека зависимостей:

| Задача | Conda-окружение | Python / PyTorch |
|--------|-----------------|------------------|
| ViLT (ноутбуки, `inference.py`) | `gestaltmml` | 3.11, PyTorch 2.2, CUDA 11.8 |
| Qwen3.5 + Unsloth (`qwen35_unsloth/`) | `gestalt_mml_env` | 3.11, PyTorch 2.2+, Unsloth |

**ViLT:**
```bash
conda create -n gestaltmml python=3.11 -y && conda activate gestaltmml
conda install pytorch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install transformers datasets pandas ipykernel
python -m ipykernel install --user --name=gestaltmml
```

**Qwen3.5:**
```bash
cd qwen35_unsloth && bash setup_env.sh && conda activate gestalt_mml_env
pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
```

Требуется **GPU** с достаточным VRAM (для Qwen3.5-2B + bf16 LoRA ориентир ~5–10 GB на GPU серии RTX 50).

## Основные компоненты

| Компонент | Назначение |
|-----------|------------|
| `GestaltMML_Training.ipynb` | Обучение ViLT (оригинальный сплит ноутбука) |
| `GestaltMML_Inference.ipynb` | Инференс ViLT |
| `inference.py` | CLI-инференс ViLT |
| `qwen35_unsloth/train.py` | LoRA fine-tune Qwen3.5 VLM |
| `qwen35_unsloth/train_vilt.py` | ViLT на едином CSV-сплите |
| `qwen35_unsloth/linear_probe.py` | Linear probe на эмбеддингах Qwen |
| `qwen35_unsloth/run_unified_experiments.sh` | ViLT + Qwen SFT + linear probe на одном сплите |

Подробности Qwen-пайплайна — в [`qwen35_unsloth/README.md`](qwen35_unsloth/README.md).

## Быстрый старт

```bash
# 1) Данные GMDB → projects/ (см. projects/README.md)
cp omim_summarized_1.0.9.json projects/gmdb_metadata_v1.1.0/
wget -O projects/hp.json https://purl.obolibrary.org/obo/hp.json

# 2) Qwen: сплиты и обучение
cd qwen35_unsloth
bash download_model.sh
python prepare_splits.py
SMOKE=0 bash run_unified_experiments.sh

# 3) ViLT: ноутбук GestaltMML_Training.ipynb (conda activate gestaltmml)

# 4) Инференс
python inference.py \
  --csv_file inference/GestaltMML_input.csv \
  --base_image_path inference/test_images \
  --model_path path/to/GestaltMML_model.pt \
  --disease_dict_path inference/disease_dict.json \
  --top_n 5
```

## Структура

```
├── GestaltMML_Training.ipynb / GestaltMML_Inference.ipynb
├── inference.py, inference/
├── omim_summarized_1.0.9.json
├── projects/README.md
└── qwen35_unsloth/          # Qwen + unified ViLT scripts
    ├── prepare_splits.py
    ├── train.py, train_vilt.py, evaluate.py, linear_probe.py
    └── results/*.json
```

## Citation

Wu, D., et al. (2024). GestaltMML: Enhancing Rare Genetic Disease Diagnosis through Multimodal Machine Learning Combining Facial Images and Clinical Texts. [arXiv:2312.15320](https://arxiv.org/abs/2312.15320)

## License

MIT — см. [`LICENSE`](LICENSE) (Wang Genomics Lab).
