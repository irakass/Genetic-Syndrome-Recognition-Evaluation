# Чекпоинты (не включены в репозиторий)

Сюда сохраняются веса после обучения. В git не попадают.

| Путь | Описание |
|------|----------|
| `qwen35_lora/` | LoRA-адаптер Qwen3.5 (unified split) |
| `qwen35_lora_notebook/` | LoRA на сплите из `GestaltMML_Training.ipynb` |
| `vilt/` | ViLT `model.pt` (unified split, `train_vilt.py`) |
| `vilt_notebook/` | ViLT на notebook-сплите |
| `linear_probe_lora.joblib` | sklearn linear probe поверх эмбеддингов |

Базовая модель Qwen скачивается отдельно:

```bash
bash download_model.sh
```

См. также `README.md` в этой папке и корневой `projects/README.md` для ViLT-весов.
