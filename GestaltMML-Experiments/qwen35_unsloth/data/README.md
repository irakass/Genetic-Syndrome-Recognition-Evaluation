# Сплиты train/test (генерируются локально)

Файлы `train.csv`, `test.csv` и варианты `*_notebook.csv` **не хранятся в git** — их создаёт `prepare_splits.py` или `prepare_splits_notebook.py` после размещения GMDB в `projects/` (см. [`projects/README.md`](../../projects/README.md)).

```bash
cd qwen35_unsloth
python prepare_splits.py              # unified split
python prepare_splits_notebook.py     # split как в GestaltMML_Training.ipynb
```
