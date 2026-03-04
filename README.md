# PythonCVLab2

Лабораторная работа по компьютерному зрению:
- дообучение `YOLOv11` на `SVHN`
- целевой KPI: `mAP@0.50 >= 0.6`
- оценка: `IoU`, `Precision`, `Recall`, `mAP`

## Требования

- WSL2 + GPU passthrough (`nvidia-smi` работает)
- Python 3.12+
- `uv` для установки зависимостей

## Установка

```bash
uv venv
uv pip install --python .venv/bin/python --torch-backend cu130 -e .
```

## Точка входа

- Jupyter notebook: `notebooks/lab2_yolo11_svhn.ipynb`
- Основной код: `src/cvlab2/*.py`

## Запуск из CLI

```bash
uv run python main.py --mode smoke
uv run python main.py --mode full
```

`smoke` полностью повторяет основной pipeline, отличие только в `epochs=1`.

## Тесты

```bash
uv run pytest -q
```

Полный smoke-тест (скачивание + обучение + оценка):

```bash
uv run pytest -m smoke -q
```

## Конфигурация

Конфигурация хранится только в Python-коде (`src/cvlab2/config.py`) и в notebook-ячейках.
`.env` и `.yaml` конфиги не используются.
