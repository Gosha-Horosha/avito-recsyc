# Решение — Avito i2i рекомендации

## Структура
```
submission/
├── config.yaml    # все параметры (пути, окна, лимиты, сид)
├── helpers.py     # загрузка данных, таргеты, метрики NDCG/Recall
├── pipeline.py    # стадии: cov → кандидаты → фичи → обучение → submit
├── run.ipynb      # тонкий запуск: конфиг из yaml, затем стадии по клеткам
└── requirements.txt
```

## Запуск
```bash
cd submission
pip install -r requirements.txt
# ноутбук-разбор: ../notebooks/pipeline.ipynb (вне релиза)
# либо: jupyter, открыть run.ipynb и Run All
# либо: python -c "import pipeline as P; P.stage_cov(); P.stage_train(); P.stage_submit()"
```
Данные — в `../public_dataset/`, артефакты кэшируются в `../artifacts/`, выход — `../submissions/answer.csv` + `answer_extra.csv`.

## Подход
Co-visitation матрица (чанками по юзерам) → 4 канала кандидатов (cov/2hop/hist/pop, топ-100) → фичи строго до anchor → CatBoost (YetiRank), обученный на срезах истории (view как anchor'ы, time split). Requests — только на финальном submit. Метрика: NDCG@10 (per-query mean, IDCG=min(10,|R_q|)). Время: меньше offset = позже; таргет = ftm в 24ч после anchor. Воспроизводимость: seed=42 в config.yaml.
