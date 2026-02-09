# Sales_rhythm — Прогноз продаж

Решение задачи прогнозирования количества проданных единиц товара за день с учётом цены, промо и остатков на складе.

## Задача

Предсказать `qty` (количество продаж) для каждой пары **(nm_id, dt)** в тестовом периоде (14 дней).

**Данные:**
- `train.parquet` — история продаж (309,648 записей, 2743 товара)
- `test.parquet` — 14 дней после обучающего периода (12,856 записей, 949 товаров)
- Признаки: `nm_id`, `dt`, `price`, `is_promo`, `prev_leftovers`

**Метрика:** wMAE (взвешенная MAE)
- `w=7` если `y>0`, `w=1` если `y=0`
- Формула: `wMAE = Σ(w·|y-ŷ|) / Σw`

**Особенности данных:**
- 87% дней с нулевыми продажами (нулевая инфляция)
- Товары продаются дискретными партиями (часто кратно 3)
- Резкие пиковые всплески продаж при промо/скидках

## Решение

### 1. Baseline (01_baseline.ipynb)
Медиана продаж по товару и дню недели на скользящем окне 56 дней.
- **Validation wMAE:** 3.93

### 2. Hurdle-модель (03_solve.ipynb)
- **Классификатор:** `P(qty > 0)` (CatBoost Logloss)
- **Регрессор:** `log1p(qty)` на позитивных днях (CatBoost MAE)
- Веса: `w=7` для `qty>0`, `w=1` иначе
- Порог `tau` подбирается по wMAE на валидации
- **Public wMAE:** 1.86

### 3. Hurdle + Batch postprocess (04_solve_with_batch.ipynb)
Добавлен постпроцессинг с учётом кратности партий:
- Определение `batch_size` через GCD частых значений продаж
- Округление предикта до кратного `batch`
- Clip в `[0, prev_leftovers]`
- Autoregressive инференс: лаги строятся из истории + предсказаний
- **Public wMAE:** 1.83 ✅ (лучший результат)

### 4. Mixture-of-Experts (05_solve_MoE.ipynb)
- **3 эксперта:** universal / intermittent / regular (по профилю товара)
- **Гейт:** CatBoostClassifier выбирает эксперта для каждого товара
- OOF-генерация датасета для обучения гейта (3 фолда)
- Hard gating: выбор одного эксперта
- Soft gating: взвешенная комбинация предиктов
- **Public wMAE:** 2.14 (hard), 2.03 (soft)

## Результаты

| Решение | Public wMAE | Дата |
|---------|-------------|------|
| Baseline (dow-median) | 3.93 | — |
| Hurdle CatBoost | 1.86 | 08.02.2026 |
| **Hurdle + Batch** | **1.83** ✅ | 08.02.2026 |
| MoE hard | 2.14 | 08.02.2026 |
| MoE soft | 2.03 | 08.02.2026 |

## Структура

```
Sales_rhythm/
├── notebooks/
│   ├── 01_baseline.ipynb               # Baseline (dow-median)
│   ├── 02_hypothesis_testing.ipynb     # EDA, проверка гипотез
│   ├── 03_solve.ipynb                  # Hurdle-модель
│   ├── 04_solve_with_batch.ipynb       # Hurdle + batch postprocess
│   └── 05_solve_MoE.ipynb              # Mixture-of-Experts + гейт
├── data/
│   ├── train.parquet
│   ├── test.parquet
│   └── sample_submission.csv
├── results/
│   ├── submission_baseline_median.csv
│   ├── submission_catboost_hurdle.csv
│   ├── submission_catboost_hurdle_batch.csv  # лучший
│   ├── submission_moe_hard.csv
│   └── submission_moe_soft.csv
├── environment.yml
├── .gitignore
└── README.md
```

## Запуск

```bash
# Установка окружения
conda env create -f environment.yml
conda activate sales_rhythm

# Запуск Jupyter
jupyter notebook
```

## Ключевые фичи

**Базовые:**
- Временные: `dow`, `week`, `month`
- Ценовые: `price_rel`, `price_delta` (относительно медианы товара)
- Складские: `in_stock`, `leftovers_packs`, `price_per_pack`

**Лаговые (autoregressive):**
- Лаги продаж: `lag_qty_1/7/14/28`
- Лаги цены: `lag_price_1/7/14/28`
- Лаги промо: `lag_promo_1/7/14/28`
- Rolling: `roll_mean_7/14/28`, `roll_p_nonzero_7/14/28`

**Batch:**
- `batch` — размер партии (GCD частых значений)
- `batch_conf` — уверенность в определении партии

## Основные инсайты

1. **Нулевая инфляция:** Hurdle-подход (классификация + регрессия) эффективнее прямой регрессии
2. **Кратность продаж:** Постпроцессинг с округлением до `batch` даёт прирост (~0.03 wMAE)
3. **Autoregressive лаги:** Критически важны для точного прогноза, обновляются день за днём
4. **MoE:** Усложнение не дало прироста; возможно, из-за малой выборки или неоптимальной OOF-стратегии