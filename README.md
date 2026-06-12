# edu-predict

Проект реализует интерпретируемый классификатор Decision Tree с нуля для прогноза результата студента: сдаст он экзамены или нет. Задача построена вокруг образовательной аналитики: модель должна быть не только точной, но и понятной для преподавателей и администраторов.

Датасет: Students Performance in Exams с Kaggle  
https://www.kaggle.com/datasets/spscientist/students-performance-in-exams

## Цель

На основе демографических признаков, подготовки и экзаменационных баллов предсказать бинарную цель `final_grade`:

```python
final_grade = 1, если средний балл по math score, reading score, writing score > 60
final_grade = 0, иначе
```

## Структура

```text
edu-predict/
├── data/
│   └── StudentsPerformance.csv
├── model/
│   └── decision_tree.py
├── notebook/
│   └── analysis.ipynb
├── utils/
│   ├── metrics.py
│   └── preprocessing.py
├── results/
│   ├── tree_visualization.png
│   ├── tree_summary.txt
│   ├── baseline_comparison.csv
│   ├── depth_comparison.csv
│   ├── depth_comparison.png
│   └── decision_boundary_math_reading.png
├── analysis.py
├── README.md
└── requirements.txt
```

## Математическая основа

### Энтропия

Энтропия измеряет неопределенность классов в узле:

```text
H(S) = -sum p(x) * log2(p(x))
```

Если в узле только один класс, энтропия равна `0`. Если классы смешаны примерно поровну, энтропия выше.

### Gini impurity

Gini impurity также измеряет нечистоту узла:

```text
Gini(S) = 1 - sum p(x)^2
```

В проекте Gini считается для анализа, а дерево выбирает split по entropy-based information gain.

### Information gain

Information gain показывает, насколько split уменьшает неопределенность:

```text
IG(S, A) = H(S) - sum (|S_v| / |S|) * H(S_v)
```

На каждом узле перебираются признаки и возможные split-кандидаты. Выбирается тот split, у которого максимальный information gain.

## Комбинаторика и сложность

На каждом split дерево рассматривает все доступные признаки, кроме целевого `final_grade`. В этом датасете после создания цели используется `8` признаков:

- `5` категориальных признаков: `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`
- `3` числовых признака: `math score`, `reading score`, `writing score`

Для числового признака с `m` уникальными значениями рассматривается до `m - 1` порогов между соседними значениями.

Для категориального признака с `k` категориями в этой реализации рассматриваются binary one-vs-rest splits:

```text
feature == category
feature != category
```

То есть проверяется до `k` вариантов. Если рассматривать все возможные бинарные разбиения множества категорий, их число равно:

```text
2^(k - 1) - 1
```

Оценка сложности поиска лучшего split в одном узле:

```text
O(N * sum(T_i))
```

где `N` - число строк в узле, а `T_i` - число split-кандидатов для i-го признака.

## Preprocessing

Пайплайн сделан так, чтобы не было data leakage:

1. Загружается `StudentsPerformance.csv`.
2. Создается `final_grade`.
3. Данные делятся на `80% train / 20% test` с `random_state=42`.
4. Label encoding обучается только на train.
5. Те же mappings применяются к test.

Категориальные признаки кодируются числами `0, 1, 2, ...`, но внутри дерева они обрабатываются как категории через split `==`, а не как обычные ordered-числа.

## Реализация Decision Tree

Файл [model/decision_tree.py](model/decision_tree.py) содержит:

- `Node` для хранения split-признака, threshold/category, дочерних узлов и leaf-класса.
- `DecisionTreeClassifier` без scikit-learn.
- Рекурсивное построение дерева по maximum information gain.
- Stopping criteria:
  - чистый узел;
  - достижение `max_depth`;
  - меньше `min_samples_split` объектов;
  - отсутствие полезного information gain.
- Поддержку numerical и categorical splits.
- CLI-запуск для аудитора.

Метрики `entropy`, `gini`, `information_gain` находятся в [utils/metrics.py](utils/metrics.py).

## Установка

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Если PowerShell блокирует активацию:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск

Основной анализ, оценка и генерация результатов:

```bash
python analysis.py
```

Команда из audit-листа:

```bash
python model/decision_tree.py --train data/StudentsPerformance.csv --max_depth 5
```

Ожидаемый результат: accuracy выше baseline и выше 75%.

## Результаты

После запуска `python analysis.py` создаются:

- `results/tree_summary.txt` - текстовые правила дерева.
- `results/tree_visualization.png` - графическая визуализация дерева.
- `results/baseline_comparison.csv` - сравнение Decision Tree, majority baseline и random baseline.
- `results/depth_comparison.csv` и `results/depth_comparison.png` - качество при разных `max_depth`.
- `results/decision_boundary_math_reading.png` - bonus-график decision boundary в 2D-проекции `math score` vs `reading score`.

Пример результата на test split:

```text
Model accuracy: около 0.99
Majority baseline accuracy: около 0.75
Random baseline accuracy: около 0.60
```

## Бонусы

В проект добавлены bonus-пункты:

- 2D decision boundary по `math score` и `reading score`.
- Экспорт дерева в PNG.
- Эксперимент с разными глубинами дерева.
- Сравнение с majority baseline и random baseline.

## Ноутбук

[notebook/analysis.ipynb](notebook/analysis.ipynb) показывает EDA, распределение классов, обучение модели, оценку accuracy, confusion matrix и интерпретацию результатов.

## Почему модель интерпретируемая

Decision Tree принимает решение через последовательность правил вида:

```text
if reading score <= 62.50:
  if math score <= 57.50:
    Leaf -> class 0
else:
  Leaf -> class 1
```

Такие правила можно читать напрямую, поэтому модель прозрачнее black-box подходов.
