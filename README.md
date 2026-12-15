# FC-STGNN · воспроизведение таблиц 1–3

[Отчёт](reports/REPRODUCTION.md) · [CSV](reports/metrics.csv) · [Статья](2309.05305v3.pdf) · [Код авторов](https://github.com/Frank-Wang-oss/FCSTGNN/tree/93f2387feff4457b17016b33931a7dc6ec757719)

Все команды выполняются в каталоге проекта. Исходные модули в upstream используются без изменений. Конфигурации автоматически извлечены из трёх main. Обучение использует классы Model непосредственно. Обёртка отделяет подготовку данных от случайного разбиения и сохраняет состояния и предсказания без неоднородных массивов NumPy.

## Просмотр результатов и продолжение

```bash
.venv/bin/python scripts/run_queue.py status
tail -f logs/queue.log
cat runs/FD001/0/result.json
.venv/bin/python scripts/report.py
```

Команда отчёта проверяет метрики по сохранённым прогнозам и не обучает сеть. Обновление выполняется автоматически после каждого круга. В каталоге runs/<набор>/<seed> хранятся config.json, indices.npz, epochs.json, train.log, last.pt и снимки epoch-N.pt с прогнозами epoch-N.npz для каждого улучшения валидации. Нумерация эпох 1–41 соответствует индексам 0–40 у авторов. В CSV для HAR и ISRUC обе строки выбора идентичны. Время учтено один раз на запуск.

Очередь работает в отдельной сессии tmux. Одновременно запускается одна модель. Для просмотра можно использовать `tmux attach -t fcstgnn`, для выхода без остановки Ctrl+B, затем D. Закрытие WSL или сон машины прерывают вычисления. При остановке сначала дождаться завершения текущего процесса train.py. После перезапуска следующий вызов восстанавливает состояние с конца последней сохранённой эпохи.

```bash
tmux new-session -d -s fcstgnn -c "$PWD" 'bash scripts/start.sh >> logs/start.log 2>&1'
```

Альтернатива для запуска в текущем терминале с изменяемым бюджетом в часах на одной GPU:

```bash
.venv/bin/python scripts/run_queue.py run --max-seeds 10 --gpu-hours 3 --resume
```

Лимит учитывает полное время процессов train.py с валидацией и загрузкой библиотек. Очередь резервирует 15% при оценке следующего полного круга. При неожиданном замедлении остановка происходит на границе эпох. Запись finished определяется наличием result.json. Нельзя смешивать разные конфигурации и версии данных в одном каталоге runs. Для отдельного эксперимента использовать новую папку проекта. Загружать last.pt только собственного происхождения.

## Установка на чистой машине

Нужны Linux или WSL2, NVIDIA GPU, совместимый драйвер CUDA 12.8, uv и Python 3.12. Приведённые команды рассчитаны на x86-64. Исходники и конфигурации уже имеются в рабочей папке. Для получения upstream с нуля:

```bash
mkdir -p configs logs runs reports data/raw data/processed
commit=93f2387feff4457b17016b33931a7dc6ec757719
curl -fLsS "https://codeload.github.com/Frank-Wang-oss/FCSTGNN/zip/$commit" -o data/raw/upstream.zip
python3 -m zipfile -e data/raw/upstream.zip .
mv "FCSTGNN-$commit" upstream
sha256sum -c configs/upstream.sha256
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.lock
uv pip check --python .venv/bin/python
.venv/bin/python scripts/settings.py
.venv/bin/python scripts/download.py
.venv/bin/python scripts/preprocess.py
sha256sum -c configs/data.sha256
.venv/bin/python scripts/check_data.py
.venv/bin/python scripts/check.py
bash scripts/start.sh
```

Для записи разовых команд в JOURNAL.md использовать `bash scripts/log.sh "Описание действия" <<'CMD'`, затем текст команд и отдельную строку `CMD`. Команды очередей и результаты добавляются автоматически. Путь запуска очереди называется run_queue.py во избежание конфликта со стандартным модулем Python queue.

## Данные и значения полей

- [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), все FD001–FD004. Скользящие окна и метки создаёт авторский CMPDataIter. Порядок задаётся однократным перемешиванием Python random, первая пятая часть отводится валидации.
- [UCI-HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), 9 каналов, окна 128. Фиксированный официальный test и 20% из train для валидации.
- [ISRUC-Sleep III, сигналы](https://sleeptight.isr.uc.pt/index.html@p=76.html) и [разметка](https://sleeptight.isr.uc.pt/index.html@page_id=48.html). Используются публичные папки Google Drive авторов. Для каждой записи ресемплинг до 3000 и каждый десятый отсчёт выполняются до сохранения. Разбиение по индексам выполняет data_loader_ISRUC.data_preparation. Хранить исходные записи локально и соблюдать условия распространения источников.

Параметр validation в epochs.json означает сумму средних по батчам MSE в нормированных единицах для C-MAPSS и точность в процентах для классификации. Ключ loss хранит среднее по батчам. Тестовые предсказания RUL y и p даны в циклах. Индексы в разбиениях ссылаются на кеши data/processed. Ключ github использует минимум тестового RMSE среди улучшений валидации, validation_only использует минимум валидационной ошибки. В классификации берётся максимальная валидационная точность. Эксперименты по абляции и другие модели не включены.

## Повторная проверка завершённого эксперимента

```bash
sha256sum -c configs/upstream.sha256
sha256sum -c configs/data.sha256
.venv/bin/python scripts/verify.py --full
.venv/bin/python scripts/replay.py
.venv/bin/python scripts/report.py
```

verify.py проверяет разбиения, целевые значения и выбор эпох. Для replay.py нужна GPU. Этот скрипт повторяет только инференс выбранных весов, уникальных для каждого запуска и способа отбора. В исходном эксперименте подтвердились предсказания всех 99 таких снимков.

## Граф и обработка времени

[Шесть ответов по FD001](reports/FCSTGNN_GRAPH.md) · [Две страницы A4](reports/FCSTGNN_GRAPH.pdf) · [Подробности проверки и переноса](reports/FCSTGNN_GRAPH_DETAILS.md)

Для повторения проверки на сохранённом тестовом батче FD001 запустите `.venv/bin/python -B scripts/probe_graph.py` из корня проекта на машине с CUDA. Скрипт перезапишет только [протокол](reports/graph_probe.json) и [прогнозы проверки](reports/graph_predictions.csv). Внешний граф подставляется временно в обеих ветвях. Изменений публичного интерфейса и обучения нет.

Для печати из Markdown используется отдельное окружение, вызываемое через `uv run --no-project --python 3.12 --with markdown --with pymupdf --with weasyprint python reports/print_graph.py`.
