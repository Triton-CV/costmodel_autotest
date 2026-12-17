# Запуск тестовой инфраструктуры

## 1. Назначение

`run_costmodel_test.py` запускает тестовые сценарии из корневого `testcases.txt`. Каждый сценарий подготавливает внешний репозиторий, запускает указанные в `testcases.txt` тесты через `pytest`, сохраняет логи и анализирует результаты измерений.

Поддерживаются четыре режима:

| Режим | Назначение |
|---|---|
| `collect_seeds` | Сбор сидов кост модели в `tests/<test>/seeds/`. |
| `baseline` | Измерения без костмодели. |
| `with_seeds` | Измерения с использованием собранных сидов. |
| `analysis` | Объединение результатов `baseline.csv` и `with_seeds.csv` для сравнения. |

## 2. Требования

Необходимы:
- Python, pytest и pandas;
- Ascend runtime, PyTorch, Triton и зависимости тестовых репозиториев;
- `bash`, `git` и доступ к сети;
- `/data/set_proxy.bash`, используемый setup-скриптами.

Запуск требует следующих переменных окружения:

| Переменная | Назначение |
|---|---|
| `PATH_TO_SET_ENV` | Путь к shell-файлу настройки окружения, который подключается через `source`. |
| `TRITON_ASCEND_CV_COST_HARDWARE_CONFIG` | Конфигурация оборудования для сбора seed. |
| `EXT_TEST_SCRIPT_PATH` | Путь к внешнему тестовому файлу для `flex_950perf`. |
| `MOJO_OPSET_TEST_URL` | URL тестового репозитория для `mojo_opset_950perf`. |

`EXT_TEST_SCRIPT_PATH` и `MOJO_OPSET_TEST_URL` нужны только соответствующим наборам тестов.

## 3. Запуск

Из корневого каталога репозитория выполните:

```bash
python run_costmodel_test.py --pipeline collect_seeds
python run_costmodel_test.py --pipeline baseline
python run_costmodel_test.py --pipeline with_seeds
python run_costmodel_test.py --pipeline analysis
```

Несколько режимов можно запустить одной командой:

```bash
python run_costmodel_test.py --pipeline collect_seeds baseline with_seeds analysis
```

**Порядок выполнения:**
1. `collect_seeds` — собрать seed.
2. `baseline` — получить базовые измерения (можно выполнять до или после сбора seed).
3. `with_seeds` — выполнить измерения с собранными seed.
4. `analysis` — сравнить результаты двух прогонов.

Для `analysis` должны существовать `baseline.csv` и `with_seeds.csv` в корне проекта.

### Подготовка внешних репозиториев

По умолчанию используется `--download_repo true`: существующая локальная копия удаляется и клонируется заново.

При `--download_repo false` выполняются:
- переключение на удалённую ветку;
- `git reset --hard`;
- `git clean -fdx`;
- обновление рабочей копии.

Оба варианта могут удалить локальные изменения и данные. Сохраните их заранее.

### Выбор тестовых наборов

Список запускаемых тестов можно менять, редактируя следующее:
- Корневой `testcases.txt` (сами репозитории)
- Список pytest-тестов в `tests/<test>/testcases.txt` (конкретные тесты)

## 4. Результаты и логи

| Путь | Содержимое |
|---|---|
| `logs/<timestamp>/<test>/<mode>/` | Логи и CSV с измерениями отдельных тестов. |
| `tests/<test>/seeds/` | JSONL-файлы с seed. |
| `tests/<test>/cache/` | Временный Triton cache при `collect_seeds`. |
| `baseline.csv` | Сводные базовые измерения. |
| `with_seeds.csv` | Сводные измерения с seed. |
| `result_perf_<timestamp>.csv` | Итоговое сравнение, создаваемое `analysis`. |

Triton cache удаляется после каждого теста.

Подробности ошибок находятся в:
- `<test>.log` — ошибки выполнения pytest;
- `run.log` — ошибки подготовки внешнего репозитория.

## Типовой пример команды запуска
### Полный цикл
```bash
TRITON_ASCEND_CV_COST_HARDWARE_CONFIG= EXT_TEST_SCRIPT_PATH= MOJO_OPSET_TEST_URL PATH_TO_SET_ENV=
python run_costmodel_test.py --pipeline collect_seeds baseline with_seeds analysis --download_repo true 
```