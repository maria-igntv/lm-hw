# РК2 · Воспроизведение

## Google Colab T4

[Открыть RK2_T4.ipynb в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/RK2_T4.ipynb) или загрузить [файл блокнота](../notebooks/RK2_T4.ipynb) вручную. Для первого запуска оставить `EVALUATION_ONLY = False`.
Выбрать GPU T4 и «Выполнить все». Нужна доступная квота. Основной [запуск на T4](../results/dpo_v1/t4_train/metrics.json) завершён и [проверен](../results/dpo_v1/t4_verification.json). Блокнот скачивает [проверенный архив SFT](weights.md) и читает встроенные пары. Если GitHub недоступен, появится запрос ZIP с весами.
Все пары собраны локально в BF16. Запуск на Mac прервался после последнего шага до сохранения основных весов. На T4 обучение начинается с SFT в NF4 с вычислениями FP16. На T4 заново генерируются обе стороны теста.

1. В новом процессе запускаются два шага DPO для проверки reference, маски и сохранения.
2. Основной процесс вновь читает исходный SFT. Изменённые в smoke веса не переиспользуются. После восьмого шага адаптер записывается в каталог сеанса до вычисления итоговой валидации. Архив `rk2_t4_training.zip` скачивается после неё. Если валидация прервалась с ошибкой и сеанс жив, блокнот пытается выдать архив с пометкой `validation_complete=false` в metrics.json. Удаление среды Colab уничтожит её локальные файлы.
3. Следующий процесс генерирует ответы SFT и DPO. После него скачивается `rk2_t4_evaluation.zip`. Если браузер блокирует вторую загрузку, повторить строку `files.download` в последней ячейке.
4. Если у вас уже есть архив обучения, для сравнения в новом сеансе можно выбрать `EVALUATION_ONLY = True` и загрузить `rk2_t4_training.zip` по запросу. [Скачать исходный архив DPO](https://github.com/maria-igntv/lm-hw/releases/download/artifacts-dpo-v1-t4/rk2_t4_training.zip). При обрыве генерации в том же сеансе повторить только раздел 4.
5. Архивы оставлять раздельными с локальными результатами. Внешнюю разметку блокнот не запускает. Полная карта сопоставления остаётся у автора.

Раздельный вариант для коротких сессий включает [10](../notebooks/10_dpo_smoke.ipynb), [11](../notebooks/11_dpo_train.ipynb) и [12](../notebooks/12_dpo_evaluation.ipynb). Первые два используют исходный ZIP SFT v3 и [pairs.zip](../results/dpo_v1/pairs/pairs.zip), последний использует SFT и архив 11. Генератор блокнотов запускается командой `python3 script/build_rk2_notebooks.py`. Он встраивает локальные исходники и данные в блокноты. Публиковать изменения в GitHub для запуска не требуется.

## Если пробный запуск завершился с ошибкой

В актуальной версии вывод дочерних процессов виден в ячейках. Журнал раздела 2 хранится по пути `work / "rk2_train_smoke.log"` до удаления сеанса. Для диагностики важны последние строки внутреннего traceback, включая тип исключения. Их можно вывести в новой ячейке.

```python
print("\n".join((work / "rk2_train_smoke.log").read_text().splitlines()[-30:]))
```

В первом пробном запуске DPO на T4 оба шага показали `grad_norm=nan` и `loss≈0,6931`. Проверка весов завершилась с `Invalid update`. Для диагностики возможного переполнения градиентов начальный масштаб FP16 в GradScaler снижен до 16 для обоих запусков. LR и β остаются прежними. Автоматическое изменение масштаба сохраняется. Нулевой margin в начале допустим при одинаковых policy и reference, но NaN в норме градиента требует остановки.

После изменения масштаба до 16 в выполненном блокноте пилот и основной запуск прошли с конечными нормами градиентов. В архиве сохранены логи обоих запусков. В текущей версии блокнота дополнительно заданы явный индекс GPU, вывод ошибок и контроль пропусков оптимизатора. В исходном архиве отдельных файлов с флагами пропуска не было.

Журнал `fp16_steps.json` в папках `smoke` и `trained` фиксирует пропуски и масштаб после каждого шага. Если оптимизатор пропускает обновление, прогон останавливается. Для подтверждения успеха нужны 2 реальных обновления в пробном запуске и 8 в основном, конечные нормы градиента и веса, изменение LoRA policy, неизменность reference и точная повторная загрузка.

После исправления повторить раздел 2 в том же сеансе. Успешный пробный запуск сохраняет `smoke/metrics.json`. Перед разделом 3 должны пройти проверки замороженной reference и повторной загрузки адаптера.

## Протокол и происхождение пар

[07 и 08](../results/dpo_v1/pilot_analysis.md) остаются историческими экспериментами на T4 с оценками Qwen. Исходный [09](../notebooks/09_dpo_guided_generation.ipynb) предполагает 11 новых ответов с переиспользованием контролей из 07. Для него предусмотрена команда `python3 script/rk2.py import09 --archive RUN.zip --out RUN_DIR`. Для оставшихся 24 вопросов оригинального пула есть [09b](../notebooks/09b_dpo_expand.ipynb).

На Mac оба варианта восьми вопросов сгенерированы заново. Новый набор включает только записи из шести каталогов `mlx_*`. Матрицы SFT хранятся без изменений, alpha записана как 8 при rank 16 вместо 32 с внешним множителем 0,25. При инференсе MLX прибавляет 0,5 × B × A к базовой матрице в FP32 и округляет результат в BF16. В DPOTrainer адаптеры раздельные. Из-за округления результаты разных движков могут отличаться. Для генерации используются MLX 0.32.5 и mlx-lm 0.32.2, независимый генератор псевдослучайных чисел на каждую строку, temperature 0,7, top-k 20, top-p 0,8, лимит 768. Значение seed одинаково у вариантов одного вопроса.

## История локального запуска на Mac

Для повторения основного эксперимента используйте T4. Команды ниже документируют сбор пар и отдельный эксперимент с BF16. При локальном обучении на Mac с 24 ГБ памяти наблюдалась интенсивная подкачка.

Рабочая среда macOS arm64, Python 3.13, PyTorch 2.11.0, Transformers 5.22.1, PEFT 0.21.2, TRL 1.17.1, datasets 5.1.0, Accelerate 1.12.0. Базовый checkpoint и все исходные тензоры проверяются по SHA-256. Для повторного запуска на Mac нужна работающая поддержка MPS. Веса и локальные зависимости в `.venv/` исключены из Git. Путь к базовой модели можно изменить через `--model`.

```bash
python3 -m pip install --target .venv/rk2-mlx --no-deps mlx==0.32.5 mlx-metal==0.32.5 mlx-lm==0.32.2
export PYTHONPATH=.venv/rk2-mlx
rev=cdbee75f17c01a7cc42f958dc650907174af0554
base=.venv/rk2-qwen
mkdir -p "$base"
url=https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
curl -fsSL "https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507/revision/$rev?blobs=true" -o "$base/source_hashes.json"
cp "$base/source_hashes.json" "$base/model_info.json"
for name in config.json generation_config.json tokenizer_config.json model.safetensors.index.json tokenizer.json merges.txt vocab.json model-0000{1,2,3}-of-00003.safetensors; do
    curl -fsSL "$url/resolve/$rev/$name" -o "$base/$name"
done
python3 script/rk2.py prepare --archive /path/to/sft_v3_pilot_adapter_only.zip
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
work=results/dpo_v1
python3 script/verify_rk2_local.py
python3 script/rk2.py pairs --runs "$work"/mlx_{pilot,focus,expand,brief,extra,short} --reviews "$work/reviews.jsonl" --out "$work/rebuilt"
python3 script/rk2_train.py smoke --pairs "$work/smoke_pairs" --out "$work/repeat_smoke"
python3 script/rk2_train.py train --pairs "$work/rebuilt" --out "$work/repeat_train"
python3 script/rk2_report.py --train "$work/repeat_train"
python3 script/rk2_eval.py --run "$work/repeat_train" --out "$work/repeat_eval" --batch-size 16
python3 script/rk2_report.py --evaluation "$work/repeat_eval"
```

Для генерации с нуля выполнить `python3 script/rk2.py collect --batch-size 16 --out NEW_FOLDER` для первого пилота и повторить с флагами `--focus`, `--expand`, `--brief`, `--extra`, `--short`, каждый раз в отдельной папке. Сохранить все ответы. Перепроверить каждое решение для изменившихся текстов. Скрипт сборки проверяет хеши обеих сторон. Отдельный технический запуск `python3 script/rk2_train.py cpu-test --out NEW_FOLDER` использует крошечную случайную модель и старую задачу РК1, он проверяет только код.

## Судья

В каждом каталоге генерации `for_judge.zip` содержит слепую абсолютную оценку по рубрике v3. Загрузка результатов в формате ответов пилота 07 выполняется командой `python3 script/rk2_review.py RUN_DIR QWEN_RESULTS.zip`. В архиве необходим `qwen_results.jsonl` с request_id, judge_model, raw_response и score. Проверяются состав ID, структура, критерии и совпадение сырого JSON с разобранным. Исходные решения Codex сохраняются отдельно.

Для сравнения моделей пакет `pairwise_for_judge.zip` содержит два порядка на вопрос, а `absolute/for_judge.zip` — одиночные ответы. В парном файле JSONL у каждой записи нужны request_id и объект score с полями winner (A, B, tie), reason, critical_A, critical_B. Команда `python3 script/rk2_eval.py --out EVAL_DIR --scores SCORES.jsonl` сверяет ID и считает согласованные исходы. При неполном покрытии итоговый win rate не публикуется. Противоречивые решения сохраняются как disputed в знаменателе. Для повторения отдельного авторского разбора служит `python3 script/rk2_report.py --evaluation EVAL_DIR`.

## Проверка полученных результатов

Для дополнительного слепого сравнения до раскрытия карты следует брать только первое появление каждого вопроса в перемешанном `judge_requests.jsonl`. В `author_votes.jsonl` сохраняются `request_id`, `winner`, `reason` и два поля `status_A`, `status_B`. Значение `pass` требует выполнения всех обязательных критериев без существенных или критических ошибок. Пропуск или существенная ошибка дают `fail`, критическая рекомендация даёт `critical`. Ничья допускается и при двух неудовлетворительных ответах. Относительно лучший ответ тоже может получить `fail`.

В [каталоге теста](../results/dpo_v1/t4_eval/) есть 32 ответа и 16 голосов Codex. Для нового запуска нужно заново оценить тексты. Первыми двумя командами можно пересчитать текущие результаты без весов. Для проверки токенов нужны файлы токенизатора, для сверки тензоров нужны исходный адаптер SFT в `.venv/rk2-sft` и распакованный DPO в `results/dpo_v1/t4_train/adapter`. В комплекте для передачи исходный ZIP обучения лежит в `results/dpo_v1/t4_train/`. Распакуйте из него подкаталог `adapter/` рядом с ZIP перед проверкой тензоров. Для сверки с файлами из Colab можно добавить к команде `verify_rk2_t4.py` флаг `--originals ~/Downloads`, если в папке лежат два исходных архива и выполненный блокнот `RK2_T4 (1).ipynb`. Все проверки используют только сохранённые данные.

```bash
work=results/dpo_v1
python3 script/rk2_report.py --evaluation "$work/t4_eval"
python3 script/rk2_case_audit.py "$work/t4_eval"
HF_HUB_OFFLINE=1 python3 script/verify_rk2_local.py --evaluation "$work/t4_eval"
python3 script/verify_rk2_t4.py
python3 -m unittest discover -s checks
```

Для пересчёта голосов веса не нужны. Проверка токенов требует локальных файлов токенизатора. Пары читаются через `datasets.load_dataset("json", data_files={"train":"results/dpo_v1/pairs/train.jsonl", "validation":"results/dpo_v1/pairs/validation.jsonl"})`. В архиве весов основной адаптер находится в подкаталоге `adapter`. Он заменяет стартовый SFT при загрузке поверх исходной Qwen3. Множитель 0,25 уже учтён.
