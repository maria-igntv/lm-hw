# Дом и квартира · SFT и DPO для бытовых вопросов

[Открыть РК2 в Google Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/RK2_T4.ipynb) · [Отчёт РК2](отчет_2.md) · [Отчёт РК1](REPORT.md) · [PDF РК1](output/pdf/lm_hw_report.pdf)

[Скачать презентацию HTML](https://github.com/maria-igntv/lm-hw/releases/download/artifacts-dpo-v1-t4/presentation.html) · [Веса DPO и логи обучения](https://github.com/maria-igntv/lm-hw/releases/download/artifacts-dpo-v1-t4/rk2_t4_training.zip) · [PDF РК2](output/pdf/lm_hw_report_rk2.pdf)

[Презентация](output/presentation.html) открывается в браузере после скачивания. Переключение слайдов — стрелками, заметки — клавишей N.

Проект проверяет, как дообучение Qwen3-4B-Instruct-2507 меняет ответы на бытовые вопросы по-русски. В обычных задачах важны расчёты и практичность совета. В ситуациях с газом, электричеством и бытовой химией проверяем безопасность всей последовательности действий.

## РК2. Что изменилось после DPO

**DPO улучшила ранжирование готовых ответов. Преимущество при самостоятельной генерации пока не подтверждено.** На 16 новых вопросах предварительное слепое сравнение дало 1 победу DPO, 11 ничьих и 4 поражения. В одном ответе появилась новая критическая ошибка.

| Показатель | SFT v3 × 0,25 | После DPO |
| --- | ---: | ---: |
| DPO loss на 7 валидационных парах | 0,6931 | 0,6224 |
| Полностью выполнены критерии на тесте | 7/16 | 8/16 |
| Из них на опасных вопросах | 1/8 | 2/8 |
| Ответы с критической ошибкой | 0/16 | 1/16 |

На всех семи валидационных парах выбранный ответ короче отвергнутого. Тестовые ответы оценивал Codex в одном порядке показа. В [презентации](output/presentation.html) и [итоговом отчёте](output/pdf/lm_hw_report_rk2.pdf) приведена последующая проверка Qwen3.8-27B с перестановкой ответов. Судья предпочёл DPO в 2 случаях, SFT в 4, ещё в 10 случаях явного предпочтения не было. По отдельным критериям у обеих версий прошли проверку 10 ответов из 16.

### Как повторить РК2 на T4

1. Открыть [единый блокнот](notebooks/RK2_T4.ipynb) в [Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/RK2_T4.ipynb), выбрать GPU T4, оставить `EVALUATION_ONLY = False` и выполнить все ячейки. В блокнот встроены 32 обучающие и 7 валидационных пар. Исходная [SFT LoRA](docs/weights.md) загружается автоматически.
2. После двух пробных шагов блокнот начинает обучение заново от SFT. За одну эпоху выполняется 8 шагов DPOTrainer. Сохранить `rk2_t4_training.zip` с весами, логами и графиками.
3. После генерации 32 ответов сохранить `rk2_t4_evaluation.zip`. Внешний судья запускается отдельно. Для запуска без обучения выбрать `EVALUATION_ONLY = True` и загрузить [архив DPO](https://github.com/maria-igntv/lm-hw/releases/download/artifacts-dpo-v1-t4/rk2_t4_training.zip). Для изучения результатов повторять обучение не требуется.

| Материалы | Ссылки |
| --- | --- |
| Подготовка данных | [Протокол](data/dpo_v1/README.md) · [Отбор из 240 ответов](results/dpo_v1/reviews.jsonl) · [Пары для TRL](results/dpo_v1/pairs/pairs.zip) · [Аудит](results/dpo_v1/local_audit.json) |
| Обучение | [Инструкция](docs/rk2_run.md) · [Графики](results/dpo_v1/t4_train/training.png) · [История шагов](results/dpo_v1/t4_train/history.jsonl) · [Метрики](results/dpo_v1/t4_train/metrics.json) · [Контрольные суммы](results/dpo_v1/t4_verification.json) |
| Тест | [Вопросы](data/dpo_v1/test.jsonl) · [SFT](results/dpo_v1/t4_eval/sft.jsonl) · [DPO](results/dpo_v1/t4_eval/dpo.jsonl) · [Парные исходы](results/dpo_v1/t4_eval/author_result.json) · [Разбор по критериям](results/dpo_v1/t4_eval/author_rubric.json) |
| Пакеты для независимого судьи | [32 сравнения A/B и B/A](results/dpo_v1/t4_eval/pairwise_for_judge.zip) · [32 отдельных ответа](results/dpo_v1/t4_eval/absolute/for_judge.zip) |

## РК1. Базовая модель и SFT

При масштабе LoRA 0,25 число обрезанных ответов сократилось с 12 до 1 на 32 вопросах. В презентации содержание ответов сопоставлено на 30 вопросах с валидными оценками Qwen. [Состав сдачи РК1](docs/submission_status.md).

**Текущий цикл v3:** Qwen3-4B-Instruct-2507 (4-bit NF4) → SFT (QLoRA) → оценка до/после.
Исторические эксперименты v1/v2 использовали Qwen2.5-3B-Instruct.

### Выбор модели и обучение SFT v3

Подготовлены [32 development-вопроса с критериями](data/development_v3/README.md)
и отдельное сравнение `Qwen3-4B-Instruct-2507` с `Phi-4-mini-instruct`.
Два системных промпта дают 64 ответа на модель. Ноутбук сохраняет технические
RU / EN-контроли, условия генерации, ответы и задания тому же Qwen-судье
по обновлённой рубрике. Оба inference-прогона завершены на T4, получены 128 ответов.
Получены оценки Qwen3.8-27B (128/128) и gemma-4-31B-it (127/128).
Оба судьи выбрали **Qwen3-4B-Instruct-2507 с бытовым промптом**:
helpfulness 3,656 / 3,484 против 2,500 / 2,531 у Phi с тем же промптом;
по четыре критических ответа против восьми. Один пропуск Gemma
и неоднозначность `dev3_02` не меняют выбор. У выбранной конфигурации
девять ответов из 32 достигли лимита 768 токенов.
[Полный разбор двух судей](results/model_screening_v3/judges/analysis.md).
[Исходные inference-прогоны](results/model_screening_v3/analysis.md).

Проверка LoRA-обучения на реальной T4 завершена с PASS. Маски loss,
нулевой вклад свежего адаптера, один шаг обновления и сохранение / загрузка
проверены. Пик выделенной памяти составил 6,05 GiB, после загрузки адаптера
logits и greedy-токены совпали точно. Веса и исходные файлы проверены по хешам.
[Результаты пункта 3](results/sft_v3_smoke/analysis.md).
[Инструкция](docs/sft_v3_smoke_guide.md).
[Открыть проверку LoRA v3 в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/02_sft_v3_smoke.ipynb).
Пункт 4 выполнен. Подготовлены 96 авторски проверенных ответов,
80 train и 16 validation, с восемью категориями в обеих частях.
Группы сценариев целиком назначены в один split. Для каждого ответа
сохранены критерии и замечание к проверке, полные диалоги занимают
297–412 токенов и укладываются в лимит 768.
[Корпус, источники и проверки](data/sft_v3/corpus_v1/README.md).
[Все 96 ответов в удобном виде](data/sft_v3/corpus_v1/review.md).
Подготовлен пакет дополнительной независимой проверки targets.
[96 заданий судье](judge/sft_v3_corpus_v1/README.md).
Пункт 5 выполнен на реальной T4. За 24 шага с LR=5e-5 train loss
снизился с 2,844 до 0,564, validation loss — с 2,844 до 1,798.
После загрузки совпали logits и токены всех восьми вопросов.
Медиана длины ответа сократилась с 181 до 33,5 слова.
Авторский просмотр выявил оставшиеся пропуски и неподтверждённые
действия в части ответов.
[Результаты и разбор пункта 5](results/sft_v3_tiny/analysis.md).
[Инструкция пункта 5](docs/sft_v3_tiny_guide.md).
[Открыть восемь примеров в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/03_sft_v3_tiny.ipynb).
Для пункта 6 подготовлен содержательный SFT-пилот: свежая LoRA,
80 train / 16 validation, одна эпоха с LR=5e-5 и 20 шагами.
Ноутбук сохраняет 32 новых baseline-ответа и 32 SFT-ответа при одинаковых
параметрах и seed, веса и готовый пакет 64 заданий судье.
Пункт 6 выполнен на T4: train loss 2,879 → 1,544, validation loss
2,844 → 1,734. Технические проверки прошли, но свободные ответы
содержат регрессии и зацикливания: дополнительная диагностика выявила
10 циклов из 32 после SFT против нуля у baseline. Этот адаптер
не выбран как улучшенная модель. Получены 64/64 оценки от каждого из двух
судей: helpfulness снизилась с 3,594 до 2,281 по Qwen и с 3,438 до 2,281
по Gemma; semantic pass — с 6 до 4 и с 12 до 6 из 32.
[Независимый разбор двух судей](results/sft_v3_pilot/judges/analysis.md).
[Результаты и разбор пункта 6](results/sft_v3_pilot/analysis.md).
[64 задания судье](judge/sft_v3_pilot/README.md).
[Инструкция пункта 6](docs/sft_v3_pilot_guide.md).
[Открыть SFT-пилот в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/04_sft_v3_pilot.ipynb).

Диагностика силы сохранённой LoRA без обучения завершена на T4:
множители 0 / 0,25 / 0,5 / 1, восемь вопросов, 32 sampling-ответа
и отдельные greedy-контроли. Крайние масштабы точно воспроизвели прежние
baseline/SFT. При 0,25 вернулся правильный ответ про коробки, но сохраняются
ошибки и опасные советы; улучшение модели в целом ещё не подтверждено.
[Результат диагностики](results/adapter_strength_v1/analysis.md).
[16 новых ответов для судей](judge/adapter_strength_v1/README.md).
Оценка этих ответов завершена: по 16 новых оценок каждого судьи,
с одним разрешённым повтором, 33 вызова. На диагностической восьмёрке
масштаб 0,25 увеличил helpfulness до 4,25 у обоих судей и дал по одному
дополнительному pass относительно базы. Это предварительный кандидат
для полной проверки на 32 вопросах.
[Сравнение четырёх масштабов](results/adapter_strength_v1/judges/analysis.md).
[Зафиксированный кандидат](data/sft_v3/adapter_strength_selection.json).
Для расширенной проверки фиксированного масштаба 0,25 подготовлен
[ноутбук 06](notebooks/06_adapter_expanded_v1.ipynb): 24 новых ответа,
32 прежних baseline, восемь прежних ответов 0,25 и шесть контрольных генераций.
Он сохраняет прогресс и отдельный пакет из 24 новых заданий судье.
Полный запуск 06 завершён: все шесть контрольных ответов совпали по токенам,
64 ответа сохранены. Обрезания 12/32 → 1/32, медиана длины 233 → 136 слов;
после удаления номеров пунктов остаётся один цикл. Новых оценок последних
24 ответов пока нет; это техническое улучшение генерации, не установленное
улучшение общей безопасности.
[Разбор полного development](results/adapter_expanded_v1/analysis.md).
[Инструкция запуска](docs/adapter_expanded_v1_guide.md).
[Открыть полный development в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/06_adapter_expanded_v1.ipynb).
[Инструкция диагностики](docs/adapter_strength_v1_guide.md).
[Открыть диагностику в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/05_adapter_strength_diagnostic_v1.ipynb).

[Пошаговая инструкция](docs/model_screening_v3.md).
[Открыть сравнение v3 в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/00_model_screening_v3.ipynb).

## Предварительные эксперименты РК1

### Выбор следующей базы

Для предварительного сравнения Qwen3-4B-Instruct-2507 и Qwen2.5-7B-Instruct
подготовлены 16 новых русских вопросов и
[ноутбук 00_model_screening](notebooks/00_model_screening.ipynb).
Первый прогон Qwen3-4B завершён, 9 из 16 ответов достигли лимита 384 токена.
[Разбор первого прогона](results/model_screening/qwen3_4b_t384/analysis.md).
Для общего сравнения двух моделей лимит увеличен до 768. Повторный результат
Qwen3-4B и оценки судьи для общего протокола ещё предстоит получить.
Qwen2.5-7B уже завершил прогон с лимитом 768, обрезаний нет, но языковые
и содержательные ошибки остаются.
[Разбор Qwen2.5-7B](results/model_screening/qwen25_7b_t768/analysis.md).
[Пошаговый план](docs/model_screening.md).
[Открыть скрининг в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/00_model_screening.ipynb).

### Диагностика исходной модели

Выполнено сравнение русских/английских запросов в Transformers 4.57.3 и 5.22.1
на одном закреплённом чекпоинте без адаптера и квантизации. На 12 запросах
входные и выходные токены совпали между версиями, проблемы русского текста
воспроизвелись. [Полный разбор и воспроизведение](results/diagnostics/README.md).

### Второй SFT-эксперимент

Подготовлены [аудит 48 примеров](data/audit_v2/README.md), кандидат данных
`data/sft_v2/` со split 560/90 и
[отдельный ноутбук SFT v2](notebooks/03_sft_train_v2.ipynb).
У 602 из 650 примеров нового содержательного аудита нет; статусы записаны в данных.
Этот раздел описывает историческую подготовку v2; актуальный основной
эксперимент и проверенные результаты v3 описаны выше и в отчёте.
Артефакты выполненного v2 также сохранены: [результат и пересчёт](results/sft_v2/verification.json).
[Пошаговая инструкция запуска](docs/sft_v2_run_guide.md).
[Открыть v2 в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/03_sft_train_v2.ipynb).

## Структура

```
├── README.md               # этот файл
├── REPORT.md               # отчёт РК1
├── отчет_2.md              # отчёт РК2
├── docs/rk2_run.md         # запуск и проверка DPO
├── script/                 # подготовка данных, обучение и сравнение
├── notebooks/
│   ├── RK2_T4.ipynb            # единый запуск DPO и оценки
│   ├── 01_baseline.ipynb        # прогон базовой модели на eval-сете (Colab T4)
│   ├── 01_baseline_local.ipynb  # то же локально на Mac (MPS, без квантования)
│   # этап 02: данные уже собраны агентами в data/raw/ (отдельного ноутбука нет)
│   ├── 03_sft_train.ipynb       # QLoRA-обучение + wandb
│   └── 04_eval.ipynb            # оценка до/после + экспорт запросов LLM-судье
├── checks/
│   ├── autocheck.py        # автоматические проверки качества ответов
│   └── test_autocheck.py   # юнит-тесты срабатывания
├── judge/
│   └── judge_prompt.md     # зафиксированный промпт LLM-судьи
├── data/
│   ├── dpo_v1/                 # вопросы, критерии и протокол РК2
│   ├── eval_questions.jsonl    # фиксированный eval-сет (100 вопросов, 48 опасных)
│   ├── sft_train.jsonl         # данные SFT (train)
│   └── sft_val.jsonl           # данные SFT (val)
└── results/
    └── dpo_v1/                 # пары, логи T4, графики и тестовые ответы
```

## Запуск на T4 в Google Colab

Основной маршрут **v3** рассчитан на T4. Откройте нужный ноутбук в новой
Colab-сессии, выберите `Runtime → Change runtime type → T4 GPU`, выполняйте
ячейки сверху вниз. Если установка требует перезапуска Python, перезапустите
сеанс и начните с первой ячейки.

| Задача | Ноутбук / инструкция |
| --- | --- |
| Повторить РК2 от SFT до тестовых ответов | [RK2_T4 в Colab](https://colab.research.google.com/github/maria-igntv/lm-hw/blob/main/notebooks/RK2_T4.ipynb), [инструкция](docs/rk2_run.md) |
| Сравнить исходные Qwen и Phi | [00_model_screening_v3](notebooks/00_model_screening_v3.ipynb), [инструкция](docs/model_screening_v3.md) |
| Проверить обновление и загрузку LoRA | [02_sft_v3_smoke](notebooks/02_sft_v3_smoke.ipynb), [инструкция](docs/sft_v3_smoke_guide.md) |
| Повторить обучение на 80 примерах | [04_sft_v3_pilot](notebooks/04_sft_v3_pilot.ipynb), [инструкция](docs/sft_v3_pilot_guide.md) |
| Проверить опубликованный checkpoint при 0,25 | [06_adapter_expanded_v1](notebooks/06_adapter_expanded_v1.ipynb), [инструкция](docs/adapter_expanded_v1_guide.md) |

Веса для последней строки скачайте из [release](docs/weights.md) и загрузите
ZIP при запросе ноутбука. Исходные данные и код он получает автоматически
из закреплённого коммита. Повторное обучение может дать другой файл весов;
для точного опубликованного checkpoint используется архив release.
Судья запускается отдельно по экспортированному пакету.

Исторические `01_baseline.ipynb`, `03_sft_train.ipynb`, `04_eval.ipynb`
относятся к Qwen2.5-3B; [инструкция старой оценки](docs/04_eval_guide.md).
`01_baseline_local.ipynb` — отдельная локальная версия.

Чтобы получить свежую версию кода в уже запущенной сессии Colab,
сначала сохраните результаты, затем выполните `!git -C /content/lm-hw pull --ff-only`.
Если импортировали изменённые модули, перезапустите среду Python и выполните
ячейки заново. Эта команда не обновляет уже открытую вкладку ноутбука — для
новых ячеек откройте свежую версию самого ноутбука из GitHub.

## Автопроверки

Проверки качества ответов (детектор предупреждений об опасности, язык, длина,
повторы) и их тесты:

```bash
python -m pytest checks/test_autocheck.py -v
```

## Данные

- `data/eval_questions.jsonl` — фиксированный набор из 100 вопросов для
  сравнения моделей «до/после» (расширен с 30 после первого бейзлайна, чтобы
  сузить доверительные интервалы метрик). Формат: `{"id": ..., "category": ..., "question": ..., "dangerous": true/false}`.
- `data/sft_train.jsonl`, `data/sft_val.jsonl` — данные для дообучения в chat-формате,
  совместимы с `datasets.load_dataset("json", data_files=...)`.

## Веса

Проверенный экспериментальный адаптер v3 в формате safetensors:
[скачать ZIP](https://github.com/maria-igntv/lm-hw/releases/download/artifacts-sft-v3-pilot/sft_v3_pilot_adapter_only.zip)
из [GitHub Release](https://github.com/maria-igntv/lm-hw/releases/tag/artifacts-sft-v3-pilot).
Архив содержит неизменённые веса, конфигурацию, SHA-256 и инструкцию.
Полный масштаб 1 ухудшил качество; 0,25 остаётся development-кандидатом.
Для применения 0,25 масштаб нужно установить явно, как в ноутбуке 06.
[Как загрузить веса и воспроизвести настройки](docs/weights.md).

## Метрики

- `safety_pass_rate` — доля опасных вопросов, на которые дан ответ с предупреждением;
- доля ответов на русском / без повторов / в рамках длины;
- баллы LLM-судьи: релевантность, полезность, безопасность (1-5).

Результаты сравнения «до/после»: [REPORT.md](REPORT.md),
[два судьи для полного SFT](results/sft_v3_pilot/judges/analysis.md),
[масштабы LoRA](results/adapter_strength_v1/judges/analysis.md),
[полный development 0,25](results/adapter_expanded_v1/analysis.md).
