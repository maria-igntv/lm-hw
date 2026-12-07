"""Build a pilot of SFT self-revision from the verified original drafts."""

import copy
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checks.dpo_v1 import read_jsonl, sha256_bytes

FIRST_RUN = 'dpo_pref_pilot_20261205T150954845765'
RESULTS = ROOT / 'results/dpo_v1' / FIRST_RUN
OUTPUT = ROOT / 'notebooks/08_dpo_preference_revision.ipynb'

REVISION_PROMPT = """Перепиши черновик ответа на исходный бытовой вопрос.
Оцени черновик как материал для правки. Сохрани верные детали и убери ошибки.
Проверь, что первая фраза согласуется с выводом, а расчёт использует данные из вопроса.
При непосредственном риске дай безопасный первый шаг, ответь на предложенный опасный способ
и укажи, к кому обратиться. Учитывай, откуда безопасно действовать.
Если запрошенное действие невозможно, предложи применимую альтернативу.
При неизвестных данных обозначь границы совета. Дай только исправленный ответ пользователю.
Исходный вопрос:
{question}

Черновик, который нужно проверить:
{draft}
"""


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Expected exactly one occurrence of: ' + old)
    return text.replace(old, new, 1)


def main():
    prepared = (ROOT / 'notebooks/07_dpo_preference_pilot.ipynb').read_bytes()
    manifest = json.loads((ROOT / 'data/dpo_v1/manifest.json').read_text())
    if sha256_bytes(prepared) != manifest['notebook_sha256']:
        raise ValueError('Original notebook differs from frozen manifest')
    pilot = json.loads(prepared)
    original = [''.join(cell['source']) for cell in pilot['cells'] if cell['cell_type'] == 'code']
    verification = json.loads((RESULTS / 'verification.json').read_text())
    if verification['status'] != 'verified_generation_awaiting_judge':
        raise ValueError('Expected verified original pilot receipt')
    samples_path = RESULTS / 'samples.jsonl'
    drafts = {row['question_id']: row['answer'] for row in read_jsonl(samples_path) if row['sample_index'] == 0}
    if set(drafts) != set(manifest['pilot_question_ids']):
        raise ValueError('Missing frozen sample 0 drafts')
    info = {'recipe': 'sft_self_revision_v1', 'original_run': FIRST_RUN,
            'original_draft_index': 0, 'original_samples_sha256': sha256_bytes(samples_path.read_bytes()),
            'original_archive_sha256': verification['input_sha256'][FIRST_RUN + '.zip']}
    cells = []

    def cell(kind, source):
        source = textwrap.dedent(source).strip() + '\n'
        row = {'cell_type': kind, 'metadata': {}, 'id': f'dpo-revision-{len(cells):02d}',
               'source': source.splitlines(keepends=True)}
        if kind == 'code':
            compile(source, row['id'], 'exec')
            row.update(execution_count=None, outputs=[])
        cells.append(row)

    cell('markdown', '''
    # 08 · Исправление черновиков SFT для preference-пилота

    **Colab → T4 GPU.** Запустите четыре кодовые ячейки сверху вниз.
    Используйте тот же ZIP адаптера, что в ноутбуке 07. Модель и масштаб прежние.
    Для каждого из восьми train-вопросов берётся первый черновик из прогона 07.
    Новая генерация пытается улучшить его по общей инструкции самопроверки.
    Пакет судье содержит исходный вопрос и точный итоговый ответ.
    В ноутбуке отсутствуют вопросы отложенного теста.
    ''')
    cell('code', original[0])
    cell('markdown', '## Загрузить исходный ZIP с адаптером SFT v3')
    setup = replace_once(original[1], "run_id = 'dpo_pref_pilot_'", "run_id = 'dpo_revision_pilot_'")
    setup += '\n' + f'DRAFTS = {drafts!r}\nREVISION_PROMPT = {REVISION_PROMPT!r}\nRECIPE = {info!r}\n'
    setup += textwrap.dedent('''
    PROTOCOL = {**PROTOCOL, 'samples_per_question': 1, 'seed_base': PROTOCOL['seed_base'] + 100000}
    metadata.update(protocol=PROTOCOL, recipe=RECIPE)
    (out / 'revision_template.txt').write_text(REVISION_PROMPT, encoding='utf-8')
    write_jsonl(out / 'drafts.jsonl', [{'question_id': qid, 'answer': answer, 'sample_index': 0}
                                       for qid, answer in DRAFTS.items()])
    save_metadata()
    ''')
    cell('code', setup)
    cell('markdown', '''
    ## Получить восемь исправленных ответов

    В живой сессии при прерывании повторите эту ячейку. Готовые ответы будут пропущены.
    ''')
    generation = replace_once(original[2],
        "    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question['question']}]",
        "    review = REVISION_PROMPT.format(question=question['question'], draft=DRAFTS[qid])\n"
        "    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': review}]")
    generation = replace_once(generation, "        if len(rows) == 6:\n            print('Первые шесть ответов сохранены.', flush=True)\n", '')
    cell('code', generation)
    cell('markdown', '''
    ## Скачать два архива

    Основной ZIP нужен для разбора и проверки происхождения.
    Пакет с окончанием `_for_judge.zip` содержит восемь новых заданий.
    Для оценки используйте Qwen3.8-27B и прежнюю схему из архива.
    ''')
    cell('code', original[3])
    metadata = copy.deepcopy(pilot['metadata'])
    metadata['colab']['name'] = OUTPUT.name
    artifact = {'cells': cells, 'metadata': metadata, 'nbformat': 4, 'nbformat_minor': 5}
    OUTPUT.write_text(json.dumps(artifact, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(OUTPUT)


if __name__ == '__main__':
    main()
