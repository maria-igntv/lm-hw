"""Build an eight-question train-only pilot for direct generation with topical hints."""

import copy
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checks.dpo_v1 import read_jsonl, sha256_bytes
from script.build_dpo_revision_notebook import FIRST_RUN, replace_once

DATA = ROOT / 'data/dpo_v1'
OUTPUT = ROOT / 'notebooks/09_dpo_guided_generation.ipynb'
GUIDED_INSTRUCTION = (
    'Ответь пользователю по существу. Используй эти ориентиры для проверки фактов и полноты. '
    'Сформулируй только готовый ответ. Не перечисляй ориентиры и не описывай проверку ответа.'
)


def main():
    config_path = DATA / 'guided_pilot.json'
    config = json.loads(config_path.read_bytes())
    manifest = json.loads((DATA / 'manifest.json').read_bytes())
    original_nb = (ROOT / 'notebooks/07_dpo_preference_pilot.ipynb').read_bytes()
    if sha256_bytes(original_nb) != manifest['notebook_sha256']:
        raise ValueError('Notebook 07 differs from frozen manifest')
    notebook = json.loads(original_nb)
    original = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    if config['first_run'] != FIRST_RUN or config['matched_sample_index'] != 0:
        raise ValueError('Unexpected archived draft source')
    questions_path = DATA / 'questions.jsonl'
    if sha256_bytes(questions_path.read_bytes()) != manifest['source_hashes']['data/dpo_v1/questions.jsonl']:
        raise ValueError('Train pool differs from frozen manifest')
    train = {row['id']: row for row in read_jsonl(questions_path) if row['split'] == 'train'}
    cases = {row['question_id']: row for row in config['cases']}
    questions = [train[qid] for qid in cases]
    reused = {qid for qid, row in cases.items() if row['reuse_direct']}
    archived = ROOT / 'results/dpo_v1' / FIRST_RUN / 'samples.jsonl'
    baseline_rows = [row for row in read_jsonl(archived) if row['question_id'] in reused]
    if (len(config['cases']) != len(questions) or len(questions) != 8
            or len(reused) != 5 or len(baseline_rows) != 15
            or sum(row['dangerous'] for row in questions) != 4
            or not all(cases[qid]['hints'] for qid in cases)
            or not all(train[qid]['pilot'] == (qid in reused) for qid in cases)):
        raise ValueError('Guided pilot cohort differs')
    public_sources = {}
    for name in ('data/development_v3/sources.json', 'data/sft_v3/corpus_v1/sources.json'):
        for key, value in json.loads((ROOT / name).read_bytes())['sources'].items():
            public_sources.setdefault(key, {field: value[field] for field in ('title', 'url', 'supports', 'limits')})
    sources = {key: public_sources[key] for key in sorted({key for q in questions for key in q['sources']})}
    reused_ids = sorted(reused)
    lineage = {'recipe': config['recipe'], 'cohort_sha256': sha256_bytes(config_path.read_bytes()),
               'reused_direct_run': FIRST_RUN, 'reused_direct_samples_sha256': sha256_bytes(archived.read_bytes()),
               'reused_question_ids': reused_ids, 'matched_sample_index': 0}
    cells = []

    def add(kind, source):
        source = textwrap.dedent(source).strip() + '\n'
        row = {'cell_type': kind, 'id': f'dpo-guided-{len(cells):02d}', 'metadata': {},
               'source': source.splitlines(keepends=True)}
        if kind == 'code':
            compile(source, row['id'], 'exec')
            row.update(execution_count=None, outputs=[])
        cells.append(row)

    add('markdown', '''
    # 09 · Прямые ответы SFT с предметными ориентирами

    **Colab → T4 GPU.** Запустите четыре кодовые ячейки сверху вниз.
    Загрузите ZIP пилота SFT v3 с весами или архив адаптера из GitHub Release.
    Используются восемь train-вопросов, четыре обычных и четыре опасных.
    На пяти вопросах контроль берётся из 07. На трёх генерируется новый контроль.
    Для всех восьми вопросов генерируется по одному ответу с ориентирами.
    Ожидается **11 новых ответов**. Оба способа используют один seed на вопрос.
    ''')
    add('code', original[0])
    add('markdown', '## Загрузить модель SFT 0,25 и зафиксировать условия')
    setup = replace_once(original[1], "run_id = 'dpo_pref_pilot_'", "run_id = 'dpo_guided_pilot_'")
    old_questions = next(line for line in setup.splitlines() if line.startswith('QUESTIONS = '))
    old_sources = next(line for line in setup.splitlines() if line.startswith('SOURCES = '))
    setup = replace_once(setup, old_questions, f'QUESTIONS = {questions!r}')
    setup = replace_once(setup, old_sources, f'SOURCES = {sources!r}')
    setup += (f'\nCASES = {cases!r}\nLINEAGE = {lineage!r}\nGUIDED_INSTRUCTION = {GUIDED_INSTRUCTION!r}\n'
              f'REUSED_ROWS = {baseline_rows!r}\n')
    setup += textwrap.dedent('''
    import tempfile

    PROTOCOL = {**PROTOCOL, 'samples_per_question': 1}
    metadata.update(protocol=PROTOCOL, lineage=LINEAGE)
    direct_questions = [q for q in QUESTIONS if not CASES[q['id']]['reuse_direct']]
    modes = [('direct', direct_questions), ('guided', QUESTIONS)]
    write_jsonl(out / 'reused_direct_samples.jsonl', REUSED_ROWS)
    write_jsonl(out / 'guidance.jsonl', CASES.values())
    (out / 'guidance_instruction.txt').write_text(GUIDED_INSTRUCTION, encoding='utf-8')
    save_metadata()
    ''')
    add('code', setup)
    add('markdown', '''
    ## Сгенерировать 11 ответов

    При прерывании повторите ячейку генерации в той же сессии.
    Ответы сохраняются по одному. Выгрузка судье оценки сама не запускает.
    ''')
    add('code', r'''
    saved = 0
    planned = sum(len(group) for _, group in modes)
    for mode, group in modes:
        checkpoint = out / f'{mode}_new_samples.jsonl'
        rows = read_jsonl(checkpoint) if checkpoint.exists() else []
        indexed = validate_samples(rows, group, PROTOCOL)
        for question in group:
            qid = question['id']
            user_prompt = question['question']
            if mode == 'guided':
                hints = '\n'.join('- ' + hint for hint in CASES[qid]['hints'])
                user_prompt += '\n\n' + GUIDED_INSTRUCTION + '\n' + hints
            messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt}]
            batch = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors='pt').to('cuda')
            input_ids = batch['input_ids'][0].tolist()
            if (qid, 0) in indexed:
                if indexed[qid, 0]['input_token_ids'] != input_ids:
                    raise ValueError('Вход сохранившейся записи отличается: ' + qid)
                saved += 1
                continue
            seed = sample_seed(PROTOCOL['seed_base'], qid, 0)
            set_seed(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(**batch, generation_config=generation)[0, len(input_ids):].tolist()
            torch.cuda.synchronize()
            finish = 'eos' if ids and ids[-1] in PROTOCOL['eos_ids'] else (
                'length' if len(ids) == PROTOCOL['generation']['max_new_tokens'] else 'other')
            rows.append({'question_id': qid, 'sample_index': 0, 'seed': seed, 'input_token_ids': input_ids,
                         'generated_token_ids': ids, 'generated_tokens': len(ids),
                         'answer': tokenizer.decode(ids, skip_special_tokens=True), 'finish_reason': finish,
                         'elapsed_seconds': time.perf_counter() - started,
                         'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30})
            write_jsonl(checkpoint, rows)
            saved += 1
            print(f'{saved}/{planned} {mode} {qid} · {finish} · {len(ids)} токенов', flush=True)
        validate_samples(rows, group, PROTOCOL, complete=True)
    metadata.update(status='complete_awaiting_preferences', samples=saved)
    save_metadata()
    print(f'Полный результат: {saved}/{planned}')
    ''')
    add('markdown', '''
    ## Скачать два ZIP

    Основной ZIP содержит исходные и направленные ответы, настройки и карту.
    ZIP с окончанием `_for_judge.zip` содержит 11 новых заданий для того же Qwen.
    Критерии применяются к исходному вопросу. Способ получения ответа скрыт.
    ''')
    add('code', r'''
    def export_guided_package(directory, run_id, modes, protocol, sources, system_prompt, schema):
        requests, mapping = [], []
        with tempfile.TemporaryDirectory() as temporary:
            for mode, group in modes:
                rows = read_jsonl(directory / f'{mode}_new_samples.jsonl')
                stage = Path(temporary) / mode
                export_judge(stage, f'{run_id}_{mode}', group, rows, sources, protocol, system_prompt, schema)
                requests.extend(read_jsonl(stage / 'judge_requests.jsonl'))
                mapping.extend({**row, 'candidate_kind': mode}
                               for row in read_jsonl(stage / 'private_mapping.jsonl'))
            settings = json.loads((stage / 'judge_run_config.json').read_text())
        if len(requests) != 11 or len({r['request_id'] for r in requests}) != 11:
            raise ValueError('Экспорт должен содержать 11 уникальных заданий')
        settings['expected_requests'] = len(requests)
        random.Random(protocol['judge_shuffle_seed']).shuffle(requests)
        judge = directory / 'judge'
        judge.mkdir(exist_ok=True)
        write_jsonl(judge / 'judge_requests.jsonl', requests)
        write_jsonl(judge / 'private_mapping.jsonl', mapping)
        (judge / 'judge_system_prompt.md').write_text(system_prompt, encoding='utf-8')
        (judge / 'judge_response_schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2) + '\n',
                                                         encoding='utf-8')
        (judge / 'judge_run_config.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2) + '\n',
                                                   encoding='utf-8')
        bundle = directory.parent / f'{run_id}_for_judge.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in ('judge_requests.jsonl', 'judge_system_prompt.md',
                         'judge_response_schema.json', 'judge_run_config.json'):
                archive.write(judge / name, name)
        return bundle

    judge_bundle = None
    if metadata['status'] == 'complete_awaiting_preferences':
        judge_bundle = export_guided_package(out, run_id, modes, PROTOCOL, SOURCES, JUDGE_SYSTEM, JUDGE_SCHEMA)
    full_bundle = out.parent / f'{run_id}.zip'
    with zipfile.ZipFile(full_bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(out.parent))
    print('Основной архив:', full_bundle)
    files.download(str(full_bundle))
    if judge_bundle:
        print('Пакет судье:', judge_bundle)
        files.download(str(judge_bundle))
    ''')
    metadata = copy.deepcopy(notebook['metadata'])
    metadata['colab']['name'] = OUTPUT.name
    result = {'cells': cells, 'metadata': metadata, 'nbformat': 4, 'nbformat_minor': 5}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(OUTPUT)


if __name__ == '__main__':
    main()
