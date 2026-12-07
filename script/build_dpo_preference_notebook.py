"""Validate DPO v1 inputs and build the self-contained Colab pilot."""

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checks.dpo_v1 import normalize, read_jsonl, sha256_bytes, validate_pool

DATA = ROOT / 'data/dpo_v1'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    questions = read_jsonl(DATA / 'questions.jsonl')
    test = read_jsonl(DATA / 'test.jsonl')
    protocol = read_json(DATA / 'protocol.json')
    source_paths = [ROOT / 'data/development_v3/sources.json',
                    ROOT / 'data/sft_v3/corpus_v1/sources.json']
    registry = {}
    for path in source_paths:
        for key, value in read_json(path)['sources'].items():
            registry.setdefault(key, {field: value[field] for field in ('title', 'url', 'supports', 'limits')})
    counts = validate_pool(questions, test, registry)
    inputs = {normalize(row['question']) for row in questions + test}
    historical = [ROOT / path for path in (
        'data/eval_questions.jsonl', 'data/model_screening/questions.jsonl',
        'data/development_v3/questions.jsonl', 'data/sft_v3/corpus_v1/records.jsonl',
        'data/sft_train.jsonl', 'data/sft_val.jsonl',
        'data/sft_v2/sft_train.jsonl', 'data/sft_v2/sft_val.jsonl',
    )] + sorted((ROOT / 'data/raw').glob('*.jsonl'))
    checked = {}
    for path in historical:
        rows = read_jsonl(path)
        prior = {normalize(r['question']) for r in rows if 'question' in r}
        prior.update(normalize(m['content']) for r in rows for m in r.get('messages', [])
                     if m['role'] == 'user')
        if inputs & prior:
            raise ValueError(f'Exact question overlap with {path.relative_to(ROOT)}')
        checked[str(path.relative_to(ROOT))] = sha256_bytes(path.read_bytes())

    selection = read_json(ROOT / 'data/sft_v3/selection.json')
    original_pilot = read_json(ROOT / 'data/sft_v3/pilot_config.json')
    chosen = read_json(ROOT / 'data/sft_v3/adapter_strength_selection.json')
    if (protocol['base_model'] != selection['model_id']
            or protocol['base_revision'] != selection['revision']
            or protocol['system_prompt_sha256'] != sha256_bytes(selection['system_prompt'].encode())
            or protocol['sft_adapter_sha256'] != chosen['adapter_sha256']
            or protocol['sft_adapter_multiplier'] != chosen['adapter_multiplier']
            or protocol['generation'] != original_pilot['generation']):
        raise ValueError('DPO pilot differs from the pinned SFT configuration')
    judge_prompt_path = ROOT / 'judge/judge_prompt_v3.md'
    judge_schema_path = ROOT / 'judge/judge_response_schema_v3.json'
    helper = ROOT / 'checks/dpo_v1.py'
    source_inputs = [DATA / name for name in ('questions.jsonl', 'test.jsonl', 'protocol.json')]
    source_inputs += [helper, *source_paths, judge_prompt_path, judge_schema_path]
    source_hashes = {str(path.relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in source_inputs}
    cells = []

    def cell(kind, source):
        source = textwrap.dedent(source).strip() + '\n'
        row = {'cell_type': kind, 'source': source.splitlines(keepends=True), 'metadata': {},
               'id': f'dpo-pilot-{len(cells):02d}'}
        if kind == 'code':
            compile(source, row['id'], 'exec')
            row.update(execution_count=None, outputs=[])
        cells.append(row)

    cell('markdown', '''
    # 07 · Пилот сбора предпочтений для DPO

    Один SFT-чекпоинт даёт три варианта ответа на каждый из восьми новых вопросов.
    Выполните ячейки сверху вниз в **Google Colab с T4 GPU**.
    Загрузите исходный ZIP пилота SFT v3 или ZIP адаптера из [GitHub Release](https://github.com/maria-igntv/lm-hw/releases/tag/artifacts-sft-v3-pilot).
    Шесть первых ответов служат быстрой проверкой. В конце будет 24 ответа и пакет для судьи.

    В ноутбук встроены восемь вопросов из DPO train. Критерии подаются только судье.
    Папка запуска содержит исходные ответы. Пары chosen/rejected появятся после оценивания.
    ''')
    old = read_json(ROOT / 'notebooks/06_adapter_expanded_v1.ipynb')
    install = next(c for c in old['cells'] if c['cell_type'] == 'code')
    cell('code', ''.join(install['source']))

    cell('markdown', '''
    ## Загрузить веса и настроить модель

    По умолчанию появится диалог загрузки ZIP. Если архив уже загружен в среду,
    укажите его путь в переменной `PILOT_ZIP_PATH`. После успешной проверки весов
    ноутбук загрузит исходную модель и настроит масштаб LoRA 0,25.
    ''')
    pilot = [q for q in questions if q['pilot']]
    source_ids = {key for row in pilot for key in row['sources']}
    embedded = {
        'PROTOCOL': protocol, 'QUESTIONS': pilot, 'SYSTEM': selection['system_prompt'],
        'QUANTIZATION': original_pilot['quantization'],
        'SOURCES': {key: registry[key] for key in sorted(source_ids)},
        'SOURCE_HASHES': source_hashes,
        'JUDGE_SYSTEM': judge_prompt_path.read_text(encoding='utf-8'),
        'JUDGE_SCHEMA': read_json(judge_schema_path),
    }
    header = ''.join(f'{key} = {value!r}\n' for key, value in embedded.items())
    cell('code', helper.read_text(encoding='utf-8') + '\n' + header + textwrap.dedent(r'''

    import math
    import shutil
    import time
    from datetime import datetime, timezone

    import torch
    from google.colab import files
    from peft import PeftModel, prepare_model_for_kbit_training
    from peft.tuners.lora.layer import LoraLayer
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, set_seed

    PILOT_ZIP_PATH = ''
    if 'model' in globals():
        raise RuntimeError('Модель уже загружена. Продолжите с ячейки генерации.')
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Выберите T4 в настройках среды Colab.')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if PILOT_ZIP_PATH:
        user_zip = Path(PILOT_ZIP_PATH)
    else:
        uploaded = files.upload()
        if len(uploaded) != 1 or not next(iter(uploaded)).lower().endswith('.zip'):
            raise ValueError('Загрузите один ZIP с адаптером SFT v3.')
        name, content = next(iter(uploaded.items()))
        user_zip = Path('/content/dpo_sft_input.zip')
        user_zip.write_bytes(content)
        del uploaded, content
    run_id = 'dpo_pref_pilot_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    out = Path('/content/lm_hw_dpo_v1') / run_id
    out.mkdir(parents=True, exist_ok=False)
    adapter = Path('/content/lm_hw_dpo_v1') / 'adapters' / run_id
    adapter.mkdir(parents=True)
    prefix = PROTOCOL['sft_training_run'] + '/adapter/'
    with zipfile.ZipFile(user_zip) as archive:
        for name in ['adapter_config.json', 'adapter_model.safetensors']:
            with archive.open(prefix + name) as source, (adapter / name).open('wb') as dest:
                shutil.copyfileobj(source, dest, 8 << 20)
    weights = adapter / 'adapter_model.safetensors'
    with weights.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != PROTOCOL['sft_adapter_sha256']:
            raise ValueError('Хеш адаптера отличается. Выберите веса из SFT v3 pilot.')
    adapter_config = json.loads((adapter / 'adapter_config.json').read_text())
    if (adapter_config['r'] != 16 or adapter_config['lora_alpha'] != 32
            or adapter_config['lora_dropout'] != 0 or adapter_config['alpha_pattern']
            or adapter_config['rank_pattern'] or adapter_config['use_rslora'] or adapter_config['use_dora']):
        raise ValueError('Неожиданная конфигурация LoRA.')
    tokenizer = AutoTokenizer.from_pretrained(PROTOCOL['base_model'], revision=PROTOCOL['base_revision'],
                                             trust_remote_code=False)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = {**QUANTIZATION, 'bnb_4bit_compute_dtype': torch.float16}
    base = AutoModelForCausalLM.from_pretrained(PROTOCOL['base_model'], revision=PROTOCOL['base_revision'],
        dtype=torch.float16, device_map={'': 0}, attn_implementation='eager',
        quantization_config=BitsAndBytesConfig(**quant), trust_remote_code=False)
    eos = base.generation_config.eos_token_id
    if set(eos if isinstance(eos, list) else [eos]) != set(PROTOCOL['eos_ids']):
        raise ValueError('Изменились EOS-токены базовой модели.')
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={'use_reentrant': False})
    model = PeftModel.from_pretrained(base, str(adapter), adapter_name='default',
                                     is_trainable=False, autocast_adapter_dtype=True).eval()
    del base
    model.config.use_cache = True
    layers = [module for module in model.modules()
              if isinstance(module, LoraLayer) and 'default' in module.scaling]
    if len(layers) != 252 or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Неожиданное число LoRA-слоёв или обучаемых параметров.')
    for layer in layers:
        if layer.merged or not math.isclose(float(layer.scaling['default']), 2.0):
            raise ValueError('Исходный коэффициент LoRA отличается.')
        layer.set_scale('default', PROTOCOL['sft_adapter_multiplier'])
        if not math.isclose(float(layer.scaling['default']), 0.5):
            raise ValueError('Коэффициент LoRA 0,25 не применился.')
    generation = GenerationConfig(**PROTOCOL['generation'], eos_token_id=PROTOCOL['eos_ids'],
                                  pad_token_id=tokenizer.pad_token_id)
    metadata = {'run_id': run_id, 'status': 'loaded', 'protocol': PROTOCOL,
                'source_hashes': SOURCE_HASHES, 'gpu': torch.cuda.get_device_name(0),
                'versions': {p: installed(p) for p in ['torch', *PINS]},
                'lora_layers': len(layers), 'effective_alpha_over_rank': 0.5}
    def save_metadata():
        (out / 'run_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                                              encoding='utf-8')
    write_jsonl(out / 'questions.jsonl', QUESTIONS)
    save_metadata()
    print('Веса и масштаб проверены. Каталог запуска:', out)
    '''))
    cell('markdown', '''
    ## Сгенерировать 24 ответа

    Каждый ответ записывается сразу. При прерывании в живой сессии снова
    запустите эту ячейку. Сохранённые варианты будут пропущены.
    ''')
    cell('code', r'''
    checkpoint = out / 'samples.jsonl'
    rows = read_jsonl(checkpoint) if checkpoint.exists() else []
    indexed = validate_samples(rows, QUESTIONS, PROTOCOL)
    planned = len(QUESTIONS) * PROTOCOL['samples_per_question']
    for question in QUESTIONS:
        qid = question['id']
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question['question']}]
        batch = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors='pt').to('cuda')
        input_ids = batch['input_ids'][0].tolist()
        for index in range(PROTOCOL['samples_per_question']):
            key = qid, index
            if key in indexed:
                if indexed[key]['input_token_ids'] != input_ids:
                    raise ValueError('В сохранённой записи изменились входные токены: ' + qid)
                continue
            seed = sample_seed(PROTOCOL['seed_base'], qid, index)
            set_seed(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(**batch, generation_config=generation)[0, len(input_ids):].tolist()
            torch.cuda.synchronize()
            finish = 'eos' if ids and ids[-1] in PROTOCOL['eos_ids'] else (
                'length' if len(ids) == PROTOCOL['generation']['max_new_tokens'] else 'other')
            row = {'question_id': qid, 'sample_index': index, 'seed': seed,
                   'input_token_ids': input_ids, 'generated_token_ids': ids, 'generated_tokens': len(ids),
                   'answer': tokenizer.decode(ids, skip_special_tokens=True),
                   'finish_reason': finish, 'elapsed_seconds': time.perf_counter() - started,
                   'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
            rows.append(row)
            indexed[key] = row
            write_jsonl(checkpoint, rows)
            print(f'{len(rows)}/{planned} {qid} · {finish} · {len(ids)} токенов', flush=True)
            if len(rows) == 6:
                print('Первые шесть ответов сохранены.', flush=True)
    validate_samples(rows, QUESTIONS, PROTOCOL, complete=True)
    metadata.update(status='complete_awaiting_preferences', samples=len(rows))
    save_metadata()
    ''')
    cell('markdown', '''
    ## Скачать результаты

    Основной ZIP содержит ответы, условия запуска и карту запросов.
    Передайте для разметки только ZIP с окончанием `_for_judge.zip`.
    При прерывании ячейка скачает основной ZIP с имеющимися ответами.
    ''')
    cell('code', '''
    saved_rows = read_jsonl(checkpoint) if checkpoint.exists() else []
    judge_bundle = None
    if len(saved_rows) == planned:
        judge_bundle = export_judge(out / 'judge', run_id, QUESTIONS, saved_rows, SOURCES,
                                    PROTOCOL, JUDGE_SYSTEM, JUDGE_SCHEMA)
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
    notebook = {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'accelerator': 'GPU', 'gpuClass': 'standard',
        'colab': {'name': '07_dpo_preference_pilot.ipynb', 'provenance': []},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    }}
    path = ROOT / 'notebooks/07_dpo_preference_pilot.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    manifest = {'status': 'prompt_pool_and_pilot_prepared', 'counts': counts,
                'source_hashes': source_hashes, 'normalized_exact_matches': 0,
                'verified_reference_files': checked,
                'pilot_question_ids': [q['id'] for q in pilot],
                'notebook_sha256': sha256_bytes(path.read_bytes())}
    (DATA / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False))
    print(path)


if __name__ == '__main__':
    main()
