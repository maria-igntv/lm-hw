"""Bundle the same CLI used locally into offline-source Colab notebooks."""
import base64
import json
import textwrap
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'notebooks'
DATA = ROOT / 'data/dpo_v1'


def bundle():
    manifest = json.loads((DATA / 'manifest.json').read_text())
    protocol = json.loads((DATA / 'protocol.json').read_text())
    names = list(manifest['source_hashes']) + [
        'data/dpo_v1/extra.jsonl', 'data/dpo_v1/focused_train.json', 'data/dpo_v1/manifest.json', 'data/dpo_v1/guided_pilot.json',
        f"results/sft_v3_pilot/{protocol['sft_training_run']}/adapter/adapter_config.json",
        'script/rk2_report.py','checks/adapter_expanded_v1.py','checks/screening_v3.py','checks/autocheck.py','checks/evaluation.py','script/rk2.py', 'script/rk2_train.py', 'script/rk2_eval.py',
        'script/build_dpo_guided_notebook.py','script/build_dpo_revision_notebook.py']
    content = {name:(ROOT / name).read_text() for name in names}
    name = 'data/sft_v3/corpus_v1/train.jsonl'
    content[name] = (ROOT/name).read_text().splitlines(keepends=True)[0]
    return base64.b64encode(zlib.compress(json.dumps(content, ensure_ascii=False).encode(), 9)).decode()


def build(stage, name, title, instructions, command):
    cells = []
    def add(kind, source):
        source = textwrap.dedent(source).strip()+'\n'
        cell = dict(cell_type=kind, metadata={}, id=stage+'-'+str(len(cells)),
                    source=source.splitlines(keepends=True))
        if kind == 'code':
            compile(source, name, 'exec')
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add('markdown', f'# {title}\n\nColab T4. Используйте новый сеанс. {instructions}')
    nb = json.loads((NB / '09_dpo_guided_generation.ipynb').read_text())
    install = ''.join(next(c for c in nb['cells'] if c['cell_type']=='code')['source'])
    add('code', install.replace('PINS = {', "PINS = {'trl':'1.17.1','datasets':'5.1.0',"))
    add('code', """
        import base64, json, zlib, shutil, zipfile, tempfile, torch
        from pathlib import Path
        from google.colab import files
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
        work = Path(tempfile.mkdtemp(dir='/content'))
        for rel, text in json.loads(zlib.decompress(base64.b64decode('PAYLOAD'))).items():
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)

        def run(script, *args):
            from collections import deque
            cmd = [sys.executable, '-u', 'script/' + script + '.py', *map(str,args)]
            label = script + ('_' + str(args[0]) if args and str(args[0]).isidentifier() else '')
            log = work / (label + '.log')
            print('Журнал', log, flush=True)
            tail = deque(maxlen=24)
            with log.open('a',encoding='utf-8') as stream, subprocess.Popen(
                    cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding='utf-8', errors='replace', bufsize=1) as proc:
                try:
                    for line in proc.stdout:
                        stream.write(line)
                        stream.flush()
                        print(line, end='', flush=True)
                        tail.append(line)
                    code = proc.wait()
                except BaseException:
                    proc.kill()
                    raise
            if code:
                raise RuntimeError(f'{label} завершился с кодом {code}. Журнал {log}\\n' + ''.join(tail))

        def upload(label):
            print(label)
            (name, content), = files.upload().items()
            path = work / Path(name).name
            path.write_bytes(content)
            return path

        run('rk2','prepare','--archive',upload('Загрузите исходный ZIP SFT v3'))
    """.replace('PAYLOAD', bundle()))
    if stage in ('smoke','train'):
        add('code', """
            with zipfile.ZipFile(upload('Загрузите pairs.zip')) as archive:
                pairs = work / 'pairs'
                pairs.mkdir(exist_ok=True)
                for f in ['train.jsonl','validation.jsonl','manifest.json']:
                    (pairs / f).write_bytes(archive.read(f))
        """)
    if stage == 'eval':
        add('code', """
            with zipfile.ZipFile(upload('Загрузите архив основного обучения 11')) as archive:
                for f in ['metrics.json','adapter/adapter_config.json','adapter/adapter_model.safetensors']:
                    path = work / 'trained' / f
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(archive.read(f))
        """)
    add('code', f"""
        out = work / '{stage}'
        {command}
    """)
    add('code', f"""
        archive = shutil.make_archive(str(work / 'rk2_{stage}'), 'zip', out)
        files.download(archive)
    """)
    metadata = dict(accelerator='GPU', colab=dict(name=name, gpuType='T4'),
                    kernelspec=dict(name='python3', display_name='Python 3'))
    (NB / name).write_text(json.dumps(dict(cells=cells, metadata=metadata,
                                        nbformat=4, nbformat_minor=5), ensure_ascii=False, indent=1)+'\n')



def combined():
    """One Colab upload with pinned code and reviewed data, without attaching Drive."""
    template = json.loads((NB/'11_dpo_train.ipynb').read_text())
    name = 'RK2_T4.ipynb'
    template['metadata']['colab']['name'] = name
    cells = template['cells']
    setup = ''.join(cells[2]['source']).split("run('rk2','prepare'")[0]
    cells.clear()
    def add(kind,text):
        text = textwrap.dedent(text).strip()+'\n'
        row = dict(cell_type=kind,source=text.splitlines(keepends=True),metadata={},id=f'rk2-t4-{len(cells)}')
        if kind=='code':
            compile(text,name,'exec')
            row.update(outputs=[], execution_count=None)
        cells.append(row)
    add('markdown', """
    # Дом и квартира · РК2 · Qwen3-4B на T4

    В новом сеансе Colab выберите GPU T4 и «Выполнить все». Подключать Google Drive не нужно.
    Внутри 32 train и 7 validation пар из локальной генерации SFT. Исходная LoRA
    скачивается из GitHub Release и проверяется по SHA-256. Если GitHub недоступен,
    загрузите ZIP пилота SFT v3 при запросе.

    Сначала выполняются два технических шага. Затем DPO начинается заново от SFT
    с alpha=8 и rank=16. Первый ZIP содержит веса, настройки, график и логи.
    Скачайте и сохраните его. Затем формируются 16 ответов каждой модели и два слепых
    пакета для судьи. Оценки судьи поступают отдельно.

    Если обучение уже выполнено и нужно повторить только сравнение в новом сеансе,
    включите `EVALUATION_ONLY` в первой ячейке и загрузите rk2_t4_training.zip по запросу.
    """)
    add('code', """
    EVALUATION_ONLY = False  # @param {type:"boolean"}
    import os, subprocess, sys
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import shutil
    if not shutil.which('nvidia-smi'):
        raise RuntimeError('GPU недоступен. Проверьте выбор T4 и квоту Colab.')
    """)
    add('code', """
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'], text=True)
    print(gpu)
    assert 'T4' in gpu, 'Выберите GPU T4 в настройках среды выполнения.'
    # Each stage starts in a fresh Python subprocess so that the CUDA allocator is released.
    subprocess.run([sys.executable,'-m','pip','install','-q','transformers==5.22.1','peft==0.21.2',
                    'bitsandbytes==0.50.2','trl==1.17.1','accelerate==1.12.0','datasets==5.1.0',
                    'tokenizers==0.23.3','huggingface-hub==2.4.0','safetensors==0.8.0','matplotlib','jsonschema'],check=True)
    """)
    add('markdown','## 1. Проверка адаптера и данных')
    weights = json.loads((ROOT/'results/weights/adapter_bundle_manifest.json').read_text())
    pairs = base64.b64encode((ROOT/'results/dpo_v1/pairs/pairs.zip').read_bytes()).decode()
    add('code', setup + textwrap.dedent("""
        import io, urllib.request, hashlib
        adapter = work / 'sft.zip'
        try:
            urllib.request.urlretrieve('WEIGHT_URL',adapter)
            if hashlib.sha256(adapter.read_bytes()).hexdigest() != 'WEIGHT_SHA':
                raise ValueError('Не совпал SHA-256 ZIP')
        except (OSError, ValueError) as exc:
            print('Не удалось загрузить релиз:',exc)
            adapter = upload('Загрузите ZIP адаптера SFT v3')
        run('rk2','prepare','--archive',adapter)
        pairs = work / 'pairs'
        pairs.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode('PAIRS_DATA'))) as z:
            for item in ['train.jsonl','validation.jsonl','manifest.json','audit.jsonl']:
                (pairs/item).write_bytes(z.read(item))
        manifest = json.loads((pairs/'manifest.json').read_text())
        assert manifest['counts']=={'train':32,'validation':7}
        for split, expected in manifest['sha256'].items():
            assert hashlib.sha256((pairs/(split+'.jsonl')).read_bytes()).hexdigest()==expected
        print('Пары проверены', manifest['counts'], 'Рабочая папка', work)
        trained = work/'trained'
        if EVALUATION_ONLY:
            with zipfile.ZipFile(upload('Загрузите rk2_t4_training.zip с T4')) as source:
                for item in ['metrics.json','adapter/adapter_config.json','adapter/adapter_model.safetensors']:
                    dest = trained/item
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_bytes(source.read(item))
            meta = json.loads((trained/'metrics.json').read_text())
            assert meta['pairs']['sha256']==manifest['sha256'] and meta['device']=='cuda'
            assert meta['steps']==8 and meta['reference_unchanged'] and meta['reload_equal']
    """).replace('WEIGHT_URL', weights['download_url']).replace('WEIGHT_SHA',weights['archive_sha256']).replace('PAIRS_DATA',pairs))
    add('markdown','## 2. Два шага и проверка замороженной reference')
    add('code',"""
        if not EVALUATION_ONLY:
            if not (work/'smoke/metrics.json').exists():
                run('rk2_train','smoke','--device','cuda','--pairs',pairs,'--out',work/'smoke')
            smoke = json.loads((work/'smoke/metrics.json').read_text())
            assert smoke['steps']==smoke['optimizer_updates']==2 and smoke['reference_unchanged'] and smoke['reload_equal']
            assert smoke['changed_lora_tensors'] > 0
            print('Пробный запуск пройден. Начальный loss', smoke['initial_loss'],
                  'Изменено тензоров LoRA',smoke['changed_lora_tensors'])
    """)
    add('markdown','## 3. Основной запуск с исходной SFT и скачивание весов')
    add('code',"""
        if not EVALUATION_ONLY:
            assert smoke['max_reference_delta'] < 1e-4
            try:
                if not (trained/'metrics.json').exists():
                    run('rk2_train','train','--device','cuda','--pairs',pairs,'--out',trained)
            finally:
                if (trained/'metrics.json').exists():
                    meta = json.loads((trained/'metrics.json').read_text())
                    assert meta['steps']==meta['optimizer_updates']==8 and meta['reference_unchanged'] and meta['reload_equal']
                    assert meta['changed_lora_tensors'] > 0
                    assert hashlib.sha256((trained/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()==meta['weights_sha256']
                    for name in ['metrics.json','history.jsonl','fp16_steps.json']:
                        shutil.copyfile(work/'smoke'/name, trained/('smoke_'+name))
                    try:
                        run('rk2_report','--train',trained)
                    finally:
                        training_zip = work/'rk2_t4_training.zip'
                        with zipfile.ZipFile(training_zip,'w',zipfile.ZIP_DEFLATED) as archive:
                            for f in trained.rglob('*'):
                                if f.is_file() and f.suffix != '.zip':
                                    archive.write(f, f.relative_to(trained))
                        print('Сохраните архив с весами',training_zip)
                        files.download(str(training_zip))
            from IPython.display import Image, display
            display(Image(filename=str(trained/'training.png')))
        if meta.get('validation_complete'):
            print('Validation loss до и после',meta['validation_before']['eval_loss'],meta['validation_after']['eval_loss'])
        else:
            print('Веса сохранены, итоговая валидация не подтверждена.')
    """)
    add('markdown','## 4. Сравнение SFT и DPO на 16 вопросах без подсказок')
    add('code',"""
        evaluation = work/'evaluation'
        run('rk2_eval','--device','cuda','--run',trained,'--out',evaluation)
        run('rk2_report','--evaluation',evaluation)
        evaluation_zip = shutil.make_archive(str(work/'rk2_t4_evaluation'),'zip',evaluation)
        print('Сохраните ответы и пакеты судье',evaluation_zip)
        files.download(evaluation_zip)
    """)
    add('markdown',"""
    Сохраните оба ZIP. В архиве оценки файл pairwise_for_judge.zip содержит пары
    в двух порядках, absolute/for_judge.zip содержит отдельные ответы по рубрике РК1.
    Карту order_map.jsonl оставьте у себя. При обрыве генерации повторите ячейку 4
    в той же сессии. Если автоматическое скачивание заблокировано, скачайте архивы
    через панель «Файлы» по напечатанным путям до выключения среды выполнения.
    """)
    (NB/name).write_text(json.dumps(template, ensure_ascii=False, indent=1)+'\n')

if __name__ == '__main__':
    build('expand','09b_dpo_expand.ipynb','09b · Расширение сбора',
          'Оставшиеся 24 вопроса train и validation. В конце скачайте ZIP с 48 ответами и пакетом судье.',
          "run('rk2','collect','--expand','--device','cuda','--out',out)")
    for stage, number in [('smoke',10), ('train',11)]:
        build(stage,f'{number}_dpo_{stage}.ipynb',f'{number} · DPO {stage}',
              'Потребуются архив SFT v3 и pairs.zip с проверенными парами. ' +
              ('Два шага для проверки реализации.' if stage=='smoke' else 'Начните заново с SFT после проверки smoke.'),
              f"run('rk2_train','{stage}','--device','cuda','--pairs',pairs,'--out',out)")
    build('eval','12_dpo_evaluation.ipynb','12 · Сравнение SFT и DPO',
          'Загрузите архив SFT v3 и результат 11. Открывайте тест только после выбора модели.',
          "run('rk2_eval','--device','cuda','--run',work/'trained','--out',out)")
    combined()
