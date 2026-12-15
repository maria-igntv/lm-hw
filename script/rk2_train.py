"""Train only the policy LoRA, starting with an identical copy as TRL's frozen reference."""
import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.rk2 import (MODEL, RESULT, check, digest, environment, inputs, load, load_model,
                        messages, read_jsonl, save, write_jsonl)


def historical_fixture():
    """One unambiguous math example for a code test, isolated from RK2 data."""
    directory = RESULT.parent / 'adapter_strength_v1'
    qid = 'dev3_15'
    rows = {r['adapter_multiplier']: r for r in read_jsonl(next(directory.glob('adapter*/answers.jsonl')))
            if r['question_id'] == qid}
    for judge in ('qwen', 'gemma'):
        scores = {r['adapter_multiplier']: r['semantic_state']
                  for r in read_jsonl(directory / 'judges' / f'{judge}_all_scales.jsonl')
                  if r['question_id'] == qid}
        check(scores[0.25] == 'pass' and scores[1.0] == 'fail', 'Expected judge agreement')
    return [dict(prompt=messages(inputs()[1], rows[0.25]['question']),
                 chosen=[dict(role='assistant', content=rows[0.25]['answer'])],
                 rejected=[dict(role='assistant', content=rows[1.0]['answer'])])]


def tiny_model(path):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    from peft import get_peft_model, LoraConfig
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=48,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, tie_word_embeddings=True, use_cache=False)
    model = get_peft_model(Qwen3ForCausalLM(config),
        LoraConfig(r=16, lora_alpha=8, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM',
                   init_lora_weights=False))
    return model, tokenizer


def inspect_tokens(tok, dataset, rows):
    check(len(dataset) == len(rows), 'Dropped example')
    for row, example in zip(rows, dataset):
        prefix = tok.apply_chat_template(row['prompt'], add_generation_prompt=True, return_dict=False)
        check(prefix == example['prompt_ids'], 'Chat prefix mismatch')
        for side in ('chosen', 'rejected'):
            full = tok.apply_chat_template(row['prompt'] + row[side], return_dict=False)
            completion = example[side + '_ids']
            check(full == prefix + completion and tok.eos_token_id in completion, 'Invalid completion')
            check(len(full) <= 1152, 'Would truncate a completion')


def set_fp16_scale(scaler, scale=16.0):
    """Keep Accelerate's scaler and its backoff policy, change only the initial loss scale."""
    check(scaler is not None and scaler.is_enabled(), 'Expected an active FP16 GradScaler')
    previous = scaler.get_scale()
    scaler.load_state_dict(dict(scaler.state_dict(), scale=scale))
    check(scaler.get_scale() == scale, 'Failed to configure FP16 loss scaling')
    print('FP16 scale', previous, '->', scale, flush=True)


def record_update(accelerator, updates, out):
    scale = accelerator.scaler.get_scale()
    skipped = accelerator.optimizer_step_was_skipped
    step = len(updates) + 1
    updates.append(dict(step=step, scale_after=scale, skipped=skipped))
    save(out / 'fp16_steps.json', updates)
    print('Optimizer step', step, 'skipped', skipped, 'FP16 scale', scale, flush=True)
    check(not skipped, f'FP16 optimizer step {step} skipped due to non-finite gradients. '
          f'Loss scale after backoff: {scale}. No checkpoint accepted.')


def train(args, temp):
    if args.device == 'cuda':
        from importlib.metadata import version
        print('Python', sys.version.split()[0], {k: version(k) for k in (
            'torch', 'transformers', 'accelerate', 'peft', 'bitsandbytes', 'datasets', 'trl')}, flush=True)
    import torch
    import trl
    from datasets import Dataset
    from transformers import set_seed, TrainerCallback
    from trl import DPOConfig, DPOTrainer
    check(trl.__version__ == '1.17.1', 'Use the verified TRL version 1.17.1')
    if args.device == 'cuda':
        check(torch.cuda.is_available(), 'CUDA unavailable in the training subprocess')
        print('CUDA', torch.version.cuda, torch.cuda.get_device_name(), 'GPU', torch.cuda.current_device(),
              'free GiB', round(torch.cuda.mem_get_info()[0] / 2**30, 2), flush=True)
    set_seed(20261205)
    test = args.mode == 'cpu-test'
    smoke = args.mode != 'train'
    out = args.out
    check(not (out / 'metrics.json').exists(), 'Choose a new directory for another experiment')
    out.mkdir(parents=True, exist_ok=True)
    if test:
        train_rows, valid = historical_fixture(), []
        model, tok = tiny_model(args.model)
    else:
        manifest = load(args.pairs / 'manifest.json')
        for key in ('train', 'validation'):
            check(manifest['sha256'][key] == digest(args.pairs / (key + '.jsonl')), 'Data hash mismatch')
        train_rows = read_jsonl(args.pairs / 'train.jsonl')
        valid = read_jsonl(args.pairs / 'validation.jsonl')
        check(train_rows and (smoke or valid), 'Need accepted train and validation pairs for training')
        if smoke:
            train_rows, valid = train_rows[:4], []
        print('Loading SFT for', args.mode, len(train_rows), 'pairs', flush=True)
        model, tok = load_model(args, inputs()[0], train=True)
        print('SFT loaded. Device map', getattr(model, 'hf_device_map', None), flush=True)
    cfg = DPOConfig(output_dir=str(temp), report_to='none', seed=20261205,
        use_cpu=test, fp16=args.device == 'cuda', bf16=False, learning_rate=args.lr,
        beta=args.beta, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if smoke else 4, max_steps=2 if smoke else -1,
        num_train_epochs=1, gradient_checkpointing=not test,
        gradient_checkpointing_kwargs={'use_reentrant': False}, max_length=1152,
        logging_steps=1, save_strategy='no', eval_strategy='no', disable_tqdm=True,
        dataloader_pin_memory=args.device == 'cuda', optim='adamw_torch',
        lr_scheduler_type='constant', weight_decay=0, max_grad_norm=1)
    trainer = DPOTrainer(model=model, args=cfg, processing_class=tok,
        train_dataset=Dataset.from_list(train_rows), eval_dataset=Dataset.from_list(valid) if valid else None)
    if args.device == 'cuda':
        # TRL may cast active adapters to BF16 on 4-bit bases. T4 uses FP16 compute and FP32 LoRA.
        for name, param in model.named_parameters():
            if '.default.' in name or '.ref.' in name:
                param.data = param.data.float()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if '.default.' in name:
                    param.copy_(model.get_parameter(name.replace('.default.', '.ref.')))
    inspect_tokens(tok, trainer.train_dataset, train_rows)
    if valid:
        inspect_tokens(tok, trainer.eval_dataset, valid)
    params = dict(model.named_parameters())
    policy = [name for name in params if '.default.' in name]
    def snapshot(adapter):
        return [model.get_parameter(k.replace('.default.', '.' + adapter + '.')).detach().cpu().clone() for k in policy]
    def check_frozen():
        check(policy and all(v.requires_grad == (name in policy) for name, v in params.items()),
              'Expected only policy LoRA to be trainable')
        check(all(torch.equal(x, y) for x, y in zip(before, snapshot('ref'))), 'Reference changed')
    before = snapshot('default')
    check_frozen()
    batch = trainer.data_collator([trainer.train_dataset[0]])
    batch = {k: v.to(trainer.accelerator.device) for k, v in batch.items()}
    masks = batch['completion_mask']
    for i, side in enumerate(['chosen', 'rejected']):
        check(batch['input_ids'][i][masks[i].bool()].tolist() == trainer.train_dataset[0][side + '_ids'],
              'Completion mask mismatch')
    model.eval()
    with torch.no_grad(), trainer.accelerator.autocast():
        values = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
            labels=batch['input_ids'].masked_fill(masks == 0, -100), use_cache=False,
            fused_lm_head=True).log_probs[:, -(masks.shape[1]-1):].sum(1)
        reference = torch.cat(trainer.compute_ref_log_probs(model, batch))
        diff = (values - reference).abs().max().item()
        initial_loss = trainer.compute_loss(model, batch).item()
    trainer._metrics['eval'].clear()
    print('Initial loss', initial_loss, 'max reference delta', diff, flush=True)
    check(diff < 1e-4 and abs(initial_loss - math.log(2)) < 1e-4, 'Policy and reference are not equal')
    check_frozen()
    pre_eval = trainer.evaluate() if valid else None
    if valid:
        save(out / 'validation_before.json', pre_eval)
    updates = []
    if args.device == 'cuda':
        # RK2_SCALE: the default 65536 may overflow throughout a two-step pilot.
        set_fp16_scale(trainer.accelerator.scaler)
        initial_scale = trainer.accelerator.scaler.get_scale()

        class StepCheck(TrainerCallback):
            def on_optimizer_step(self, args, state, control, **kwargs):
                record_update(trainer.accelerator, updates, out)

        trainer.add_callback(StepCheck())
    started = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - started
    if args.device == 'cuda':
        check(len(updates) == trainer.state.global_step, 'Missing optimizer step diagnostics')
    check_frozen()
    after = snapshot('default')
    check(all(torch.isfinite(x).all() for x in after), 'Non-finite policy LoRA weights')
    changed = sum(not torch.equal(x, y) for x, y in zip(before, after))
    check(changed > 0, 'No policy LoRA weights changed')
    print('Updated LoRA tensors', changed, 'of', len(after), flush=True)
    logs = trainer.state.log_history
    check(any(r.get('grad_norm', 0) > 0 for r in logs)
          and all(math.isfinite(v) for r in logs for v in r.values() if isinstance(v, float)), 'Bad gradient/log')
    path = (Path(temp) if test else out) / 'adapter'
    model.save_pretrained(path, selected_adapters=['default'], save_embedding_layers=False)
    model.load_adapter(str(path), adapter_name='reload', is_trainable=False)
    check(all(torch.equal(x, y) for x, y in zip(after, snapshot('reload'))), 'Adapter reload differs')
    summary = dict(mode=args.mode, trl=trl.__version__, **environment(args),
                   model='tiny random Qwen3, dev3_15 fixture only' if test else inputs()[0]['base_model'],
                   train=len(train_rows), validation=len(valid), steps=trainer.state.global_step,
                   lr=args.lr, beta=args.beta, accumulation=cfg.gradient_accumulation_steps,
                   initial_loss=initial_loss, initial_logps=values.tolist(), max_reference_delta=diff,
                   reference_unchanged=True, reload_equal=True, train_seconds=elapsed,
                   weights_sha256=None if test else digest(path / 'adapter_model.safetensors'),
                   peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if args.device == 'cuda' else None)
    if not test:
        summary['pairs'] = manifest
    summary['changed_lora_tensors'] = changed
    if args.device == 'cuda':
        summary.update(fp16_initial_scale=initial_scale, optimizer_updates=len(updates))
    if valid:
        summary.update(validation_before=pre_eval, validation_complete=False)
    write_jsonl(out / 'history.jsonl', logs)
    save(out / 'metrics.json', summary)
    if valid:
        # Preserve the trained LoRA even if the runtime runs out of memory during evaluation.
        print('Adapter saved and verified before validation:', path, flush=True)
        check(model.active_adapter in ('default', ['default']), 'Changed policy after reload')
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        post_eval = trainer.evaluate()
        check_frozen()
        check(all(math.isfinite(v) for v in post_eval.values() if isinstance(v, float)),
              'Invalid validation metrics')
        summary.update(validation_after=post_eval, validation_complete=True)
        write_jsonl(out / 'history.jsonl', trainer.state.log_history)
        save(out / 'metrics.json', summary)
    print(summary)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cpu-test', 'smoke', 'train'])
    ap.add_argument('--model', type=Path, default=MODEL)
    ap.add_argument('--sft', type=Path, default=MODEL.parent / 'rk2-sft')
    ap.add_argument('--pairs', type=Path, default=RESULT / 'pairs')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', choices=['mps', 'cuda'], default='mps')
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--beta', type=float, default=0.1)
    args = ap.parse_args()
    if args.mode == 'cpu-test':
        args.device = 'cpu'
    with tempfile.TemporaryDirectory() as temp:
        train(args, temp)
