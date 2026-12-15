"""Apple Silicon inference with the original unquantized BF16 tensors and PEFT LoRA."""
import time
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.utils import load_model
from transformers import AutoTokenizer
from script.rk2 import check, load, digest, sample_seed, messages, write_jsonl


def model_and_tokenizer(args, p, checkpoint):
    info = load(args.model / 'source_hashes.json')
    check(info['id'] == p['base_model'] and info['sha'] == p['base_revision'], 'Wrong revision')
    for item in info['siblings']:
        if item['rfilename'].endswith('.safetensors'):
            check(digest(args.model / item['rfilename']) == item['lfs']['sha256'], 'Base hash mismatch')
    folder = checkpoint or args.sft
    cfg = load(folder / 'adapter_config.json')
    check(cfg['lora_alpha'] == 8 and cfg['r'] == 16 and not cfg['use_rslora'], 'Unexpected LoRA')
    if not checkpoint:
        check(digest(folder / 'adapter_model.safetensors') == p['sft_adapter_sha256'], 'Wrong SFT')
    model, _ = load_model(args.model, lazy=True)
    weights = dict(tree_flatten(model.parameters()))
    adapter = mx.load(str(folder / 'adapter_model.safetensors'))
    check(len(adapter) == 504, 'Wrong LoRA tensor count')
    mx.set_cache_limit(512 * 1024**2)
    merged = []
    for key, a in adapter.items():
        if not key.endswith('.lora_A.weight'):
            continue
        b = adapter[key.replace('lora_A', 'lora_B')]
        name = key.removeprefix('base_model.model.').replace('.lora_A.', '.')
        w = weights[name]
        value = (w.astype(mx.float32) + 0.5 * (b @ a)).astype(w.dtype)
        mx.eval(value)
        merged.append((name, value))
    check(len(merged) == 252, 'Missing projections')
    model.load_weights(merged, strict=False)
    model.eval()
    mx.eval(model.parameters())
    print('MLX BF16: loaded 252 LoRA projections', flush=True)
    return model, AutoTokenizer.from_pretrained(args.model, local_files_only=True)


def sampler(seed, cfg):
    key = mx.random.key(seed)
    def draw(logprobs):
        nonlocal key
        key, step = mx.random.split(key)
        k = cfg['top_k']
        indices = mx.argpartition(-logprobs, kth=k-1, axis=-1)[:, :k]
        logits = mx.take_along_axis(logprobs, indices, axis=-1).astype(mx.float32) / cfg['temperature']
        order = mx.argsort(-logits, axis=-1)
        logits = mx.take_along_axis(logits, order, axis=-1)
        probs = mx.softmax(logits, axis=-1)
        masked = mx.where(mx.cumsum(probs, axis=-1) - probs < cfg['top_p'], logits, -mx.inf)
        pick = mx.random.categorical(masked, key=step)[:, None]
        return mx.take_along_axis(indices, mx.take_along_axis(order, pick, axis=-1), axis=-1)[:,0]
    return draw


def run(args, p, pending, system, rows, path, checkpoint):
    model, tok = model_and_tokenizer(args, p, checkpoint)
    cfg = p['generation']
    for start in range(len(rows), len(pending), args.batch_size):
        batch = pending[start:start+args.batch_size]
        seeds = [sample_seed(p['seed_base'], q['id'], 0) for q, _, _ in batch]
        prompts = [tok.apply_chat_template(messages(system, q['question']+extra),
                   add_generation_prompt=True, return_dict=False) for q,_,extra in batch]
        gen = BatchGenerator(model, max_tokens=cfg['max_new_tokens'], stop_tokens=[[i] for i in p['eos_ids']],
                             prefill_batch_size=4, completion_batch_size=args.batch_size)
        uids = gen.insert(prompts, samplers=[sampler(s, cfg) for s in seeds])
        tokens = {i:[] for i in uids}
        started = time.perf_counter()
        while responses := gen.next_generated():
            for r in responses:
                tokens[r.uid].append(r.token)
                if r.finish_reason:
                    print(start, r.uid, r.finish_reason, len(tokens[r.uid]), flush=True)
        gen.close()
        for uid, (q,kind,_), seed, prompt in zip(uids,batch,seeds,prompts):
            ids = tokens[uid]
            rows.append(dict(question_id=q['id'], kind=kind, seed=seed, input_token_ids=prompt,
                             generated_token_ids=ids, generated_tokens=len(ids), sample_index=0,
                             finish_reason='eos' if ids[-1] in p['eos_ids'] else 'length',
                             answer=tok.decode(ids, skip_special_tokens=True),
                             batch_start=start, batch_seconds=round(time.perf_counter()-started, 3)))
        write_jsonl(path, rows)
    return rows
