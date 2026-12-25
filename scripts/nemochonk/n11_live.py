#!/usr/bin/env python3
"""Single-slot NNS1 benchmark. Keep all traces and logits local."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

from n08_bench import counters
from n10c_live_ab import EXPERT_BYTES, WORKLOADS_HELD, wait_health

TOPICS = {
    'history': 'Write an accessible museum guide to the history of printing, from early woodblock techniques in East Asia to movable type in Europe. Explain the materials, labor and economics in detail, with examples.',
    'algorithm': 'Write a complete Python implementation of a least recently used cache using a dictionary and a doubly linked list. Explain each invariant and test insertion, updates and eviction. Include the code in your answer.',
    'design': 'Design an experiment for a school class to study how shade and surface color affect temperatures in a courtyard. Describe the setup, controls, data recording and possible confounding factors in detail.',
    'editor': 'Draft a practical guide for a community theater director preparing a first production in a converted warehouse. Cover rehearsal plans, acoustics, scenery, audience access and coordination with volunteers.',
    'science': 'Explain to a curious teenager how a geologist can reconstruct the history of a mountain range using fossils, tilted sedimentary beds and radiometric dates. Include a concrete example, uncertainties and limitations.',
    'software': 'Implement a streaming CSV join in Python for two very large sorted input files. Support duplicate keys. Explain the invariant, demonstrate a small test and discuss the memory bound.',
    'writing': 'Write the opening scene of a realistic novel about a small town radio station during an unexpected power cut. Use precise sensory details and dialogue between the night presenter and an anxious caller.',
    'planning': 'A city library is moving to a temporary building for six months. Develop a phased plan for a small team that maintains accessible services, coordinates volunteers and measures demand. Give practical examples.',
}


def measure(pid, port, name, count, prompt):
    body = dict(prompt=prompt, n_predict=count, stream=True, return_tokens=True,
                cache_prompt=False, temperature=0, seed=42, ignore_eos=True)
    start = counters(pid, 'nvme0n1')[0]
    tokens, stamps = [], []
    timing = {}
    with requests.post(f'http://127.0.0.1:{port}/completion', json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data: {'):
                continue
            event = json.loads(line[6:])
            if event.get('tokens'):
                if not tokens:
                    first, proc_first = counters(pid, 'nvme0n1')
                stamps.append(time.perf_counter())
                tokens.extend(event['tokens'])
            if event.get('stop'):
                timing = event['timings']
    end, proc_end = counters(pid, 'nvme0n1')
    if len(tokens) != count or timing['predicted_n'] != count or len(stamps) != count:
        raise RuntimeError(f'Incomplete or batched stream: {len(tokens)} tokens, {len(stamps)} events')
    steps = count - 1
    return dict(name=name, steps=steps, prompt=timing['prompt_n'], tps=steps / (stamps[-1] - stamps[0]),
                server_tps=timing['predicted_per_second'], median=1 / np.median(np.diff(stamps)),
                p10=1 / np.percentile(np.diff(stamps), 90), prefill_mb=(first - start) / 1e6,
                physical=(end - first) / steps / 1e6, process=(proc_end - proc_first) / steps / 1e6,
                repeated_4grams=steps - 2 - len(set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))), distinct=len(set(tokens)),
                digest=hashlib.sha256(np.asarray(tokens, '<i4').tobytes()).hexdigest())


def account(profile, results):
    rows, summary = profile['lookups'], profile['summary']
    if not summary['direct_io'] or summary['uring_bytes'] != sum(r['read_b'] for r in rows) + summary['pf_bytes']:
        raise ValueError('Incomplete direct I/O accounting')
    wait = [r['wait_before_us'] for r in rows] + [summary['exposed_wait_ms'] * 1000]
    pf = [0] + [r['pf_total_b'] for r in rows]
    # Initial two-token graph probe belongs to startup. Use actual prompt lengths for one-row tails.
    pos = 28
    if len(rows) % 28 or any(r['nt'] != 2 for r in rows[:pos]):
        raise ValueError('Unexpected initialization')
    for result in results:
        n = result['steps']
        pp = pos
        remaining = result['prompt']
        while remaining > 0:
            remaining -= rows[pos]['nt']
            pos += 28
        end = pos + 28 * n
        de = rows[pos:end]
        if remaining or len(de) != 28 * n or any(r['nt'] != 1 for r in de):
            raise ValueError('Inconsistent prompt or decode profile')
        result.update(prefill_demand_mb=sum(r['read_b'] for r in rows[pp:pos]) / 1e6,
                      demand=sum(r['read_b'] for r in de) / n / 1e6, pf=(pf[end] - pf[pos]) / n / 1e6,
                      h2d=sum(r['h2d_b'] for r in de) / n / 1e6,
                      d2h=sum(r['saves'] for r in de) * EXPERT_BYTES / n / 1e6,
                      wait_ms=(wait[end] - wait[pos]) / n / 1000,
                      gpu=de[-1]['gpu_used'], host=de[-1]['host_used'], duplicates=de[-1]['duplicates'])
        pos = end
    if pos != len(rows):
        raise ValueError('Unattributed lookups')


def run(args, directory, workloads):
    directory.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_NEMO_', 'N09_', 'LLAMA_MOE_CACHE_TRACE'))}
    env.update(BEL_NEMO_SINGLE_PASS='1', BEL_NEMO_VICTIM_MIB=str(args.victim_mib), BEL_NEMO_NO_SHADOW='1',
               BEL_NEMO_EARLY_ROUTE='1', BEL_NEMO_BF16_GEMV='1', BEL_NEMO_BF16_WINDOW='1',
               BEL_NEMO_BF16_DENSE='1', BEL_NEMO_BF16_EXACT='1', BEL_NEMO_BF16_PROJECTIONS='1',
               BEL_NEMO_PROFILE=str(directory / 'profile.json'), LLAMA_MOE_CACHE_TRACE=str(directory / 'routes.mct'),
               BEL_NEMO_NSS=str(Path.home() / 'bench/n10c/nemochonk_experts.nss'))
    if args.reuse:
        env['BEL_NEMO_REUSE'] = str(args.reuse.resolve())
    if args.hook:
        env.update(LD_PRELOAD=str(args.hook.resolve()), N09_LOGITS=str(directory / 'logits.f32'))
    if args.activity:
        env['LD_PRELOAD'] = ':'.join(filter(None, [env.get('LD_PRELOAD'), str(args.activity.resolve())]))
        env['N11_ACTIVITY'] = str(directory / 'activity.txt')
    if args.cupti:
        env.update(CUDA_INJECTION64_PATH=str(args.cupti.resolve()), INK2_CUPTI_TRACE=str(directory / 'gpu.tsv'))
    cmd = [args.server, '-m', str(Path.home() / 'Models/NemoChonk-Nano-95B-A7B.gguf'), '-ngl', '99', '--cpu-moe',
           '-ot', '^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU', '--moe-cache-mib', '5504',
           '-c', '4096', '-b', '32', '-ub', '32', '-np', '1', '-t', '6', '--no-webui', '--no-warmup',
           '--port', str(args.port), '-lv', '4']
    with (directory / 'server.log').open('x') as log:
        start = counters(os.getpid(), 'nvme0n1')[0]
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(args.port, proc)
            startup = (counters(proc.pid, 'nvme0n1')[0] - start) / 1e6
            seconds = time.perf_counter() - t0
            results = [measure(proc.pid, args.port, *w) for w in workloads]
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(f'Server failed with {proc.returncode}')
    if args.hook and (directory / 'logits.f32').stat().st_size != sum(n for _, n, _ in workloads) * 1048576:
        raise ValueError('Incomplete logit capture')
    account(json.loads((directory / 'profile.json').read_text()), results)
    report = dict(startup_mb=startup, startup_s=seconds, runs=results)
    # Publish the result only after the profile, trace and optional audit files are durable.
    for path in directory.iterdir():
        if path.is_file():
            with path.open('rb') as f:
                os.fsync(f.fileno())
    temp = directory / 'results.tmp'
    with temp.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.rename(directory / 'results.json')
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(directory.name, json.dumps(report), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    ap.add_argument('--port', type=int, default=18331)
    ap.add_argument('--server', default='build-nemo/bin/bel-server')
    ap.add_argument('--reuse', type=Path)
    ap.add_argument('--hook', type=Path)
    ap.add_argument('--cupti', type=Path)
    ap.add_argument('--activity', type=Path)
    ap.add_argument('--victim-mib', type=int, default=12800)
    ap.add_argument('--tokens', type=int, default=256)
    ap.add_argument('--sessions', nargs='+', default=['held'], help='One process per argument. Join topics with commas.')
    args = ap.parse_args()
    if args.tokens < 4:
        ap.error('Use at least four generated tokens')
    os.umask(0o077)
    for session in args.sessions:
        workloads = WORKLOADS_HELD if session == 'held' else [(s, args.tokens, TOPICS[s]) for s in session.split(',')]
        run(args, args.directory.resolve() / session, workloads)


if __name__ == '__main__':
    main()
