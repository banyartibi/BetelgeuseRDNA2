#!/usr/bin/env python3
"""Run one opt-in Nano research profile locally. Run native before forced candidates."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

from n08_bench import PROMPTS, measure
from n09_audit import compare

PROMPTS.update(
    calc='A train covers 84 km in 70 minutes. Give its speed in km/h. Answer with just the number.',
    fix='Give only Python code for a function twice(x) returning double x.',
    fiction='Continue in two sentences: The glass forest began to sing.',
    tool='Return only JSON with a city and its timezone for Tokyo.',
)
AUDIT = ['fib:48', 'fix:128', 'calc:96', 'fiction:48', 'tool:48']
POOL = dict(native=3200, bf=4352, exact=4352, projections=5504, plain=6592, pulsar=6592, late=5696, head=4480)


def run(args):
    os.umask(0o077)
    root = args.directory.resolve()
    root.mkdir(exist_ok=True, parents=True)
    forced = not args.workloads
    prefix = root / args.profile
    if not forced:
        prefix = root / (args.profile + '-live')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_NEMO_', 'N09_', 'LLAMA_MOE_CACHE_TRACE'))}
    env.update(BEL_NEMO_SINGLE_PASS='1', BEL_NEMO_SHADOW='1', BEL_NEMO_PRESSURE='2', BEL_NEMO_EARLY_ROUTE='1',
               BEL_NEMO_VICTIM_MIB=str(args.host), BEL_NEMO_PROFILE=str(prefix) + '.json')
    flags = []
    if args.profile != 'native':
        env.update(BEL_NEMO_BF16_WINDOW='1', BEL_NEMO_BF16_GEMV='1')
        env['BEL_NEMO_BF16_DENSE'] = '1'
        if args.profile != 'bf':
            env['BEL_NEMO_BF16_EXACT'] = '1'
    if args.profile == 'projections':
        env['BEL_NEMO_BF16_PROJECTIONS'] = '1'
        flags = ['-ot', '^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU']
    if args.profile in ('plain', 'pulsar', 'head', 'late'):
        env['BEL_NEMO_INT8'] = args.profile if args.profile in ('head', 'late') else 'full'
        env['BEL_NEMO_I8_PULSAR'] = str(int(args.profile != 'plain'))
        env['BEL_NEMO_I8_DP4A'] = str(int(args.dp4a))
        env['BEL_NEMO_I8_ROW'] = str(int(args.channel))
        if args.profile == 'late':
            flags = ['-ot', '^blk[.][23][0-9][.]attn_(q|k|v|gate|output)[.]weight$=CPU']
        elif args.profile != 'head':
            flags = ['-ot', '^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU']
    if forced:
        hook = root / 'hook.so'
        if not hook.is_file():
            raise FileNotFoundError('Build the logits hook in the audit directory first')
        env.update(LD_PRELOAD=str(hook), N09_LOGITS=str(prefix) + '.f32', BEL_NEMO_TRACE=str(prefix) + '.nct1', BEL_NEMO_TRACE_SCORES='1')
        if args.state:
            state = root / 'state.so'
            if not state.is_file():
                raise FileNotFoundError('Build the state hook in the audit directory first')
            env.update(LD_PRELOAD=f'{hook}:{state}', N09_STATE=str(prefix) + '.state')
        if args.profile != 'native':
            teacher = np.memmap(root / 'native.f32', '<f4', 'r').reshape(-1, 262144)
            teacher.argmax(1).astype('<i4').tofile(root / 'tokens')
            env['N09_TEACHER'] = str(root / 'tokens')
            del teacher
    else:
        env['LLAMA_MOE_CACHE_TRACE'] = str(prefix) + '.mct'
    cmd = [args.server, '-m', args.model, '-ngl', '99', '--cpu-moe', *flags, '--moe-cache-mib', str(args.gpu or POOL[args.profile]),
           '-c', '4096', '-b', '32', '-ub', '32', '-np', '1', '-t', '6', '--no-webui', '--no-warmup', '--port', str(args.port), '-lv', '4']
    with prefix.with_suffix('.log').open('x') as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        args.pid = server.pid
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError('Server exited during startup')
                try:
                    if requests.get(f'http://127.0.0.1:{args.port}/health', timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('Server not ready')
            if 'BEL_NEMO_INT8' in env and 'N09 allocated=' not in prefix.with_suffix('.log').read_text():
                raise RuntimeError('No experimental INT8 support in this build')
            for workload in args.workloads or AUDIT:
                print(json.dumps(measure(args, workload)), flush=True)
        finally:
            server.send_signal(signal.SIGTERM)
            server.wait(timeout=30)
    if forced:
        compare(root / 'native', prefix, [w.split(':')[0] for w in AUDIT])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('profile', choices=POOL)
    p.add_argument('workloads', nargs='*', help='Use ordinary inference instead of the audit, e.g. fib:2048')
    p.add_argument('--server', default='build-nemo/bin/bel-server')
    p.add_argument('--model', default=str(Path.home() / 'Models/NemoChonk-Nano-95B-A7B.gguf'))
    p.add_argument('--host', type=int, default=10240)
    p.add_argument('--gpu', type=int)
    p.add_argument('--port', type=int, default=18305)
    p.add_argument('--device', default='nvme0n1')
    p.add_argument('--state', action='store_true', help='Also hash graph outputs in forced mode')
    p.add_argument('--channel', action='store_true')
    p.add_argument('--dp4a', action='store_true')
    args = p.parse_args()
    if args.state and args.workloads:
        p.error('Use --state only in forced mode')
    run(args)
