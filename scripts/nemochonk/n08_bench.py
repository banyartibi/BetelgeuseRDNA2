#!/usr/bin/env python3
"""Measure one local Nano server. Print aggregate measurements, never responses."""

import argparse
import json
import time
from pathlib import Path

import requests


PROMPTS = {
    'fib': 'Write a complete Rust program that generates the first 50 Fibonacci numbers using an iterative algorithm. Handle integer overflow correctly, explain the time and space complexity, and include unit tests for edge cases.',
    'prose': 'Write a vivid 800 word short story about a librarian called Iris who investigates a mysterious clock on a cargo ship in winter.',
    'agent': 'Plan a detailed migration of a library inventory system from CSV to SQLite. Include a JSON tool call for each step, along with rollback plans, tests, and failure scenarios.',
    'math': 'Prove there are infinitely many prime numbers congruent to 3 mod 4. Explain each step to a first year student.',
    'code': 'Write a Python function to reverse words in a string. Give code only.',
}


def counters(pid, device):
    sectors = int((Path('/sys/class/block') / device / 'stat').read_text().split()[2])
    fields = dict(line.split(': ') for line in Path(f'/proc/{pid}/io').read_text().splitlines())
    return sectors * 512, int(fields['read_bytes'])


def measure(args, workload):
    name, count = workload.split(':')
    body = dict(messages=[dict(role='user', content=PROMPTS[name])], reasoning_effort='low',
                cache_prompt=False, temperature=0, n_predict=int(count), stream=True)
    start_io = counters(args.pid, args.device)
    start = time.perf_counter()
    times = []
    chars = {'reasoning_content': 0, 'content': 0}
    timing = finish = first_io = None
    with requests.post(f'http://127.0.0.1:{args.port}/v1/chat/completions', json=body, stream=True, timeout=120) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b'data: {'):
                continue
            event = json.loads(line[6:])
            timing = event.get('timings', timing)
            if not event.get('choices'):
                continue
            choice = event['choices'][0]
            finish = choice.get('finish_reason') or finish
            for channel in chars:
                text = choice['delta'].get(channel)
                if text:
                    times.append(time.perf_counter() - start)
                    chars[channel] += len(text)
                    if first_io is None:
                        first_io = counters(args.pid, args.device)
    wall = time.perf_counter() - start
    end_io = counters(args.pid, args.device)
    if not times or not timing or not finish:
        raise RuntimeError('Incomplete SSE response')
    delays = sorted(b - a for a, b in zip(times, times[1:]))
    result = dict(workload=workload, timings=timing, finish=finish, ttft_s=times[0], wall_s=wall, chars=chars,
                  sse_p10=1 / delays[int(0.9 * len(delays))] if delays else None)
    for i, counter in enumerate(('device', 'process')):
        result[counter + '_pp_bytes'] = first_io[i] - start_io[i]
        result[counter + '_tg_bytes'] = end_io[i] - first_io[i]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--port', type=int, default=18305)
    parser.add_argument('--device', default='nvme0n1')
    parser.add_argument('workloads', nargs='+', help='Ordered name:tokens requests, e.g. fib:2048 fib:512 prose:512 agent:512')
    args = parser.parse_args()
    for workload in args.workloads:
        print(json.dumps(measure(args, workload)), flush=True)
