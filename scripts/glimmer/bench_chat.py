"""Run a bounded greedy Glimmer chat replay and print timings and output fingerprints, not text."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


CASES = [
    ('story', 'low', 768, 'Write a 600 word short story about a night watchman at a lighthouse who receives a letter from his future self. Use dialogue and concrete details. No outline.'),
    ('math', 'high', 768, 'A fair die is rolled until the running sum first exceeds 100. Find the expected overshoot exactly, explain the recurrence, and justify a stable numerical calculation.'),
    ('conversation', 'low', 384, 'I just moved to a new city for my first job and I miss my friends. How can I meet people without spending much? Talk to me like a friend, with a plan for this weekend.'),
    ('debug', 'high', 512, 'A worker checks if a queue is empty, then waits on a condition variable. Producers append and signal. Rarely we hang with a nonempty queue. Reconstruct a failing interleaving, propose a fix in C++, and design a deterministic test.'),
    ('rust', 'low', 640, 'Implement a Rust iterator for merging two sorted streams with duplicate suppression. Give a complete fenced Rust example and unit tests.'),
    ('python', 'low', 512, 'Write a Python function to topologically sort a graph and report cycles. Include pytest tests for disconnected nodes, cycles, and a diamond. Use fenced code.'),
    ('plan', 'high', 512, 'Plan a safe repository migration from synchronous writes to an async job queue. Give a staged plan with rollback criteria, code search steps and invariants to test.'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18080')
    parser.add_argument('--cap', type=int, default=768)
    parser.add_argument('--date', default='2026-12-21', help='pin the ATEM system date for matching across days')
    parser.add_argument('--suite', choices=['g07', 'reasoning', 'java'], default='g07')
    args = parser.parse_args()
    if args.cap < 1:
        parser.error('--cap must be positive')

    def api(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.url + path, data, {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)

    model = api('/v1/models')['data'][0]['id']

    def run(name, effort, limit, messages, **kwargs):
        start = time.monotonic()
        result = api('/v1/chat/completions', dict(model=model, temperature=0, messages=messages,
                     max_tokens=min(limit, args.cap), reasoning_effort=effort, chat_template_kwargs={'current_date': args.date}, **kwargs))
        wall = time.monotonic() - start
        choice = result['choices'][0]
        message = choice['message']
        calls = [call['function'] for call in message.get('tool_calls', [])]
        fields = [message.get('reasoning_content'), message.get('content'), calls]
        digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
        print(json.dumps(dict(name=name, effort=effort, wall=round(wall, 4), sha256=digest, stop=choice['finish_reason'],
                              tokens=result['usage']['completion_tokens'], timings=result.get('timings'))), flush=True)
        return message

    run('warm', 'low', 16, [{'role': 'user', 'content': 'Say hello.'}])
    if args.suite == 'java':
        text = Path(__file__).with_name('employee_payroll.txt').read_text(encoding='utf-8').removesuffix('\n')
        run('java', 'low', args.cap, [{'role': 'user', 'content': text}])
        return
    for name, effort, limit, text in CASES:
        if args.suite == 'reasoning' and name not in ('story', 'math', 'debug', 'plan'):
            continue
        run(name, effort, limit, [{'role': 'user', 'content': text}])

    if args.suite == 'reasoning':
        return

    tool = {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a source file',
            'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}
    messages = [{'role': 'user', 'content': 'Call read_file on queue.py, then explain the bug and propose a minimal fix.'}]
    reply = run('tool', 'low', 256, messages, tools=[tool], tool_choice='required')
    call = reply['tool_calls'][0]
    assert call['function']['name'] == 'read_file' and json.loads(call['function']['arguments'])['path'] == 'queue.py'
    messages.extend([reply, {'role': 'tool', 'tool_call_id': call['id'], 'content': 'def pop(q):\n    if q:\n        return q.pop(0)\n# Two threads call pop concurrently.'}])
    run('followup', 'low', 384, messages, tools=[tool])


if __name__ == '__main__':
    main()
