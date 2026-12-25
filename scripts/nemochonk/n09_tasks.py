#!/usr/bin/env python3
"""Small deterministic completion checks, not a task-quality benchmark. Never execute model output."""

import argparse
import ast
import json
import re

import requests


def check_python(text):
    text = text.removeprefix('```python').removesuffix('```').strip()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    options = ['x+1', '1+x']
    return any(ast.dump(tree) == ast.dump(ast.parse('def inc(x): return ' + expr)) for expr in options)


def check(port, cases):
    facts = ''.join(f'Rack {i} has label {1237 + 31 * i}.\n' for i in range(242))
    tasks = {
        'retrieve': (facts + 'Return only the numeric label on rack 73.', '3500'),
        'spanish': ('Responde con una sola palabra: cual es la capital de Peru?', 'Lima'),
        'order': ('Mira is older than Kay. Val is younger than Kay. Who is youngest? Reply with only the name.', 'Val'),
        'number': ('Compute 31 * 17. Reply with only the number.', '527'),
        'python': ('Give only Python code defining inc(x) which returns x plus one. No comments.', None),
    }
    for key in cases or tasks:
        prompt, expected = tasks[key]
        body = dict(messages=[dict(role='user', content=prompt)], reasoning_effort='low',
                    cache_prompt=False, temperature=0, n_predict=128, stream=False)
        reply = requests.post(f'http://127.0.0.1:{port}/v1/chat/completions', json=body, timeout=240)
        reply.raise_for_status()
        data = reply.json()
        choice = data['choices'][0]
        text = (choice['message']['content'] or '').strip()
        passed = check_python(text) if expected is None else re.fullmatch(re.escape(expected) + r'\.?', text, re.I) is not None
        finish = choice['finish_reason']
        print(json.dumps(dict(task=key, passed=passed and finish == 'stop', finish=finish, chars=len(text), timings=data['timings'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--port', type=int, default=18305)
    args = parser.parse_args()
    check(args.port, args.cases)
