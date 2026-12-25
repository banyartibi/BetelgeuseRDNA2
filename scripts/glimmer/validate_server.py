"""Exercise a running one-slot Glimmer server. No models or output files are created."""

import argparse
import hashlib
import json
import time
import urllib.request


SUFFIX = {
    'code': '\nImplement binary search in Python.\n```python\ndef binary_search(arr, target):\n    low, high =',
    'math': '\nQuestion: Solve 3x + 7 = 28. Show the calculation.\nAnswer:',
    'qa': '\nQuestion: What is the capital of France? Answer:',
    'prose': '\nWrite a concise technical explanation of how virtual memory paging works.\nExplanation:',
    'key': '\nQuestion: What is the secret passkey?\nAnswer: The secret passkey is',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18080')
    parser.add_argument('--long', action='store_true', help='also populate a 32K prompt with a passkey')
    parser.add_argument('--agent', action='store_true', help='check live continuation reuse and disconnect recovery on the agent profile')
    parser.add_argument('--tokens', choices=[64, 128], default=64, type=int)
    parser.add_argument('--populated', nargs='+', type=int, help='only run cold and repeated completions at these actual prompt lengths')
    parser.add_argument('--task', choices=SUFFIX, default='code', help='completion for --populated')
    args = parser.parse_args()
    if args.populated and any(n < 128 or n > 1048576 for n in args.populated):
        parser.error('populated lengths must be in 128..1048576')

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(args.url + path, data, {'Content-Type': 'application/json'})
        return urllib.request.urlopen(req, timeout=2400 if args.populated else 150)

    def api(path, body=None):
        with request(path, body) as response:
            return json.load(response)

    def tokenize(text, bos=False):
        return api('/tokenize', {'content': text, 'add_special': bos, 'parse_special': True})['tokens']

    def run(n, task, limit):
        text = ''.join(f'Record {i}: A scheduler batches queued tokens into contiguous segments while preserving strict causal dependencies across attention windows.\n' for i in range(n // 16 + 2))
        prompt = tokenize(text, True)[:n]
        suffix = tokenize(SUFFIX[task])
        prompt[-len(suffix):] = suffix
        assert len(prompt) == n
        if task == 'key':
            needle = tokenize('\nRemember this: the secret passkey is 724913.\n')
            prompt[n // 4:n // 4 + len(needle)] = needle
        start = time.monotonic()
        result = api('/completion', {'prompt': prompt, 'n_predict': limit, 'temperature': 0, 'return_tokens': True, 'cache_prompt': True})
        elapsed = time.monotonic() - start
        t = result['timings']
        assert t['prompt_n'] + t['cache_n'] == n
        assert len(result['tokens']) == t['predicted_n'] > 0
        print(task, f'wall={elapsed:.3f}s', json.dumps(t), flush=True)
        return result

    assert api('/health')['status'] == 'ok'
    model = api('/v1/models')['data'][0]['id']
    if args.populated:
        for n in args.populated:
            first = run(n, args.task, args.tokens)
            assert first['timings']['cache_n'] == 0, 'start with an empty slot or an unrelated prompt'
            repeat = run(n, args.task, args.tokens)
            assert repeat['timings']['cache_n'] == n and repeat['tokens'] == first['tokens']
            if args.task == 'key':
                assert '724913' in first['content']
            digest = hashlib.sha256(json.dumps(first['tokens']).encode()).hexdigest()
            print(f'populated={n} emitted={len(first["tokens"])} sha256={digest}', flush=True)
        return

    run(128, 'qa', 8)
    results = [run(128, task, args.tokens)['timings'] for task in ('code', 'math', 'qa')]
    seconds = sum(r['predicted_ms'] for r in results) / 1000
    print('three-domain emitted tokens/s:', sum(r['predicted_n'] for r in results) / seconds)
    run(128, 'prose', args.tokens)
    for n, task in [(2040, 'code')] + ([(32768, 'key')] if args.long else []):
        first = run(n, task, 32)
        repeated = run(n, task, 32)
        assert repeated['timings']['cache_n'] == n
        assert repeated['tokens'] == first['tokens']
        if task == 'key':
            assert '724913' in first['content']

    if args.agent:
        def complete(prompt, count=32):
            return api('/completion', {'prompt': prompt, 'n_predict': count, 'temperature': 0, 'return_tokens': True, 'cache_prompt': True})

        prompt = tokenize('Rust function:' + SUFFIX['code'], True)
        answer = complete(prompt)['tokens']
        assert len(answer) == 32
        # Branch within the last verified block. Discard its remaining accepted tokens.
        fork = next(t for t in tokenize(' replacement suffix') if t != answer[24])
        branch = prompt + answer[:24] + [fork] + tokenize(' # updated')
        changed = complete(branch)
        assert changed['timings']['cache_n'] == len(prompt) + 24
        assert complete(branch)['tokens'] == changed['tokens']
        grown = branch + changed['tokens'] + tokenize(' # next')
        assert complete(grown)['timings']['cache_n'] == len(branch) + len(changed['tokens'])
        assert complete(prompt)['tokens'] == answer
        with request('/completion', {'prompt': prompt, 'n_predict': 512, 'temperature': 0, 'stream': True}) as response:
            for line in response:
                if line.startswith(b'data: ') and json.loads(line[6:]).get('content'):
                    break
        assert complete(prompt)['tokens'] == answer
        print('Glimmer live continuation, branch and disconnect checks passed', flush=True)

    chat = '/v1/chat/completions'
    body = {'model': model, 'temperature': 0, 'reasoning_effort': 'low', 'max_tokens': 384,
            'messages': [{'role': 'user', 'content': 'Say hello in one short sentence.'}]}
    with request(chat, dict(body, stream=True)) as response:
        chunks = [line[6:].strip() for line in response if line.startswith(b'data: ')]
    assert chunks[-1] == b'[DONE]'
    message = api(chat, body)['choices'][0]['message']
    for key in ('content', 'reasoning_content'):
        assert message[key] and message[key] == ''.join(json.loads(c)['choices'][0]['delta'].get(key) or '' for c in chunks[:-1])
    api(chat, dict(body, temperature=0.5, max_tokens=8))
    api(chat, dict(body, max_tokens=8))
    tool = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the weather for a city',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
    messages = [{'role': 'user', 'content': 'Call get_weather for Paris. Do not answer directly.'}]
    choice = api(chat, dict(body, tools=[tool], tool_choice='required', messages=messages))['choices'][0]
    call = choice['message']['tool_calls'][0]['function']
    assert choice['finish_reason'] == 'tool_calls' and call['name'] == 'get_weather'
    assert json.loads(call['arguments'])['city'] == 'Paris'
    print('Glimmer HTTP checks passed')


if __name__ == '__main__':
    main()
