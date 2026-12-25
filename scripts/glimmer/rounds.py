"""Summarize --glimmer-trace server stderr without reading prompt text."""

import argparse
from collections import defaultdict


def summarize(lines, skip=0):
    groups = defaultdict(list)
    requests = 0
    for line in lines:
        if line.startswith('glimmer: mode='):
            requests += 1
        if requests < skip or not line.startswith('glimmer_round: '):
            continue
        row = dict(field.split('=', 1) for field in line.split()[1:])
        phase = row['phase']
        groups['all'].append(row)
        groups[phase].append(row)
        groups[f"{row['drafter']}/{row['rows']}"].append(row)
        if phase in ('final', 'commentary'):
            groups['natural_language'].append(row)
        if phase in ('code', 'tool_code'):
            groups['source'].append(row)
        if phase in ('tool', 'tool_code'):
            groups['tool_arguments'].append(row)
        if phase in ('final', 'code'):
            groups['final_content'].append(row)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=argparse.FileType('r', errors='replace'))
    parser.add_argument('--skip', type=int, default=0, help='ignore this many warmup requests')
    parser.add_argument('--positions', action='store_true', help='also show positional matches, round speed and latency')
    args = parser.parse_args()
    print('group             rounds tokens commit  accept  prop_ms verify_ms    tok/s')
    groups = summarize(args.log, args.skip)
    for phase, rows in sorted(groups.items()):
        def total(field):
            return sum(float(row[field]) for row in rows)

        n = len(rows)
        emitted = int(total('committed'))
        acceptance = total('accepted') / total('width') if total('width') else float('nan')
        print(f'{phase:18} {n:5} {emitted:6} {emitted / n:6.2f} {acceptance:7.1%} '
              f'{total("proposal_ms") / n:8.2f} {total("verify_ms") / n:9.2f} {1000 * emitted / total("total_ms"):8.2f}')

    if args.positions and groups['all']:
        rows = groups['all']
        rates = sorted(float(row['tps']) for row in rows)
        print(f'round_p10_tok_s={rates[(len(rates) - 1) // 10]:.2f}')
        times = sorted(float(row['total_ms']) for row in rows)
        other = sum(float(row['total_ms']) - float(row['proposal_ms']) - float(row['verify_ms']) for row in rows)
        print(f'round_mean_ms={sum(times) / len(rows):.3f} round_p90_ms={times[9 * (len(times) - 1) // 10]:.3f} other_mean_ms={other / len(rows):.3f}')
        print('position matched offered matched/offered')
        for pos in range(1, max(int(row['width']) for row in rows) + 1):
            offered = sum(int(row['width']) >= pos for row in rows)
            matched = sum(int(row['accepted']) >= pos for row in rows)
            print(f'{pos:8d} {matched:7d} {offered:7d} {matched / offered:15.2%}')


if __name__ == '__main__':
    main()
