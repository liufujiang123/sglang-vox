"""Select a profile-covered active cap from one complete speech-emission cycle.

This is an engineering calibration, not a paper-published setting.  The bound
matches one scheduler iteration: one LLM decode followed by the CTC groups that
emit the next speech tokens.  New encoder/prefill work is admitted only when
the same cycle still fits the scheduler's budget.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from vollm.profile import LatencySurface, OutsideProfile


def decoder_groups(size: int, threshold: int) -> list[int]:
    if size <= threshold:
        return [size] if size else []
    first = (size + 1) // 2
    return decoder_groups(first, threshold) + decoder_groups(size - first, threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', default='artifacts/profile-corrected')
    parser.add_argument('--out', default='artifacts/calibration-one-cycle.json')
    parser.add_argument('--constraint-ms', type=float, default=333.0)
    parser.add_argument('--margin-ms', type=float, default=0.0, help='Defaults to zero; nonzero values are explicit sensitivity/legacy runs')
    parser.add_argument('--max-context', type=int, default=2304)
    parser.add_argument('--max-generated', type=int, default=256)
    parser.add_argument('--max-active-candidate', type=int, default=32)
    parser.add_argument('--decoder-split-threshold', type=int, default=4)
    parser.add_argument('--encoder-throughput-tolerance', type=float, default=0.05)
    args = parser.parse_args()
    if args.constraint_ms <= args.margin_ms or args.decoder_split_threshold < 1:
        raise ValueError('invalid latency budget or decoder split threshold')

    root = Path(args.profile)
    decode_path = root / 'llm_decode.json'
    if not decode_path.exists():
        raise FileNotFoundError(f'pure-decode profile required: {decode_path}')
    llm = LatencySurface.load(decode_path)
    ctc = LatencySurface.load(root / 'speech_decoder.json')
    layer = LatencySurface.load(root / 'encoder_layer.json')
    budget = args.constraint_ms - args.margin_ms

    candidates = []
    for active in range(1, args.max_active_candidate + 1):
        groups = decoder_groups(active, args.decoder_split_threshold)
        try:
            llm_ms = llm.estimate(active, args.max_context)
            ctc_ms = [ctc.estimate(group, args.max_generated) for group in groups]
            total_ms = llm_ms + sum(ctc_ms)
            feasible = total_ms <= budget
        except OutsideProfile:
            llm_ms = None
            ctc_ms = []
            total_ms = None
            feasible = False
        candidates.append({
            'max_active': active,
            'decoder_groups': groups,
            'llm_decode_upper_ms': llm_ms,
            'ctc_group_upper_ms': ctc_ms,
            'one_cycle_upper_ms': total_ms,
            'cycle_budget_ms': budget,
            'feasible': feasible,
        })

    feasible = [row for row in candidates if row['feasible']]
    if not feasible:
        raise RuntimeError('no active cap is covered by the profile within the cycle budget')
    chosen = max(feasible, key=lambda row: row['max_active'])

    throughput = {}
    for batch in sorted({sample.coordinates[0] for sample in layer.samples}):
        if batch > chosen['max_active']:
            continue
        values = [statistics.median(sample.wall_ms) / batch
                  for sample in layer.samples if sample.coordinates[0] == batch]
        if values:
            throughput[str(batch)] = statistics.median(values)
    best = min(throughput.values())
    legal_encoder_batches = [int(batch) for batch, ms_per_request in throughput.items()
                             if ms_per_request <= best * (1 + args.encoder_throughput_tolerance)]
    if not legal_encoder_batches:
        raise RuntimeError('no encoder batch is profile-covered under selected active cap')
    encoder_batch = min(legal_encoder_batches)

    result = {
        'status': 'profile_calibrated_not_yet_holdout_validated',
        'scope': 'A800 measured profiles; engineering choice, not a paper-published setting',
        'method': 'maximize profile-covered active cap subject to one complete next-emission cycle <= constraint minus margin; choose first encoder batch within configured throughput tolerance of best measured per-request layer latency',
        'cycle_definition': 'one LLM decode for ongoing requests followed by all recursively split CTC groups that emit their next speech tokens; newly admitted encoder/prefill work shares this same budget in AdaptiveScheduler',
        'parameters': {
            'constraint_ms': args.constraint_ms,
            'margin_ms': args.margin_ms,
            'cycle_budget_ms': budget,
            'max_context': args.max_context,
            'max_generated': args.max_generated,
            'decoder_split_threshold': args.decoder_split_threshold,
            'encoder_throughput_tolerance': args.encoder_throughput_tolerance,
        },
        'settings': {
            'max_active': chosen['max_active'],
            'encoder_batch_limit': encoder_batch,
            'decoder_split_threshold': args.decoder_split_threshold,
            'margin_ms': args.margin_ms,
        },
        'selected_cycle': chosen,
        'encoder_layer_median_wall_ms_per_request': throughput,
        'encoder_best_ms_per_request': best,
        'candidates': candidates,
        'profile_files': {name: __import__('hashlib').sha256((root / name).read_bytes()).hexdigest()
                          for name in ('llm_decode.json', 'speech_decoder.json', 'encoder_layer.json')},
        'created_unix': time.time(),
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'settings': result['settings'], 'selected_cycle': chosen,
                      'encoder_layer_median_wall_ms_per_request': throughput,
                      'output': str(destination)}, indent=2))


if __name__ == '__main__':
    main()
