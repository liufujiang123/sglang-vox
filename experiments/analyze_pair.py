"""Audit an actually executed FG/coarse pair without discarding violations."""
import argparse
import json
from pathlib import Path
import statistics


def quantile(xs,q):
    xs=sorted(xs)
    if not xs:return None
    return xs[round((len(xs)-1)*q)]


def describe(xs):
    return {'count':len(xs),'mean':statistics.mean(xs) if xs else None,
            'p50':quantile(xs,.5),'p95':quantile(xs,.95),
            'p99':quantile(xs,.99),'max':max(xs) if xs else None}


def request_latencies(events):
    arrivals={};first_speech={};completed={};generated={}
    for e in events:
        rid=e['rid']
        if e['type']=='arrival': arrivals[rid]=e['time_ms']
        elif e['type']=='speech': first_speech[rid]=min(first_speech.get(rid,float('inf')),e['time_ms'])
        elif e['type']=='done': completed[rid]=e['time_ms'];generated[rid]=e['generated']
    if set(arrivals)!=set(first_speech) or set(arrivals)!=set(completed):
        raise ValueError('arrival, first speech and completion request sets differ')
    first={rid:first_speech[rid]-arrival for rid,arrival in arrivals.items()}
    total={rid:completed[rid]-arrival for rid,arrival in arrivals.items()}
    return arrivals,first,total,generated


def inspect(root):
    run=json.loads((root/'run.json').read_text())
    if run['status']!='succeeded' or not run['all_requests_drained'] or run['engineering_smoke']:
        raise ValueError('Pair requires completed nonsmoke runs: '+str(root))
    metric=json.loads((root/'metrics.json').read_text())
    cycles=[json.loads(line) for line in (root/'cycles.jsonl').open()]
    events=[json.loads(line) for line in (root/'events.jsonl').open()]
    gaps=[e['time_ms']-e['previous_emit_ms'] for e in events
          if e['type']=='speech' and e['previous_emit_ms'] is not None]
    arrivals,first_response,completion_latency,generated=request_latencies(events)
    errors=[c['result']['elapsed_ms']-c['result']['predicted_ms'] for c in cycles]
    beyond=[c for c in cycles if len(c['plan']['ongoing'])>=4]
    # The pinned model has 32 speech-encoder layers; the run audit remains
    # authoritative for the number of partial work spans.
    partial_encode=[w for c in cycles for w in c['plan']['encode'] if w['stop']-w['start']<32]
    prompt_tokens={e['rid']:e['prompt_tokens'] for e in events if e['type']=='ready'}
    partial_prefill=[w for c in cycles for w in c['plan']['prefill']
                     if w['start']>0 or w['stop']<prompt_tokens[w['rid']]]
    stages={name:sum(c['result'].get('stage_ms',{}).get(name,0.) for c in cycles)
            for name in ['encoder','llm','speech_decoder']}
    return run,{'metrics':metric,'audit':run['schedule_audit'],
                'gpu_uuid':run.get('runtime_lease',{}).get('gpu_uuid'),
                'generation_steps':describe(list(generated.values())),
                'first_speech_response_ms':describe(list(first_response.values())),
                'completion_latency_ms':describe(list(completion_latency.values())),
                'arrivals_by_request':arrivals,'first_response_by_request':first_response,
                'completion_by_request':completion_latency,
                'generation_steps_by_request':generated,
                'partial_encoder_request_count':len({w['rid'] for w in partial_encode}),
                'partial_encoder_total_layers':sum(w['stop']-w['start'] for w in partial_encode),
                'partial_prefill_request_count':len({w['rid'] for w in partial_prefill}),
                'itl_ms':describe(gaps),'itl_violation_count':sum(g>333 for g in gaps),
                'all_itl_satisfied':all(g<=333 for g in gaps),
                'prediction_absolute_error_ms':describe([abs(e) for e in errors]),
                'max_prediction_underestimate_ms':max(errors),
                'cycles_beyond_prediction_margin':sum(e>run['args']['margin_ms'] for e in errors),
                'at_least_four_ongoing_cycles':len(beyond),
                'at_least_four_ongoing_with_prefill':sum(bool(c['plan']['prefill']) for c in beyond),
                'at_least_four_ongoing_with_encoder':sum(bool(c['plan']['encode']) for c in beyond),
                'scheduler_cpu_ms':describe([c['result'].get('scheduler_ms',0) for c in cycles]),
                'stage_wall_totals_ms':stages,
                'stage_timing_note':'Host wall boundaries can include asynchronous CUDA work from earlier stages; do not interpret these as isolated GPU kernel times'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--pair',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fg,f=inspect(a.pair/'fg');co,c=inspect(a.pair/'coarse')
    for key in ['trace_sha256','profile_manifest','code_manifest']:
        if fg[key]!=co[key]:raise ValueError('Confounded pair: '+key)
    for key in ['max_active','encoder_batch_limit','decoder_split_threshold','margin_ms']:
        if fg['args'][key]!=co['args'][key]:raise ValueError('Confounded setting: '+key)
    if f['gpu_uuid']!=c['gpu_uuid']:raise ValueError('Pair ran on different GPU devices')
    if f['metrics']['request_count']!=c['metrics']['request_count']:
        raise ValueError('Pair request counts differ')
    if set(f['generation_steps_by_request'])!=set(c['generation_steps_by_request']):
        raise ValueError('Pair completed request identities differ')
    changed=sum(f['generation_steps_by_request'][rid]!=c['generation_steps_by_request'][rid]
                for rid in f['generation_steps_by_request'])
    paired_first={rid:f['first_response_by_request'][rid]-c['first_response_by_request'][rid]
                  for rid in f['first_response_by_request']}
    paired_completion={rid:f['completion_by_request'][rid]-c['completion_by_request'][rid]
                       for rid in f['completion_by_request']}
    generation_delta={rid:f['generation_steps_by_request'][rid]-c['generation_steps_by_request'][rid]
                      for rid in f['generation_steps_by_request']}
    private={'arrivals_by_request','first_response_by_request','completion_by_request',
             'generation_steps_by_request'}
    f_summary={k:v for k,v in f.items() if k not in private}
    c_summary={k:v for k,v in c.items() if k not in private}
    gain=100*(1-f['metrics']['mean_response_ms']/c['metrics']['mean_response_ms'])
    triggered=bool(f['audit']['partial_encoder_spans'] or f['audit']['partial_prefill_chunks'])
    report={'scope':'One real paired diagnostic; does not establish statistically reliable paper reproduction',
            'pair':str(a.pair),'same_trace_profile_code_settings':True,
            'same_gpu_verified':bool(f['gpu_uuid'] and f['gpu_uuid']==c['gpu_uuid']),
            'both_itl_satisfied':f['all_itl_satisfied'] and c['all_itl_satisfied'],
            'requests_with_different_generation_lengths':changed,
            'generation_length_delta_steps_fg_minus_coarse':describe(list(generation_delta.values())),
            'paired_first_speech_latency_delta_ms_fg_minus_coarse':{
                'mean':statistics.mean(paired_first.values()),
                'median':quantile(list(paired_first.values()),.5),
                'p95':quantile(list(paired_first.values()),.95),
                'fg_faster_requests':sum(x<0 for x in paired_first.values()),
                'equal_requests':sum(x==0 for x in paired_first.values()),
                'fg_slower_requests':sum(x>0 for x in paired_first.values())},
            'paired_completion_latency_delta_ms_fg_minus_coarse':{
                'mean':statistics.mean(paired_completion.values()),
                'median':quantile(list(paired_completion.values()),.5),
                'p95':quantile(list(paired_completion.values()),.95)},
            'fg_triggered':triggered,'fg_response_reduction_percent':gain,
            'fg':f_summary,'coarse':c_summary}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
