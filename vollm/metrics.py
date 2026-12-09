"""First speech response and real emission-gap metrics, with explicit denominators."""
from collections import defaultdict
import math,statistics

def summarize(events,constraint_ms=333.):
    speech=defaultdict(list);arrivals={};done={}
    for e in events:
        if e['type']=='speech':speech[e['rid']].append(e);arrivals[e['rid']]=e['arrival_ms']
        elif e['type']=='arrival':arrivals[e['rid']]=e['time_ms']
        elif e['type']=='done':done[e['rid']]=e['time_ms']
    if not arrivals:raise ValueError('empty workload')
    if set(done)!=set(arrivals):raise ValueError('incomplete run: requests must drain, failures may not be dropped')
    missing=[rid for rid in arrivals if rid not in speech]
    if missing:raise ValueError(f'{len(missing)} requests generated no speech; response latency is undefined')
    first=[speech[rid][0]['time_ms']-arrivals[rid] for rid in arrivals]
    gaps=[];good_events=0;good_units=0;units=0
    for rid,es in speech.items():
        es.sort(key=lambda e:e['time_ms'])
        for i,e in enumerate(es):
            units+=e['unit_count']
            if i:
                gap=e['time_ms']-es[i-1]['time_ms'];gaps.append(gap)
                if gap<=constraint_ms:good_events+=1;good_units+=e['unit_count']
    violations=[g-constraint_ms for g in gaps if g>constraint_ms]
    duration=(max(done.values())-min(arrivals.values()))/1000
    if duration<=0:raise ValueError('invalid observation duration')
    return {'request_count':len(arrivals),'mean_response_ms':statistics.mean(first),'tail_response_ms':max(first),
      'mean_emission_gap_ms':statistics.mean(gaps) if gaps else None,'max_emission_gap_ms':max(gaps) if gaps else None,
      'violation_fraction':len(violations)/len(gaps) if gaps else 0.,'mean_violation_ms':statistics.mean(violations) if violations else 0.,
      'speech_emission_goodput_per_second':good_events/duration,'codec_unit_goodput_per_second':good_units/duration,
      'codec_units':units,'measured_emission_intervals':len(gaps),'observation_seconds':duration,
      'first_events_excluded_from_interval_goodput':True,'metric_note':'Speech emission events and codec-unit counts are reported separately. The paper does not publish its precise token accounting.'}
