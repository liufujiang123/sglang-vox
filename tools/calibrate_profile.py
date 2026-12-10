"""Choose batch caps against the full 333 ms current-cycle budget."""
import argparse,json,time
from pathlib import Path
from vollm.profile import LatencySurface,OutsideProfile

def main():
 p=argparse.ArgumentParser();p.add_argument('--profile',default='artifacts/profile');p.add_argument('--out',default='artifacts/calibration.json');p.add_argument('--target-ms',type=float,default=333.,help='Current-cycle target; defaults to the full 333 ms ITL budget (lower values are explicit sensitivity runs)');a=p.parse_args()
 if not 0 < a.target_ms <= 333.:raise ValueError('--target-ms must be in (0, 333] ms')
 d=Path(a.profile)
 enc_start=LatencySurface.load(d/'encoder_start.json');enc_layer=LatencySurface.load(d/'encoder_layer.json');enc_finish=LatencySurface.load(d/'encoder_finish.json')
 llm=LatencySurface.load(d/'llm.json');decoder=LatencySurface.load(d/'speech_decoder.json')
 candidates=sorted({s.coordinates[0] for s in enc_layer.samples})
 decisions=[]
 for active in sorted({s.coordinates[0] for s in llm.samples},reverse=True):
  try: llm_ms=llm.estimate(active,active,2304)
  except OutsideProfile: continue
  feasible=[]
  for threshold in sorted({s.coordinates[0] for s in decoder.samples}):
   groups=[active] if active<=threshold else [(active+1)//2,active//2]
   try: dec_ms=sum(decoder.estimate(g,256) for g in groups if g)
   except OutsideProfile: continue
   total=llm_ms+dec_ms
   if total<=a.target_ms:feasible.append((total,threshold,dec_ms))
  if feasible:
   total,threshold,dec_ms=min(feasible,key=lambda x:(x[0],-x[1]))
   decisions.append({'max_active':active,'decoder_split_threshold':threshold,'llm_upper_ms':llm_ms,'decoder_upper_ms':dec_ms,'combined_upper_ms':total})
 if not decisions:raise RuntimeError('No profiled generation batch fits the configured current-cycle target')
 selected=decisions[0]
 encoder=[]
 for batch in candidates:
  if batch>selected['max_active']:continue
  try:cost=enc_start.estimate(batch)+enc_layer.estimate(batch)+enc_finish.estimate(batch)
  except OutsideProfile:continue
  if cost<=a.target_ms:encoder.append((batch,cost))
 if not encoder:raise RuntimeError('No measured encoder batch fits the target')
 selected['encoder_batch_limit']=max(encoder)[0]
 selected['encoder_batch_upper_ms']=dict(encoder)[selected['encoder_batch_limit']]
 result={'status':'calibrated_from_real_measurements','target_ms':a.target_ms,'inter_token_constraint_ms':333.,'safety_headroom_ms':333.-a.target_ms,'settings':selected,'other_feasible_generation_batches':decisions,'encoder_candidates_ms':{str(k):v for k,v in encoder},'method':'maximize profiled generation batch subject to LLM+CTC upper latency within the configured current-cycle budget; choose the lowest-latency legal decoder split; cap encoder by measured start+one layer+finish','scope':'engineering calibration on A800, not a paper-published setting','created_unix':time.time()}
 Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
