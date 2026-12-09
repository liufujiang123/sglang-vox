"""Single GPU, native SGLang packed batches plus resumable LLaMA-Omni speech."""
from __future__ import annotations
import json,socket,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .state import Request
from .speech import Projector,SpeechDecoder,replace_whisper_layernorm,collapse_ctc

class SGLangOmniBackend:
    encoder_layers=32
    def __init__(self,model_path='assets/Llama-3.1-8B-Omni',*,attention_backend='flashinfer',max_total_tokens=81920,cuda_graph=True):
        import importlib.metadata
        if importlib.metadata.version('sglang')!='0.3.4.post2':raise RuntimeError('SGLang version must match paper')
        # Register the custom HF configuration before SGLang reads config.json.
        from .native_model import OmniSpeech2SConfig
        from sglang.srt.server_args import ServerArgs,PortArgs
        from sglang.srt.server import _set_envs_and_config
        from sglang.bench_latency import load_model
        from safetensors import safe_open
        from whisper.model import AudioEncoder
        path=Path(model_path).resolve();self.path=path
        conf=json.loads((path/'config.json').read_text());self.config=OmniSpeech2SConfig(**conf)
        self.encoder=AudioEncoder(128,1500,1280,20,32)
        replace_whisper_layernorm(self.encoder)
        self.projector=Projector(self.config);self.decoder=SpeechDecoder(self.config)
        modules={'model.speech_encoder.':self.encoder,'model.speech_projector.':self.projector,'speech_generator.':self.decoder}
        index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        for prefix,module in modules.items():
            keys={k:v for k,v in index.items() if k.startswith(prefix)};state={}
            for shard in sorted(set(keys.values())):
                with safe_open(path/shard,framework='pt',device='cpu') as f:
                    for key in keys:
                        if keys[key]==shard:state[key[len(prefix):]]=f.get_tensor(key)
            module.load_state_dict(state,strict=True);module.eval().to(device='cuda',dtype=torch.float16)
        args=ServerArgs(model_path=str(path),dtype='float16',tp_size=1,context_length=2304,
                        max_total_tokens=max_total_tokens,mem_fraction_static=.65,
                        attention_backend=attention_backend,sampling_backend='pytorch',
                        disable_cuda_graph=not cuda_graph,max_running_requests=32,
                        disable_radix_cache=True,random_seed=42)
        _set_envs_and_config(args)
        ports=PortArgs.init_new(args)
        self.runner,self.tokenizer=load_model(args,ports,0)
        if cuda_graph and self.runner.cuda_graph_runner is None:
            raise RuntimeError(f'CUDA graph was requested but not initialized: device={self.runner.device}, generation={self.runner.is_generation}, disabled={args.disable_cuda_graph}')
        self.eos=set(conf['eos_token_id']);self.dtype=torch.float16
        self.tokenizer.padding_side='right'
        self.device='cuda'
        self.capture_logits=False
    def make_request(self,rid,arrival_ms,audio_path,max_new_tokens=256):
        import whisper
        import soundfile as sf
        started=time.perf_counter_ns()
        info=sf.info(str(audio_path))
        if info.format=='WAV' and info.subtype=='PCM_16' and info.samplerate==16000 and info.channels==1:
            # Bitwise identical to FFmpeg's s16le -> float32 path for this
            # canonical input, without launching a subprocess per request.
            audio,_=sf.read(str(audio_path),dtype='float32')
        else:audio=whisper.load_audio(str(audio_path))
        mel=whisper.log_mel_spectrogram(whisper.pad_or_trim(audio),n_mels=128)
        # Exactly the official llama_3 template, with speech embeddings replacing the marker.
        sys='You are a helpful language and speech assistant. You are able to understand the speech content that the user provides, and assist the user with a variety of tasks using natural language.'
        before=f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n'
        after="\nPlease directly answer the questions in the user's speech.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        prefix=self.tokenizer.encode(before,add_special_tokens=False);suffix=self.tokenizer.encode(after,add_special_tokens=False)
        speech_tokens=1500//self.config.speech_encoder_ds_rate
        r=Request(str(rid),arrival_ms,len(prefix)+speech_tokens+len(suffix),max_new_tokens=max_new_tokens)
        r.cache.update(mel=mel,prefix_ids=prefix,suffix_ids=suffix,kv_len=0,kv_slots=[],hidden_history=[],unit_count=0,
                       preprocessing_ms=(time.perf_counter_ns()-started)/1e6)
        return r
    @torch.inference_mode()
    def encode(self,requests,start,stop):
        if start==0:
            mel=torch.stack([r.cache['mel'] for r in requests]).to(device='cuda',dtype=self.dtype)
            x=F.gelu(self.encoder.conv1(mel));x=F.gelu(self.encoder.conv2(x));x=x.permute(0,2,1)
            x=(x+self.encoder.positional_embedding).to(x.dtype)
        else:x=torch.stack([r.cache['encoder_hidden'] for r in requests])
        for layer in self.encoder.blocks[start:stop]:x=layer(x)
        if stop==self.encoder_layers:
            feats=self.projector(self.encoder.ln_post(x))
            for r,f in zip(requests,feats):
                embed=self.runner.model.model.embed_tokens
                prefix=embed(torch.tensor(r.cache['prefix_ids'],device='cuda'))
                suffix=embed(torch.tensor(r.cache['suffix_ids'],device='cuda'))
                r.cache['prompt_embeds']=torch.cat([prefix,f,suffix])
                r.cache.pop('encoder_hidden',None)
                r.cache.pop('mel',None)
        else:
            for r,h in zip(requests,x):r.cache['encoder_hidden']=h.clone()
    @torch.inference_mode()
    def llm_mixed(self,prefill,ongoing):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch,ForwardMode
        runner=self.runner
        requests=[r for r,a,b in prefill]+ongoing
        lengths=[b-a for r,a,b in prefill]+[1]*len(ongoing)
        prefixes=[r.cache['kv_len'] for r in requests]
        embeds=[r.cache['prompt_embeds'][a:b] for r,a,b in prefill]
        ids=[torch.zeros(b-a,device='cuda',dtype=torch.int64) for r,a,b in prefill]
        for r in ongoing:
            token=r.cache['next_token'].reshape(1)
            ids.append(token)
            if prefill:embeds.append(runner.model.model.embed_tokens(token))
        allocated=runner.token_to_kv_pool.alloc(sum(lengths))
        if allocated is None:raise RuntimeError('KV pool exhausted; run is invalid')
        cursor=0;pool_ids=[]
        for r,old,n in zip(requests,prefixes,lengths):
            if 'pool_id' not in r.cache:
                slot=runner.req_to_token_pool.alloc(1)
                if slot is None:raise RuntimeError('request pool exhausted')
                r.cache['pool_id']=slot[0]
            pool_ids.append(r.cache['pool_id'])
            slots=allocated[cursor:cursor+n];cursor+=n
            runner.req_to_token_pool.req_to_token[r.cache['pool_id'],old:old+n]=slots
            r.cache['kv_slots'].append(slots);r.cache['kv_len']=old+n
        lens=torch.tensor(lengths,device='cuda',dtype=torch.int32)
        starts=torch.zeros_like(lens);starts[1:]=lens[:-1].cumsum(0)
        mode=ForwardMode.DECODE if not prefill else ForwardMode.MIXED if ongoing else ForwardMode.EXTEND
        fb=ForwardBatch(forward_mode=mode,
             batch_size=len(requests),input_ids=torch.cat(ids),
             req_pool_indices=torch.tensor(pool_ids,device='cuda',dtype=torch.int32),
             seq_lens=torch.tensor([a+b for a,b in zip(prefixes,lengths)],device='cuda',dtype=torch.int32),
             out_cache_loc=allocated,seq_lens_sum=sum(prefixes)+sum(lengths),
             positions=torch.cat([torch.arange(a,a+b,device='cuda',dtype=torch.int64) for a,b in zip(prefixes,lengths)]),
             extend_num_tokens=sum(lengths),extend_seq_lens=lens,
             extend_prefix_lens=torch.tensor(prefixes,device='cuda',dtype=torch.int32),
             extend_start_loc=starts,extend_seq_lens_cpu=lengths,extend_logprob_start_lens_cpu=[0]*len(requests),
             req_to_token_pool=runner.req_to_token_pool,token_to_kv_pool=runner.token_to_kv_pool,attn_backend=runner.attn_backend)
        if not prefill:
            graph=runner.cuda_graph_runner
            replay=graph is not None and graph.can_run(fb)
            out=runner.forward(fb)
            if replay:
                captured_batch=next(b for b in graph.capture_bs if b>=len(requests))
                out.omni_hidden_states=runner.model.omni_graph_hidden[captured_batch][:len(requests)]
        else:
            runner.attn_backend.init_forward_metadata(fb)
            out=runner.model(fb.input_ids,fb.positions,fb,torch.cat(embeds))
        sampled=out.next_token_logits.argmax(-1)
        hidden=out.omni_hidden_states
        offset=0
        for i,(r,n) in enumerate(zip(requests,lengths)):
            complete=i>=len(prefill) or prefill[i][2]==r.prompt_tokens
            if complete:
                r.cache['next_token']=sampled[i].clone()
                if self.capture_logits:r.cache['last_logits']=out.next_token_logits[i].clone()
                r.cache['hidden_history'].append(hidden[offset+n-1:offset+n].clone())
            offset+=n
    @torch.inference_mode()
    def speech_decode(self,requests):
        predictions=self.decoder([torch.cat(r.cache['hidden_history']) for r in requests])
        # Host transfer is completed before the executor timestamps an emission.
        predictions=predictions.cpu();result=[]
        for r,pred in zip(requests,predictions):
            all_units=collapse_ctc(pred,self.config.unit_vocab_size)
            delta=all_units[r.cache['unit_count']:]
            r.cache['unit_count']=len(all_units)
            result.append({'units':delta,'eos':int(r.cache['next_token']) in self.eos})
        return result
    def synchronize(self):torch.cuda.synchronize()
    def release(self,r):
        if r.cache.get('kv_slots'):self.runner.token_to_kv_pool.free(torch.cat(r.cache['kv_slots']))
        if 'pool_id' in r.cache:self.runner.req_to_token_pool.free(r.cache['pool_id'])
        r.cache.clear()
