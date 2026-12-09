"""Real-weight checks against the official CTC source and Hugging Face Llama."""
import argparse,ast,copy,gc,hashlib,json,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig,LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from vollm.guard import require_gpu_job
from vollm.native_backend import SGLangOmniBackend


def main():
    p=argparse.ArgumentParser();p.add_argument('--audio',default='upstream/llama-omni/omni_speech/infer/examples/question_wav/helpful_base_1.wav');p.add_argument('--out',default='artifacts/backend-validation.json');a=p.parse_args()
    require_gpu_job();torch.set_num_threads(4)
    b=SGLangOmniBackend();b.capture_logits=True
    full=b.make_request('full',0,a.audio);partial=b.make_request('partial',0,a.audio)
    with torch.inference_mode():
        b.encode([full],0,32);b.encode([partial],0,13);b.encode([partial],13,32)
        torch.testing.assert_close(full.cache['prompt_embeds'],partial.cache['prompt_embeds'],rtol=1e-3,atol=2e-3)
        embeds=full.cache['prompt_embeds'].clone()
        n=full.prompt_tokens;cut=n//2
        b.llm_mixed([(full,0,n)],[])
        b.llm_mixed([(partial,0,cut)],[]);b.llm_mixed([(partial,cut,n)],[])
        torch.testing.assert_close(full.cache['last_logits'],partial.cache['last_logits'],rtol=1e-2,atol=.1)
        if int(full.cache['next_token'])!=int(partial.cache['next_token']):raise RuntimeError('Chunking changed greedy next token')
        native_logits=full.cache['last_logits'].clone();native_hidden=full.cache['hidden_history'][0].clone()
        model_path=Path(b.path)
        # Mixed prefill + decode must also agree with separate native runs.
        new=b.make_request('new',0,a.audio);separate=b.make_request('separate',0,a.audio)
        b.encode([new,separate],0,32)
        b.llm_mixed([(new,0,n)],[full]);b.llm_mixed([(separate,0,n)],[]);b.llm_mixed([],[partial])
        torch.testing.assert_close(full.cache['last_logits'],partial.cache['last_logits'],rtol=1e-2,atol=.1)
        torch.testing.assert_close(new.cache['last_logits'],separate.cache['last_logits'],rtol=1e-2,atol=.1)
        # Batch 5 is padded to batch 8 by SGLang's native graph runner. Verify
        # both greedy logits and CTC hidden histories against eager DECODE.
        graph_requests=[b.make_request(f'graph-{i}',0,a.audio) for i in range(5)]
        eager_requests=[b.make_request(f'eager-{i}',0,a.audio) for i in range(5)]
        b.encode(graph_requests+eager_requests,0,32)
        for group in [graph_requests,eager_requests]:b.llm_mixed([(r,0,r.prompt_tokens) for r in group],[])
        b.llm_mixed([],graph_requests)
        saved_graph=b.runner.cuda_graph_runner
        if saved_graph is None:raise RuntimeError('CUDA graph equivalence requires an active graph runner')
        b.runner.cuda_graph_runner=None
        try:b.llm_mixed([],eager_requests)
        finally:b.runner.cuda_graph_runner=saved_graph
        for graph_request,eager_request in zip(graph_requests,eager_requests):
            torch.testing.assert_close(graph_request.cache['last_logits'],eager_request.cache['last_logits'],rtol=1e-2,atol=.1)
            torch.testing.assert_close(graph_request.cache['hidden_history'][-1],eager_request.cache['hidden_history'][-1],rtol=1e-2,atol=.1)
            if int(graph_request.cache['next_token'])!=int(eager_request.cache['next_token']):raise RuntimeError('CUDA graph changed a greedy token')
            b.release(graph_request);b.release(eager_request)
        # Execute the public project's original CTC class, without its generation import hooks.
        source=Path('upstream/llama-omni/omni_speech/model/speech_generator/speech_generator.py')
        tree=ast.parse(source.read_text());nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))]
        scope=dict(torch=torch,nn=nn,F=F,copy=copy,LlamaDecoderLayer=LlamaDecoderLayer,IGNORE_INDEX=-100)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
        original=scope['SpeechGeneratorCTC'](b.config).eval().cuda().half()
        original.load_state_dict(b.decoder.state_dict(),strict=True)
        histories=[torch.cat(full.cache['hidden_history']),torch.cat(new.cache['hidden_history'])]
        packed=b.decoder(histories)
        for i,h in enumerate(histories):
            expected=original.predict(h)[0]
            if not torch.equal(packed[i,:len(expected)],expected):raise RuntimeError('CTC port differs from the original public implementation')
        del original
        for r in [full,partial,new,separate]:b.release(r)
        del b
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        raw=json.loads((model_path/'config.json').read_text());cfg=LlamaConfig(**raw)
        hf=LlamaForCausalLM.from_pretrained(str(model_path),config=cfg,torch_dtype=torch.float16,attn_implementation='flash_attention_2',low_cpu_mem_usage=False).eval().cuda()
        reference=hf.model(inputs_embeds=embeds[None],use_cache=False,return_dict=True).last_hidden_state[0,-1:]
        logits=hf.lm_head(reference)[0].float()
        torch.testing.assert_close(native_hidden,reference,rtol=1e-2,atol=.1)
        torch.testing.assert_close(native_logits,logits,rtol=1e-2,atol=.1)
        if int(native_logits.argmax())!=int(logits.argmax()):raise RuntimeError('Native greedy token differs from Hugging Face')
    result={'status':'passed','actual_checkpoint':True,'checked':['encoder_layerwise_equivalence','chunked_prefill_equivalence','mixed_batch_equivalence','padded_cuda_graph_logits_and_hidden_equivalence','official_source_ctc_equivalence','huggingface_backbone_equivalence'],'model_revision':'4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8','source_ctc_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'audio_sha256':hashlib.sha256(Path(a.audio).read_bytes()).hexdigest(),'completed_unix':time.time(),'rtol':.01,'atol':.1}
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
