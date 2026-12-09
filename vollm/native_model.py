"""SGLang 0.3.4.post2 Llama backbone port exposing hidden states for CTC.

Uses SGLang's Llama implementation (Apache-2.0), preserving its paged KV,
FlashInfer attention and packed mixed-prefill execution.
"""
from transformers import AutoConfig,LlamaConfig
import torch
from sglang.srt.models.llama import LlamaForCausalLM

class OmniSpeech2SConfig(LlamaConfig):
    model_type='omni_speech2s_llama'
AutoConfig.register('omni_speech2s_llama',OmniSpeech2SConfig,exist_ok=True)

class OmniSpeech2SLlamaForCausalLM(LlamaForCausalLM):
    def forward(self,input_ids,positions,forward_batch,input_embeds=None):
        hidden=self.model(input_ids,positions,forward_batch,input_embeds)
        output=self.logits_processor(input_ids,hidden,self.lm_head.weight,forward_batch)
        output.omni_hidden_states=hidden
        # SGLang 0.3.4's graph runner retains logits only. Retain each captured
        # hidden-state buffer too, so CTC consumes the actual replay result.
        if forward_batch.forward_mode.is_decode() and torch.cuda.is_current_stream_capturing():
            if not hasattr(self,'omni_graph_hidden'):self.omni_graph_hidden={}
            self.omni_graph_hidden[forward_batch.batch_size]=hidden
        return output
    def load_weights(self,weights):
        return super().load_weights((name,value) for name,value in weights if not name.startswith(('model.speech_encoder.','model.speech_projector.','speech_generator.')))

EntryClass=OmniSpeech2SLlamaForCausalLM
