"""LLaMA-Omni speech modules, matching ICTNLP's public architecture.

Projector and CTC execution follow ictnlp/LLaMA-Omni (Apache-2.0).
Whisper weights are already embedded in the complete Omni checkpoint.
"""
import copy
import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

class Projector(nn.Module):
    def __init__(self,config):
        super().__init__();self.k=config.speech_encoder_ds_rate
        self.linear1=nn.Linear(config.speech_encoder_hidden_size*self.k,2048)
        self.relu=nn.ReLU();self.linear2=nn.Linear(2048,config.hidden_size)
    def forward(self,x):
        n=x.shape[1]//self.k
        return self.linear2(self.relu(self.linear1(x[:,:n*self.k].reshape(x.shape[0],n,-1))))

class SpeechDecoder(nn.Module):
    def __init__(self,config):
        super().__init__()
        n_layers,n_dims,n_heads,n_inter=map(int,config.ctc_decoder_config.strip('()').split(','))
        cfg=copy.deepcopy(config);cfg.hidden_size=n_dims;cfg.num_hidden_layers=n_layers
        cfg.num_attention_heads=n_heads;cfg.num_key_value_heads=n_heads;cfg.intermediate_size=n_inter
        cfg._attn_implementation='flash_attention_2'
        self.input_proj=nn.Linear(config.hidden_size,n_dims)
        self.layers=nn.ModuleList([LlamaDecoderLayer(cfg,i) for i in range(n_layers)])
        self.output_proj=nn.Linear(n_dims,config.unit_vocab_size+1)
        self.factor=config.ctc_upsample_factor;self.blank=config.unit_vocab_size
    def forward(self,histories):
        lengths=[h.shape[0]*self.factor for h in histories]
        hidden=nn.utils.rnn.pad_sequence([h.repeat_interleave(self.factor,dim=0) for h in histories],batch_first=True)
        pos=torch.arange(hidden.shape[1],device=hidden.device)[None,:].expand(len(histories),-1)
        mask=pos<torch.tensor(lengths,device=hidden.device)[:,None]
        hidden=self.input_proj(hidden)
        for layer in self.layers:
            hidden=layer(hidden,attention_mask=mask,position_ids=pos)[0]
        logits=self.output_proj(hidden)
        preds=torch.nn.functional.log_softmax(logits.float(),dim=-1).argmax(-1)
        preds=preds.masked_fill(~mask,self.blank)
        return preds

def collapse_ctc(tokens,blank):
    if hasattr(tokens,'tolist'):tokens=tokens.tolist()
    return [v for i,v in enumerate(tokens) if v!=blank and (i==0 or v!=tokens[i-1])]

def replace_whisper_layernorm(module):
    from whisper.model import LayerNorm
    for name,child in module.named_children():
        if isinstance(child,LayerNorm):
            new=nn.LayerNorm(child.normalized_shape,eps=child.eps,elementwise_affine=child.elementwise_affine)
            new.load_state_dict(child.state_dict());setattr(module,name,new)
        else:replace_whisper_layernorm(child)
