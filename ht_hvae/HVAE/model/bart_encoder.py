import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import MLPNetwork


class BartVAEEncoder(nn.Module):
    def __init__(self, bart_model, hyperparams):
        super().__init__()
        
        self.encoder = bart_model.get_encoder()
        self.d_model = bart_model.config.d_model
        
        self.global_latent_dim = hyperparams['global_latent_dim']
        self.local_latent_dim = hyperparams['local_latent_dim']
        self.eos_token_id = bart_model.config.eos_token_id
        
        self.mlp_global = MLPNetwork(self.d_model, self.global_latent_dim)
        self.mlp_local = MLPNetwork(self.d_model, self.local_latent_dim)


    def forward(self, input_ids, attention_mask):
        
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        hidden_states = encoder_outputs.last_hidden_state
        
        eos_mask = input_ids.eq(self.eos_token_id)
        
        global_hidden_state = hidden_states[eos_mask, :] 
        
        mu_t, sigma2_t = self.mlp_global(global_hidden_state)
        mu_local, sigma2_local = self.mlp_local(hidden_states)
    
        
        return mu_t, sigma2_t, mu_local, sigma2_local