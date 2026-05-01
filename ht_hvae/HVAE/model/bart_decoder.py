from .transformer_prior import TransformerPriorNetwork
import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp_prior import MLPNetworkForPrior
from .transformer_prior import TransformerPriorNetwork
class BartDirectLatentDecoder(nn.Module):
    def __init__(self, bart_model, hyperparams):
        super().__init__()
        self.decoder = bart_model.model.decoder
        self.lm_head = bart_model.lm_head
        self.d_model = bart_model.config.d_model
        self.local_latent_dim = hyperparams['local_latent_dim']
        self.global_latent_dim = hyperparams['global_latent_dim']
        
        self.feature_projection = nn.Linear(self.local_latent_dim + self.global_latent_dim, self.d_model)
        #self.prior = MLPNetworkForPrior(self.local_latent_dim, self.global_latent_dim)
        self.prior = TransformerPriorNetwork(self.global_latent_dim, self.local_latent_dim, 768)
        

    def forward(self, input_ids, attention_mask, z_global, z_local):
        """
        z_mask: [Batch, 50] <-- This is your 'word_mask' from the encoder side.
                1 = Valid Latent, 0 = Padding/Bad Latent
        """
        batch_size, seq_len, _ = z_local.shape
        mu_i_prior, sigma2_i_prior = self.prior(z_global, z_local) 
        
        z_global_expanded = z_global.unsqueeze(1).expand(-1, seq_len, -1)
        
        z_combined = torch.cat([z_local, z_global_expanded], dim=-1)
        encoder_hidden_states = self.feature_projection(z_combined)
        
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,          
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=attention_mask,          
            use_cache=False
        )
        
        reconstruction_logits = self.lm_head(decoder_outputs.last_hidden_state)
        
        
        return reconstruction_logits, mu_i_prior, sigma2_i_prior
    

    @torch.no_grad()
    def generate(self, z_global, z_local, tokenizer, max_gen_len=50, z_mask=None, device='cuda'):
        """
        Autoregressive generation loop.
        
        Args:
            z_global: [Batch, global_latent_dim]
            z_local: [Batch, max_words, latent_dim]
            z_mask: [Batch, max_words] (Optional mask for z_local, 1=valid, 0=pad)
        """
        self.eval()
        batch_size, seq_len, _ = z_local.shape
        
        z_global_expanded = z_global.unsqueeze(1).expand(-1, seq_len, -1)
        z_combined = torch.cat([z_local, z_global_expanded], dim=-1)
        encoder_hidden_states = self.feature_projection(z_combined)
        
        if z_mask is None:
            encoder_attention_mask = torch.ones((batch_size, seq_len), device=device)
        else:
            encoder_attention_mask = z_mask.to(device)

        input_ids = torch.full(
            (batch_size, 1), 
            tokenizer.bos_token_id, 
            dtype=torch.long, 
            device=device
        )
        
        unfinished_sequences = input_ids.new_ones(batch_size) 
        all_logits = []
        for _ in range(max_gen_len):
            attention_mask = torch.ones_like(input_ids)

            decoder_outputs = self.decoder(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=True 
            )
            next_token_logits = self.lm_head(decoder_outputs.last_hidden_state[:, -1, :])
            all_logits.append(next_token_logits)
            
            next_tokens = torch.argmax(next_token_logits, dim=-1)
            next_tokens = next_tokens * unfinished_sequences + tokenizer.pad_token_id * (1 - unfinished_sequences)
            unfinished_sequences = unfinished_sequences.mul((next_tokens != tokenizer.eos_token_id).long())
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            if unfinished_sequences.max() == 0:
                break
        logits = torch.stack(all_logits, dim=1)           
        return input_ids, logits