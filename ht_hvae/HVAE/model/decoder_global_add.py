import torch
import torch.nn as nn
from transformers import GPT2Model, GPT2Config
from transformers.cache_utils import DynamicCache
from .mlp_prior import MLPNetworkForPrior
from .transformer_prior import TransformerPriorNetwork
import torch.nn.functional as F

class HT_HVAE_GenerativeNetwork(nn.Module):
    """
    The Hierarchical VAE Generative Network (Decoder) p(x|z).
    Uses GRU for sentence planning and modified GPT-2 for word generation.
    """
    def __init__(self, hyperparams):
        super().__init__()

        self.local_latent_dim = hyperparams['local_latent_dim']
        self.global_latent_dim = hyperparams['global_latent_dim']
        self.d_model = hyperparams['d_model']
        self.gpt2_model_name = hyperparams['gpt2_model_name']
        self.vocab_size = hyperparams['vocab_size']
        self.word_dropout_rate = hyperparams['word_dropout_rate']
        self.mask_token_id = hyperparams.get('mask_token_id')


        self.prior = TransformerPriorNetwork(self.global_latent_dim, self.local_latent_dim, 768)

        config = GPT2Config.from_pretrained(self.gpt2_model_name)
        self.gpt2_model = GPT2Model.from_pretrained(self.gpt2_model_name, config=config)
        self.gpt2_model.resize_token_embeddings(self.vocab_size)
        self.gpt2_hidden_size = self.gpt2_model.config.n_embd

        self.local_latent_gate = nn.Sequential(
                nn.Linear(self.local_latent_dim, 1),
                nn.Sigmoid()
        )
        self.global_latent_gate = nn.Sequential(
                nn.Linear(self.global_latent_dim, 1),
                nn.Sigmoid()
        )
        self.local_latent_to_emb = nn.Linear(self.local_latent_dim, self.gpt2_hidden_size)
        self.global_latent_to_emb = nn.Linear(self.global_latent_dim, self.gpt2_hidden_size)
        self.local_latent_norm = nn.LayerNorm(self.gpt2_hidden_size)
        self.global_latent_norm = nn.LayerNorm(self.gpt2_hidden_size)
        

        self.output_latent_proj = nn.Linear(self.local_latent_dim, self.gpt2_hidden_size)
        self.output_latent_ln = nn.LayerNorm(self.gpt2_hidden_size)

        self.final_linear = nn.Linear(
          self.gpt2_hidden_size * 2, 
          self.vocab_size, 
          bias=False
        )
       
    def forward(self, input_ids, word_mask, zt, zi, mu_i_prior=None, sigma2_i_prior=None):
        
        batch_size, max_words = input_ids.shape
        mu_i_prior, sigma2_i_prior = self.prior(zt, zi)
        
        if self.training and self.word_dropout_rate > 0:
            rand_mask = torch.rand(flat_input_ids.shape, device=input_ids.device)
            flat_word_mask_bool = word_mask.view(-1, max_words).bool()
            drop_mask = (rand_mask < self.word_dropout_rate) & flat_word_mask_bool
            input_ids_for_decoder = flat_input_ids.clone()
            input_ids_for_decoder[drop_mask] = self.mask_token_id
        else:
            input_ids_for_decoder = input_ids

        tok_emb = self.gpt2_model.wte(input_ids_for_decoder)
        local_emb = self.local_latent_norm(self.local_latent_to_emb(zi))
        global_emb = self.global_latent_norm(self.global_latent_to_emb(zt))
        local_gate = self.local_latent_gate(zi)
        global_gate = self.global_latent_gate(zt)
        
        gated_local = local_gate * local_emb
        gated_local_padded = F.pad(gated_local, (0, 0, 0, 1))
        tok_emb = tok_emb + (global_gate * global_emb).unsqueeze(1) + gated_local_padded


        out = self.gpt2_model(
            inputs_embeds=tok_emb,
            attention_mask=word_mask,
        )

        text_hidden_states = out.last_hidden_state

        latent_feat = self.output_latent_ln(self.output_latent_proj(zi))
        
        latent_feat_padded = F.pad(latent_feat, (0, 0, 0, 1))

        combined_features = torch.cat([text_hidden_states, latent_feat_padded], dim=-1)
        reconstruction_logits = self.final_linear(combined_features)


        return reconstruction_logits, mu_i_prior, sigma2_i_prior
    
    @torch.no_grad()
    def generate(self, zt, zi, bos_token_id, eos_token_id, max_length=None, temperature=1.0, top_k=50):
        """
        Auto-regressive generation using global (zt) and local (zi) latents.
        
        Args:
            zt: Global latent (Batch, 64) - for the sentence
            zi: Local latents (Batch, Max_Seq, 32) - one per word
            bos_token_id: The ID of the beginning-of-sentence token
            max_length: Maximum length to generate (defaults to zi.shape[1])
        """
        self.eval()
        
        if max_length is None:
            max_length = zi.shape[1]
            
        batch_size = zt.shape[0]
        device = zt.device
        
        input_ids = torch.tensor([[bos_token_id]] * batch_size, dtype=torch.long, device=device)
        
        global_emb = self.global_latent_norm(self.global_latent_to_emb(zt))
        global_gate = self.global_latent_gate(zt)
        weighted_global = (global_gate * global_emb).unsqueeze(1)

        for _ in range(max_length):
            current_seq_len = input_ids.shape[1]
            
            if current_seq_len > zi.shape[1]:
                break

            tok_emb = self.gpt2_model.wte(input_ids) 
            current_zi = zi[:, :current_seq_len, :]
            
            local_emb = self.local_latent_norm(self.local_latent_to_emb(current_zi))
            local_gate = self.local_latent_gate(current_zi)
            weighted_local = local_gate * local_emb 
            combined_emb = tok_emb + weighted_global + weighted_local
            out = self.gpt2_model(inputs_embeds=combined_emb)
            text_hidden_states = out.last_hidden_state 

            latent_feat = self.output_latent_ln(self.output_latent_proj(current_zi))
            combined_features = torch.cat([text_hidden_states, latent_feat], dim=-1)
            
            logits = self.final_linear(combined_features)
 
            next_token_logits = logits[:, -1, :] 
            
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = -float('Inf')
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)

            input_ids = torch.cat([input_ids, next_token], dim=1)
            if next_token.item() == eos_token_id: break

        return input_ids

    