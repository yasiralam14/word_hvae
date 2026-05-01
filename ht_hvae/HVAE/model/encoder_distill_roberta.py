import torch
import torch.nn as nn
from transformers import AutoModel
from .mlp import MLPNetwork

class HT_HVAE_InferenceNetwork(nn.Module):
    """
    The Hierarchical Transformer Encoder (Inference Network) q(z|x).
    Now uses pre-trained DistilRoBERTa for word-level encoding.
    """
    def __init__(self, hyperparams):
        super().__init__()

        self.local_latent_dim = hyperparams['local_latent_dim']
        self.global_latent_dim = hyperparams['global_latent_dim']       
        self.word_encoder = AutoModel.from_pretrained("distilroberta-base")        
        self.distilroberta_dim = 768
        self.mlp_global = MLPNetwork(self.distilroberta_dim, self.global_latent_dim)
        self.mlp_local = MLPNetwork(self.distilroberta_dim, self.local_latent_dim)

    def forward(self, input_ids, word_mask):
        """
        Args:
            input_ids: (batch_size, MAX_WORDS) -> Tokenized with DistilRoBERTa tokenizer
            word_mask: (batch_size, MAX_WORDS) -> 1 for real tokens, 0 for pad
        """
        batch_size, max_words = input_ids.shape

        outputs = self.word_encoder(
            input_ids=input_ids,
            attention_mask=word_mask
        )
        sequence_output = outputs.last_hidden_state
        cls_vectors = sequence_output[:, 0, :] 
        mu_t, sigma2_t = self.mlp_global(cls_vectors)
        
        content_vectors = sequence_output[:, 1:, :]
        
        mu_local, sigma2_local = self.mlp_local(content_vectors)
        return mu_t, sigma2_t, mu_local, sigma2_local