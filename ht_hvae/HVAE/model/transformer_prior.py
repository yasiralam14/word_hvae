import torch
import torch.nn as nn
import math

class TransformerPriorNetwork(nn.Module):
    def __init__(self, global_dim, local_dim, hidden_dim, nhead=4, num_layers=1, max_len=512, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.sos_token = nn.Parameter(torch.randn(1, 1, local_dim))

        self.input_proj = nn.Linear(global_dim + local_dim, hidden_dim)

        self.pos_encoder = PositionalEncoding(hidden_dim, max_len, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim * 4, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.mu_head = nn.Linear(hidden_dim, local_dim)
        self.logvar_head = nn.Linear(hidden_dim, local_dim)

    def forward(self, z_global, z_local):
        """
        Args:
            z_global: (Batch, global_dim)
            z_local:  (Batch, seq_len, local_dim) - The target latents
        Returns:
            mu:       (Batch, seq_len, local_dim)
            sigma2:   (Batch, seq_len, local_dim)
        """
        B, T, _ = z_local.shape
      
        sos_expanded = self.sos_token.expand(B, -1, -1)
        z_local_shifted = torch.cat([sos_expanded, z_local[:, :-1, :]], dim=1) 

        z_global_expanded = z_global.unsqueeze(1).expand(-1, T, -1)
        try:
            network_input = torch.cat([z_global_expanded, z_local_shifted], dim=-1)
        except RuntimeError as e:
            print("\n---------------- CRASH DETECTED ----------------")
            print(f"Iteration Failed.")
            print(f"z_local shape (Batch, Seq, Dim): {z_local.shape}")
            print(f"z_global raw shape: {z_global.shape}")
            print(f"z_global_expanded shape: {z_global_expanded.shape}")
            print(f"z_local_shifted shape: {z_local_shifted.shape}")
            print(f"Attempting to cat dim=-1. Mismatch is likely in dim 0 or 1.")
            print("------------------------------------------------\n")
            raise e
        
        src = self.input_proj(network_input) * math.sqrt(self.hidden_dim)
        src = self.pos_encoder(src)

        mask = nn.Transformer.generate_square_subsequent_mask(T).to(src.device)
        
        output = self.transformer(src, mask=mask, is_causal=True)

        mu = self.mu_head(output)
        logvar = self.logvar_head(output)
        
        sigma2 = torch.exp(logvar)

        return mu, sigma2

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)