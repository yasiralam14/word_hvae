import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPNetworkForPrior(nn.Module):
    """
    Optimized Prior Network p(z_i | z_t, z_i-1).
    1. Widened layers (No bottleneck).
    2. Context Dropout (Forces reliance on z_t).
    3. Near-Zero Init (Prevents initial KL explosion).
    """
    def __init__(self, local_latent_dim, global_latent_dim, context_dropout_rate=0):
        super().__init__()
        self.context_dropout_rate = context_dropout_rate

        input_dim = local_latent_dim + global_latent_dim
        hidden_dim = 2*input_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.fc_out = nn.Linear(hidden_dim, 2 * local_latent_dim, bias=False) 

        self.activation = nn.GELU()
        torch.nn.init.normal_(self.fc_out.weight, mean=0.0, std=0.001)
        
        self.sos_token = nn.Parameter(torch.randn(1, 1, local_latent_dim))

    def forward(self, z_t, z_i):
        """
        Args:
            z_t (Tensor): Global latent (B, D_global)
            z_i_minus_1 (Tensor): Previous local latent (B, D_local)
        """
        B, Seq_Len, _ = z_i.shape
        sos_expanded = self.sos_token.expand(B, -1, -1)
        z_i_minus_1 = torch.cat([sos_expanded, z_i[:, :-1, :]], dim=1)
        z_t_expanded = z_t.unsqueeze(1).expand(-1, Seq_Len, -1)
        
        if self.training and self.context_dropout_rate > 0:
            mask_prob = torch.rand(z_t.shape[0], 1, device=z_t.device)
            keep_mask = (mask_prob > self.context_dropout_rate).float()
            z_i_minus_1 = z_i_minus_1 * keep_mask

        h = torch.cat([z_t_expanded, z_i_minus_1], dim=-1)

        x = self.fc1(h)
        x = self.ln1(x)
        x = self.activation(x)

        x = self.fc2(x)
        x = self.ln2(x)
        x = self.activation(x)

        output = self.fc_out(x)

        mu, raw_var_score = output.chunk(2, dim=-1)

        sigma2 = F.softplus(raw_var_score) + 1e-6

        return mu, sigma2
