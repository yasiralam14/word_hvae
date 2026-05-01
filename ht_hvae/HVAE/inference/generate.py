import torch

def test_global_usage(prior_model, mu_t_q, mu_i_q, seq_len = 50):
    """
    Args:
        prior_model: Your trained TransformerPriorNetwork
        mu_t_q: Shape (Batch, Global_Dim) - used only for reference shape
        mu_i_q: Shape (Batch, Seq_Len, Local_Dim) - used only for reference shape
    """
    prior_model.eval()
    
    batch_size = mu_t_q.shape[0]
    global_dim = mu_t_q.shape[1]
    seq_len = mu_i_q.shape[1]
    local_dim = mu_i_q.shape[2]
    device = mu_t_q.device

    print(f"Test Config: Batch={batch_size}, Seq_Len={seq_len}, Global_Dim={global_dim}")

    z_global_1 = torch.randn(batch_size, global_dim, device=device)
    z_global_2 = torch.randn(batch_size, global_dim, device=device)
    gen_seq_1 = []
    gen_seq_2 = []

    with torch.no_grad():
        for t in range(seq_len):
            if t == 0:
                inp_1 = torch.zeros(batch_size, 1, local_dim, device=device)
                inp_2 = torch.zeros(batch_size, 1, local_dim, device=device)
            else:
                current_hist_1 = torch.stack(gen_seq_1, dim=1)
                dummy_1 = torch.zeros(batch_size, 1, local_dim, device=device)
                inp_1 = torch.cat([current_hist_1, dummy_1], dim=1)

                current_hist_2 = torch.stack(gen_seq_2, dim=1)
                dummy_2 = torch.zeros(batch_size, 1, local_dim, device=device)
                inp_2 = torch.cat([current_hist_2, dummy_2], dim=1)

            mu_out_1, _ = prior_model(z_global_1, inp_1)
            next_z_1 = mu_out_1[:, -1, :] 
            gen_seq_1.append(next_z_1)

            mu_out_2, _ = prior_model(z_global_2, inp_2)
            next_z_2 = mu_out_2[:, -1, :] 
            gen_seq_2.append(next_z_2)

    locals_1 = torch.stack(gen_seq_1, dim=1)
    locals_2 = torch.stack(gen_seq_2, dim=1)

    diff = (locals_1 - locals_2).abs().mean()
    print(f"\n--- Global Usage Test Results ---")
    print(f"Mean Absolute Difference between generated sequences: {diff.item():.6f}")
    
    if diff.item() > 1e-4:
        print("SUCCESS: The generated locals are different. The Prior is using the Global Latent.")
    else:
        print("FAILURE: The generated locals are identical. The Prior is IGNORING the Global Latent (Posterior Collapse).")
    
    return z_global_1, locals_1, z_global_2, locals_2



def generate_latents(prior_net, seq_len, z_global=None, device='cpu', batch_size=1):
    """
    Auto-regressively generates local latents given a prior network.
    
    Args:
        prior_net: Instance of TransformerPriorNetwork.
        seq_len: Integer length of sequence to generate.
        z_global: Optional (Batch, global_dim) tensor. If None, samples from N(0,1).
        device: Device to run generation on.
        batch_size: Used only if z_global is None.
    
    Returns:
        z_global: (Batch, global_dim)
        z_local:  (Batch, seq_len, local_dim)
    """
    prior_net.eval()
    prior_net.to(device)
    
    local_dim = prior_net.mu_head.out_features
    
    with torch.no_grad():
        if z_global is None:
            global_dim = prior_net.input_proj.in_features - local_dim
            z_global = torch.randn(batch_size, global_dim, device=device)
        else:
            z_global = z_global.to(device)
            batch_size = z_global.shape[0]

        generated_latents = []
        
        for t in range(seq_len):
            if t == 0:
                current_input = torch.zeros(batch_size, 1, local_dim, device=device)
            else:
                past_z = torch.stack(generated_latents, dim=1)
                dummy = torch.zeros(batch_size, 1, local_dim, device=device)
                current_input = torch.cat([past_z, dummy], dim=1)
            
            mu, sigma2 = prior_net(z_global, current_input)
            
            mu_t = mu[:, -1, :]
            sigma_t = torch.sqrt(sigma2[:, -1, :])
            
            z_t = mu_t + sigma_t * torch.randn_like(mu_t)
            generated_latents.append(z_t)

        z_local = torch.stack(generated_latents, dim=1)
        
    return z_global, z_local