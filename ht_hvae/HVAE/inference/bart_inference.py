import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import wandb
import pandas as pd
from sklearn.model_selection import train_test_split
from model.bart_encoder import BartVAEEncoder
from model.bart_decoder import BartDirectLatentDecoder
from loss.bart_loss import HT_HVAE_Loss
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.utils.data import TensorDataset, DataLoader
from inference.generate import test_global_usage, generate_latents
import torch.nn.functional as F


from utils import (
    save_checkpoint,
    load_checkpoint_from_wandb,
    HP_DICT,
    make_big_batch,
    reparamaterize
)
from train.bart_one_epoch import train_one_epoch

from data import create_dataloaders

wandb.login(key="0ce56922c7ea30310a87d49246b15bc7d7ca9c89")

hyperParams = HP_DICT


wandb.init(
    project="word_hvae_bart",
    config=hyperParams,
    name = 'kl_loss_standard'
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base")
bart_model = AutoModelForSeq2SeqLM.from_pretrained(
    "facebook/bart-base",
    attn_implementation="sdpa"
)



df = pd.read_parquet("/home/salam4/word_hvae/ht_hvae/HVAE/data/sentences_df.parquet")
def strip_bos_eos(text: str) -> str:
    text = text.replace("<BOS>", "").replace("<EOS>", "")
    text = text.replace("</s>", " [EOS] ").replace("<s>", " [BOS] ")
    return " ".join(text.split()).strip()

df['clean_text'] = df['sentence'].apply(strip_bos_eos)
encodings = tokenizer(
    df['clean_text'].tolist(),
    max_length=50,
    truncation=True,
    padding="max_length",
    return_tensors="pt"
)

input_ids = encodings['input_ids']
attention_mask = encodings['attention_mask']

dataset = TensorDataset(input_ids, attention_mask)
    
train_dataset, val_dataset = train_test_split(dataset, test_size=0.01, random_state=42)

train_loader = DataLoader(
    train_dataset, 
    batch_size=8, 
    shuffle=True,       
    num_workers=4,      
    pin_memory=True     
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=8, 
    shuffle=False       
)



au_batch = make_big_batch(train_loader, num_minibatches=10)


print(f"BOS Token ID (<s>):    {tokenizer.bos_token_id}")
print(f"PAD Token ID (<pad>):  {tokenizer.pad_token_id}")
print(f"EOS Token ID (</s>):   {tokenizer.eos_token_id}")

hyperParams['bart_vocab_size'] = len(tokenizer)
hyperParams['bart_pad_id'] = tokenizer.pad_token_id

WANDB_ARTIFACT_PATH = 'yasir-alam14/word_hvae_bart/hvae-model:v7'
RESUME_TRAINING = True

num_epochs = 10
target_batch_size = train_loader.batch_size 
batch_size = train_loader.batch_size 
accumulation_steps = target_batch_size // batch_size

total_steps = (num_epochs * len(train_loader)) // accumulation_steps

warmup_steps = int(0.1 * total_steps)
decay_steps = total_steps - warmup_steps

print(f"Total Steps: {total_steps} | Warmup Steps: {warmup_steps}")

inference_net = BartVAEEncoder(bart_model,hyperParams).to(device)
generative_net = BartDirectLatentDecoder(bart_model,hyperParams).to(device)
loss_module = HT_HVAE_Loss(hyperParams).to(device)


LR_decoder = 2e-5 
LR_ecoder = 2e-5
LR_REST = 1e-4 

decoder_params = list(generative_net.decoder.parameters()) + list(generative_net.lm_head.parameters())
decoder_ids = set(map(id, decoder_params))


encoder_params = [
    p for p in inference_net.encoder.parameters() 
    if id(p) not in decoder_ids
]

assigned_ids = decoder_ids | set(map(id, encoder_params))
scratch_params = []

for model in [inference_net, generative_net]:
    for param in model.parameters():
        if id(param) not in assigned_ids:
            scratch_params.append(param)
            assigned_ids.add(id(param)) 

optimizer = torch.optim.AdamW([
    {'params': decoder_params, 'lr': LR_decoder, 'weight_decay': 0.0},
    {'params': encoder_params, 'lr': LR_ecoder, 'weight_decay': 0.0},
    {'params': scratch_params, 'lr': LR_REST, 'weight_decay': 0.00}
])



scheduler_warmup = LinearLR(
    optimizer,
    start_factor=0.01,
    end_factor=1.0,
    total_iters=warmup_steps
)


scheduler_decay = CosineAnnealingLR(
    optimizer,
    T_max=decay_steps,
    eta_min=1e-6
)

scheduler = SequentialLR(
    optimizer,
    schedulers=[scheduler_warmup, scheduler_decay],
    milestones=[warmup_steps]
)

start_epoch = 0

if RESUME_TRAINING and WANDB_ARTIFACT_PATH:
    if wandb.run is None:
        wandb.init(project="my_project", resume="allow")

    start_epoch = load_checkpoint_from_wandb(
        artifact_path=WANDB_ARTIFACT_PATH,
        inference_net=inference_net,
        generative_net=generative_net,
        optimizer=optimizer,
        scheduler=scheduler
    )


first_train_batch = next(iter(train_loader))
first_valid_batch = next(iter(val_loader))

input_ids = first_train_batch[0].to(device)
word_mask = first_train_batch[1].to(device)



mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(input_ids, word_mask)

test_zt = mu_t_q[0].unsqueeze(0)
test_zi = mu_i_q[0].unsqueeze(0)
test_ids = input_ids[0].unsqueeze(0)
test_mask = word_mask[0].unsqueeze(0)

print(test_zt.shape)
print(test_zi.shape)
print(test_ids.shape)

predicted_ids, _ = generative_net.generate(test_zt, test_zi, tokenizer, max_gen_len=50, z_mask=test_mask)


print("For Training")
print("real text")
real_text = tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)


print("For Valid")

input_ids = first_valid_batch[0].to(device)
word_mask = first_valid_batch[1].to(device)


mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(input_ids, word_mask)

test_zt = mu_t_q[0].unsqueeze(0)
test_zi = mu_i_q[0].unsqueeze(0)
test_ids = input_ids[0].unsqueeze(0)
test_mask = word_mask[0].unsqueeze(0)

predicted_ids, _ = generative_net.generate(test_zt, test_zi, tokenizer, max_gen_len=50, z_mask=test_mask)


print("real text")
real_text = tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)



print("For shuffled zt")

first_train_batch = next(iter(train_loader))
first_valid_batch = next(iter(val_loader))

input_ids = first_train_batch[0].to(device)
word_mask = first_train_batch[1].to(device)



mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(input_ids, word_mask)

test_zt = mu_t_q[2].unsqueeze(0)
test_zi = mu_i_q[0].unsqueeze(0)
test_ids = input_ids[0].unsqueeze(0)
test_mask = word_mask[0].unsqueeze(0)

predicted_ids, _ = generative_net.generate(test_zt, test_zi, tokenizer, max_gen_len=50, z_mask=test_mask)


print("real text")
real_text = tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)


print("Testing generation")

zt1,zi1, zt2, zi2 = test_global_usage(generative_net.prior, test_zt, test_zi, seq_len = 50)
predicted_ids1, _ = generative_net.generate(zt1, zi1, tokenizer, max_gen_len=50)
predicted_ids2, _ = generative_net.generate(zt2, zi2, tokenizer, max_gen_len=50)

decoded_text1 = tokenizer.batch_decode(predicted_ids1, skip_special_tokens=True)
decoded_text2 = tokenizer.batch_decode(predicted_ids2, skip_special_tokens=True)

print(decoded_text1)
print(decoded_text2)


print("Reconstruction with reparamaterize")

input_ids = first_train_batch[0].to(device)
word_mask = first_train_batch[1].to(device)


mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(input_ids, word_mask)

z_t = reparamaterize(mu_t_q, sigma2_t_q)
z_i_samples = reparamaterize(mu_i_q, sigma2_i_q)

test_zt = z_t[0].unsqueeze(0)
test_zi = z_i_samples[0].unsqueeze(0)
test_ids = input_ids[0].unsqueeze(0)
test_mask = word_mask[0].unsqueeze(0)

predicted_ids, _ = generative_net.generate(test_zt, test_zi, tokenizer, max_gen_len=50, z_mask=test_mask)


print("real text")
real_text = tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)

print("testing prior network")


input_ids = first_train_batch[0].to(device)
word_mask = first_train_batch[1].to(device)


mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(input_ids, word_mask)

z_t = reparamaterize(mu_t_q, sigma2_t_q)
z_i_samples = reparamaterize(mu_i_q, sigma2_i_q)

test_zt = z_t[0].unsqueeze(0)
test_zi = z_i_samples[0].unsqueeze(0)
test_ids = input_ids[0].unsqueeze(0)
test_mask = word_mask[0].unsqueeze(0)

z_global, z_local = generate_latents(generative_net.prior, seq_len = 50, z_global=test_zt, device=device, batch_size=1)

predicted_ids1, _ = generative_net.generate(z_global, z_local, tokenizer, max_gen_len=50)


print("real text")
real_text = tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = tokenizer.batch_decode(predicted_ids1, skip_special_tokens=True)
print(decoded_text)


print("Testing free hand generation")

z_global, z_local = generate_latents(generative_net.prior, seq_len = 50, z_global=None, device=device, batch_size=1)

predicted_ids1, generation_logits = generative_net.generate(z_global, z_local, tokenizer, max_gen_len=50)


probs = F.softmax(generation_logits, dim=-1)

# Calculate Entropy: -sum(p * log(p))
# Add 1e-9 to avoid log(0)
entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)

# Get the average entropy for the sentence
avg_entropy = entropy.mean().item()

# Get the probability of the chosen token (Confidence)
max_probs, _ = torch.max(probs, dim=-1)
avg_confidence = max_probs.mean().item()

print(f"Average Entropy: {avg_entropy:.4f}")
print(f"Average Confidence: {avg_confidence:.4f}")



print("predicted text")
decoded_text = tokenizer.batch_decode(predicted_ids1, skip_special_tokens=True)
print(decoded_text)


print("Testing prior and posterior directions")

input_ids = first_train_batch[0].to(device)
word_mask = first_train_batch[1].to(device)


mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(input_ids, word_mask)

z_t = reparamaterize(mu_t_q, sigma2_t_q)
z_i_samples = reparamaterize(mu_i_q, sigma2_i_q)

test_zt = z_t[0].unsqueeze(0)
test_zi = z_i_samples[0].unsqueeze(0)
test_ids = input_ids[0].unsqueeze(0)
test_mask = word_mask[0].unsqueeze(0)

seq_len = test_zi.shape[1]

z_global, z_local = generate_latents(generative_net.prior, seq_len = seq_len, z_global=None, device=device, batch_size=1)

zt_post = test_zt
zt_prior = z_global

zi_post = test_zi
zi_prior = z_local

zt_post_norm = torch.nn.functional.normalize(zt_post, p=2, dim=-1)
zt_prior_norm = torch.nn.functional.normalize(zt_prior, p=2, dim=-1)

cosine_sim = (zt_post_norm * zt_prior_norm).sum(dim=-1).mean()
print(f"Cosine Similarity Global latents: {cosine_sim.item()}")

zi_post_norm = torch.nn.functional.normalize(zi_post, p=2, dim=-1)
zi_prior_norm = torch.nn.functional.normalize(zi_prior, p=2, dim=-1)

cosine_sim = (zi_post_norm * zi_prior_norm).sum(dim=-1).mean()
print(f"Cosine Similarity Local latents: {cosine_sim.item()}")


# 1. Get Posterior Global from the specific input
test_zt = z_t[0].unsqueeze(0) 

# 2. Force the Generator to use THIS specific Global Latent
# (Do NOT pass None, pass the posterior vector)
z_global_fixed, z_local_gen = generate_latents(
    generative_net.prior, 
    seq_len=seq_len, 
    z_global=test_zt,  # <--- CRITICAL CHANGE
    device=device, 
    batch_size=1
)

# 3. Now Compare Local Latents
zi_post = test_zi
zi_prior = z_local_gen

zi_post_norm = torch.nn.functional.normalize(zi_post, p=2, dim=-1)
zi_prior_norm = torch.nn.functional.normalize(zi_prior, p=2, dim=-1)

cosine_sim_local = (zi_post_norm * zi_prior_norm).sum(dim=-1).mean()
print(f"Corrected Local Cosine Similarity: {cosine_sim_local.item()}")




