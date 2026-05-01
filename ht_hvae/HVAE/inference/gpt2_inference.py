import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import wandb
import pandas as pd
from sklearn.model_selection import train_test_split
from data.create_loaders import DualTokenizerDataset, make_dual_collate_fn
from transformers import AutoTokenizer
from model.encoder_distill_roberta import HT_HVAE_InferenceNetwork
from model.decoder_global_add import HT_HVAE_GenerativeNetwork
from loss import HT_HVAE_Loss
from torch.utils.data import DataLoader

from utils import (
    save_checkpoint,
    load_checkpoint_from_wandb,
    HP_DICT,
    make_big_batch
)
from train.train_one_epoch import train_one_epoch

from data import create_dataloaders

wandb.login(key="0ce56922c7ea30310a87d49246b15bc7d7ca9c89")

hyperParams = HP_DICT


wandb.init(
    project="word_hvae_gpt2",
    config=hyperParams,
    name = 'kl_loss_standard'
)
dec_tokenizer = AutoTokenizer.from_pretrained('gpt2')
enc_tokenizer = AutoTokenizer.from_pretrained('distilroberta-base')

special_tokens_dict = {
    "bos_token": "<BOS>",          
    "pad_token": "<PAD>",         
    "additional_special_tokens": ["<MASK>"],
}

num_added = dec_tokenizer.add_special_tokens(special_tokens_dict)

pad_idx = dec_tokenizer.pad_token_id                 
bos_idx = dec_tokenizer.bos_token_id                 
eos_id = dec_tokenizer.eos_token_id 

mask_idx = dec_tokenizer.convert_tokens_to_ids("<MASK>")

new_vocab_size = len(dec_tokenizer)

print(f"New Vocab Size: {new_vocab_size}")
print(f"PAD ID: {pad_idx} | BOS ID: {bos_idx}")
print(f"EOS ID: {eos_id}")
print(f"MASK ID: {mask_idx}") 

hyperParams['vocab_size'] = new_vocab_size
hyperParams['pad_index'] = pad_idx
hyperParams['bos_index'] = bos_idx
hyperParams['eos_id'] = eos_id  
hyperParams['mask_token_id'] = mask_idx


df = pd.read_parquet("/home/salam4/word_hvae/ht_hvae/HVAE/data/sentences_df.parquet")
texts = df["sentence"].astype(str).tolist() 

    
dataset = DualTokenizerDataset(texts, enc_tokenizer, dec_tokenizer)
train_df, valid_df = train_test_split(dataset, test_size=0.01, random_state=42)
collate_fn = make_dual_collate_fn(enc_tokenizer, dec_tokenizer, max_length=50)
train_loader = DataLoader(train_df, batch_size=8, shuffle=True, collate_fn=collate_fn)
valid_loader = DataLoader(valid_df, batch_size=8, shuffle=True, collate_fn=collate_fn)


au_batch = make_big_batch(train_loader, num_minibatches=10)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

WANDB_ARTIFACT_PATH = 'yasir-alam14/word_hvae_gpt2/hvae-model:v5'
RESUME_TRAINING = True

num_epochs = 10
target_batch_size = train_loader.batch_size 
batch_size = train_loader.batch_size 
accumulation_steps = target_batch_size // batch_size

total_steps = (num_epochs * len(train_loader)) // accumulation_steps

warmup_steps = int(0.1 * total_steps)
decay_steps = total_steps - warmup_steps

print(f"Total Steps: {total_steps} | Warmup Steps: {warmup_steps}")

inference_net = HT_HVAE_InferenceNetwork(hyperParams).to(device)
generative_net = HT_HVAE_GenerativeNetwork(hyperParams).to(device)
loss_module = HT_HVAE_Loss(hyperParams).to(device)


LR_GPT2 = 2e-5 
LR_BERT = 2e-5
LR_REST = 1e-4 

gpt2_params = list(generative_net.gpt2_model.parameters())
distilbert_params = list(inference_net.word_encoder.parameters())


assigned_ids = set(map(id, gpt2_params + distilbert_params))
scratch_params = []

for model in [inference_net, generative_net]:
    for param in model.parameters():
        if id(param) not in assigned_ids:
            scratch_params.append(param)

optimizer = torch.optim.AdamW([
    {'params': gpt2_params, 'lr': LR_GPT2, 'weight_decay': 0.0},
    {'params': distilbert_params, 'lr': LR_BERT, 'weight_decay': 0.0},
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
first_valid_batch = next(iter(valid_loader))

dec_input_ids = first_train_batch[0].to(device)
dec_word_mask = first_train_batch[1].to(device)
enc_input_ids = first_train_batch[2].to(device)
enc_word_mask = first_train_batch[3].to(device)



mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(enc_input_ids, enc_word_mask)

test_zt = mu_t_q[0].unsqueeze(0)
test_zi = mu_i_q[0].unsqueeze(0)
test_ids = dec_input_ids[0].unsqueeze(0)

predicted_ids = generative_net.generate(test_zt, test_zi, dec_tokenizer.bos_token_id, dec_tokenizer.eos_token_id)


print("For Training")
print("real text")
real_text = dec_tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = dec_tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)


print("For Valid")

dec_input_ids = first_valid_batch[0].to(device)
dec_word_mask = first_valid_batch[1].to(device)
enc_input_ids = first_valid_batch[2].to(device)
enc_word_mask = first_valid_batch[3].to(device)



mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(enc_input_ids, enc_word_mask)

test_zt = mu_t_q[0].unsqueeze(0)
test_zi = mu_i_q[0].unsqueeze(0)
test_ids = dec_input_ids[0].unsqueeze(0)

predicted_ids = generative_net.generate(test_zt, test_zi, dec_tokenizer.bos_token_id, dec_tokenizer.eos_token_id)


print("real text")
real_text = dec_tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = dec_tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)



print("For shuffled zt")

first_train_batch = next(iter(train_loader))
first_valid_batch = next(iter(valid_loader))

dec_input_ids = first_train_batch[0].to(device)
dec_word_mask = first_train_batch[1].to(device)
enc_input_ids = first_train_batch[2].to(device)
enc_word_mask = first_train_batch[3].to(device)



mu_t_q, sigma2_t_q, mu_i_q, sigma2_i_q = inference_net(enc_input_ids, enc_word_mask)

test_zt = mu_t_q[2].unsqueeze(0)
test_zi = mu_i_q[0].unsqueeze(0)
test_ids = dec_input_ids[0].unsqueeze(0)

predicted_ids = generative_net.generate(test_zt, test_zi, dec_tokenizer.bos_token_id, dec_tokenizer.eos_token_id)


print("real text")
real_text = dec_tokenizer.batch_decode(test_ids, skip_special_tokens=True)
print(real_text)
print("predicted text")
decoded_text = dec_tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
print(decoded_text)
