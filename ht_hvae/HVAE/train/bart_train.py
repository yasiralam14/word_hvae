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

from utils import (
    save_checkpoint,
    load_checkpoint_from_wandb,
    HP_DICT,
    make_big_batch
)
from train.bart_one_epoch import train_one_epoch

from data import create_dataloaders

wandb.login(key="0ce56922c7ea30310a87d49246b15bc7d7ca9c89")

hyperParams = HP_DICT


wandb.init(
    project="word_hvae_bart_mlpPrior",
    config=hyperParams,
    name = 'mlp_prior'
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
    batch_size=256, 
    shuffle=True,       
    num_workers=4,      
    pin_memory=True     
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=64, 
    shuffle=False       
)



au_batch = make_big_batch(train_loader, num_minibatches=10)


print(f"BOS Token ID (<s>):    {tokenizer.bos_token_id}")
print(f"PAD Token ID (<pad>):  {tokenizer.pad_token_id}")
print(f"EOS Token ID (</s>):   {tokenizer.eos_token_id}")

hyperParams['bart_vocab_size'] = len(tokenizer)
hyperParams['bart_pad_id'] = tokenizer.pad_token_id

WANDB_ARTIFACT_PATH = None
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


special_tokens_set = {'<PAD>', '<BOS>', '<EOS>', '<|endoftext|>'}

if start_epoch < 1:
    print("Freezing decoder and encoder parameters for warmup.")
    for param in decoder_params + encoder_params:
        param.requires_grad = False
else:
    # Ensure they are unfrozen if resuming after epoch 1
    for param in decoder_params + encoder_params:
        param.requires_grad = True

for epoch in range(start_epoch, num_epochs):
    if epoch == 1:
        for param in decoder_params + encoder_params:
            param.requires_grad = True
        
    if epoch >= num_epochs:
        print("Training already completed for this number of epochs.")
        break
    train_one_epoch(inference_net, generative_net, loss_module, train_loader, optimizer, device, epoch, num_epochs, au_batch,scheduler)
    if (epoch + 1 )%1 == 0:
        save_checkpoint(
            inference_net=inference_net,
            generative_net=generative_net,
            optimizer=optimizer,
            epoch=epoch,
            val_loss=0.1,
            scheduler=scheduler,
            is_best=False
        )
    