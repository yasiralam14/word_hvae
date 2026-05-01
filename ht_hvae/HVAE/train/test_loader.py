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
    batch_size=128, 
    shuffle=True,       
    num_workers=4,      
    pin_memory=True     
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=64, 
    shuffle=False       
)

print("--- Debugging DataLoader Shapes ---")
for i, (b_input_ids, b_attn_mask) in enumerate(train_loader):
    # Print only if shape is NOT 128 (to reduce spam) or periodically
    if b_input_ids.shape[0] != 128:
        print(f"⚠️ ANOMALY FOUND at Batch {i}: {b_input_ids.shape}")
    elif i % 1000 == 0:
        print(f"Batch {i}: {b_input_ids.shape} (Normal)")

print("--- DataLoader Check Complete ---")
# exit() # Uncomment this if you want to stop here and not start training