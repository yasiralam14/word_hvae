import re
import torch
from torch.utils.data import Dataset, DataLoader

BOS_EOS_RE = re.compile(r"</?BOS>|</?EOS>")  # matches <BOS>, <EOS> (and </BOS> </EOS> if any)

def strip_bos_eos(text: str) -> str:
    # remove literal markers and clean spacing
    text = text.replace("<BOS>", "").replace("<EOS>", "")
    return " ".join(text.split()).strip()

class DualTokenizerDataset(Dataset):
    """
    Each item is a raw string like:
    "<BOS>We discuss ... region.<EOS>"
    """
    def __init__(self, texts, enc_tok, dec_tok):
        self.texts = texts
        self.enc_tok = enc_tok
        self.dec_tok = dec_tok

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        raw = self.texts[idx]
        enc_text = strip_bos_eos(raw)  # BERT shouldn't see <BOS>/<EOS>
        dec_text = raw                 # GPT-2 should see them as tokens

        return {
            "enc_text": enc_text,
            "dec_text": dec_text,
        }
        
def bert_batch_encode(enc_tok, texts, max_length=50):
    """
    Works with old BertTokenizer that has:
      - tokenize(text)
      - convert_tokens_to_ids(tokens)
      - cls_token / sep_token / pad_token_id
    Returns:
      input_ids: LongTensor [B, L]
      attention_mask: LongTensor [B, L]  (1=real, 0=pad)
    """
    cls_id = enc_tok.cls_token_id  
    sep_id = enc_tok.sep_token_id
    pad_id = enc_tok.pad_token_id if enc_tok.pad_token_id is not None else 1
    all_ids = []
    all_mask = []

    for t in texts:
        t = "" if t is None else str(t)
        ids = enc_tok.encode(t, add_special_tokens=False)

        ids = [cls_id] + ids + [sep_id]
    

        # truncate
        ids = ids[:max_length]
        mask = [1] * len(ids)

        # pad
        pad_len = max_length - len(ids)
        if pad_len > 0:
            ids = ids + [pad_id] * pad_len
            mask = mask + [0] * pad_len

        all_ids.append(ids)
        all_mask.append(mask)

    return torch.tensor(all_ids, dtype=torch.long), torch.tensor(all_mask, dtype=torch.long)

def gpt2_batch_encode_old(dec_tok, texts, max_length=50):
    """
    Old GPT2Tokenizer supports:
      - tokenize(text)
      - convert_tokens_to_ids(tokens)
    and has pad_token_id (you printed it as 50257).
    """
    pad_id = dec_tok.pad_token_id
    if pad_id is None:
        raise ValueError("dec_tok.pad_token_id is None. You must define a PAD token for GPT-2.")

    all_ids, all_mask = [], []
    for t in texts:
        t = "" if t is None else str(t)

        toks = dec_tok.tokenize(t)               # should keep your <BOS>/<EOS> as tokens if added
        ids = dec_tok.convert_tokens_to_ids(toks)

        ids = ids[:max_length]
        mask = [1] * len(ids)

        pad_len = max_length - len(ids)
        if pad_len > 0:
            ids += [pad_id] * pad_len
            mask += [0] * pad_len

        all_ids.append(ids)
        all_mask.append(mask)

    return torch.tensor(all_ids, dtype=torch.long), torch.tensor(all_mask, dtype=torch.long)


def make_dual_collate_fn(enc_tok, dec_tok, max_length=50):
    def collate(batch):
        enc_texts = [x["enc_text"] for x in batch]
        dec_texts = [x["dec_text"] for x in batch]

        # --- Encoder (BERT/DistilBERT): uses [CLS]/[SEP] automatically ---
        enc_token_ids, enc_word_mask = bert_batch_encode(enc_tok, enc_texts, max_length=max_length)

        # --- Decoder (GPT-2): text already contains <BOS>/<EOS> ---
        # add_special_tokens=False so it doesn't try to add its own BOS/EOS
        dec_token_ids, dec_word_mask = gpt2_batch_encode_old(dec_tok, dec_texts, max_length=max_length)

        return dec_token_ids, dec_word_mask, enc_token_ids, enc_word_mask

    return collate

