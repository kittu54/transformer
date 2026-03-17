import torch
from torch.utils.data import Dataset


class BilingualDataset(Dataset):

    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        super().__init__()
        self.seq_len       = seq_len
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang      = src_lang
        self.tgt_lang      = tgt_lang

        self.sos_token_id = tokenizer_tgt.token_to_id("[SOS]")
        self.eos_token_id = tokenizer_tgt.token_to_id("[EOS]")
        self.pad_token_id = tokenizer_tgt.token_to_id("[PAD]")

        # Pre-tokenize everything once at init time
        col = {'en': 'english', 'hi': 'hindi'}
        self.samples = []
        for item in ds:
            if 'translation' in item:
                src_text = item['translation'][src_lang]
                tgt_text = item['translation'][tgt_lang]
            else:
                src_text = item[col.get(src_lang, src_lang)]
                tgt_text = item[col.get(tgt_lang, tgt_lang)]

            enc_ids = tokenizer_src.encode(src_text).ids
            dec_ids = tokenizer_tgt.encode(tgt_text).ids

            enc_pad = seq_len - len(enc_ids) - 2
            dec_pad = seq_len - len(dec_ids) - 1
            if enc_pad < 0 or dec_pad < 0:
                continue

            self.samples.append((enc_ids, dec_ids, src_text, tgt_text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enc_ids, dec_ids, src_text, tgt_text = self.samples[idx]

        enc_pad = self.seq_len - len(enc_ids) - 2
        dec_pad = self.seq_len - len(dec_ids) - 1

        sos = torch.tensor([self.sos_token_id], dtype=torch.int64)
        eos = torch.tensor([self.eos_token_id], dtype=torch.int64)
        pad = torch.tensor([self.pad_token_id],  dtype=torch.int64)

        encoder_input = torch.cat([sos, torch.tensor(enc_ids, dtype=torch.int64), eos, pad.repeat(enc_pad)])
        decoder_input = torch.cat([sos, torch.tensor(dec_ids, dtype=torch.int64), pad.repeat(dec_pad)])
        label         = torch.cat([torch.tensor(dec_ids, dtype=torch.int64), eos, pad.repeat(dec_pad)])

        # Bool masks for SDPA compatibility
        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask":  (encoder_input != self.pad_token_id).unsqueeze(0).unsqueeze(0),
            "decoder_mask":  (decoder_input != self.pad_token_id).unsqueeze(0) & causal_mask(decoder_input.size(0)),
            "label":         label,
            "src_text":      src_text,
            "tgt_text":      tgt_text,
        }


def causal_mask(size):
    return torch.triu(torch.ones(1, size, size, dtype=torch.bool), diagonal=1).logical_not()


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.utils.data.dataloader.default_collate(batch)