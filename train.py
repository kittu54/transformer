"""
Transformer EN->HI  —  improved training
Key improvements over v1:
  1. Beam search decoding (eliminates repetition loops)
  2. Proper BLEU computation (tokenized Hindi, not subword)
  3. Cosine annealing LR with warmup (better convergence)
  4. More validation examples for stable metrics
  5. Gradient clipping for training stability
  6. SDPA fused attention + TF32/cuDNN optimizations
"""
import multiprocessing
multiprocessing.freeze_support()

import warnings
import time
import sys
from pathlib import Path
from collections import deque

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from torch.cuda.amp import GradScaler
from torch.cuda.amp import autocast as cuda_autocast

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

import torchmetrics
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import math

from model import build_transformer
from dataset import BilingualDataset, causal_mask, collate_fn
from config import get_config, get_weights_file_path, latest_weights_file_path

# ── GPU optimizations ─────────────────────────────────────────────────────────
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ── per-epoch history ─────────────────────────────────────────────────────────
epoch_losses = []
epoch_bleu   = []
epoch_cer    = []
epoch_wer    = []


# ─────────────────────────────────────────────────────────────────────────────
#  Terminal helpers
# ─────────────────────────────────────────────────────────────────────────────
def header(title):
    bar = "=" * 72
    pad = max((70 - len(title)) // 2, 0)
    print(f"\n{bar}\n{'':>{pad}}{title}\n{bar}")

def section(title):
    print(f"\n{'─'*25} {title} {'─'*25}")

def sparkline(values, width=40):
    chars = "_.-:=+*#%@"
    if not values:
        return "(no data yet)"
    mn, mx = min(values), max(values)
    rng = mx - mn or 1e-9
    line = [chars[int((v - mn) / rng * (len(chars) - 1))] for v in values]
    return "".join(line[-width:])


# ─────────────────────────────────────────────────────────────────────────────
#  Attention heatmap  (plain ASCII)
# ─────────────────────────────────────────────────────────────────────────────
HEAT = " .:-=+*#%@"

def print_attention_heatmap(attn_matrix, src_tokens, tgt_tokens,
                            max_src=12, max_tgt=8):
    src_tokens = [t[:6] for t in src_tokens[:max_src]]
    tgt_tokens = [t[:6] for t in tgt_tokens[:max_tgt]]
    mat = attn_matrix[:max_tgt, :max_src]
    col_w = 7
    hdr = f"{'':8}" + "".join(f"{t:>{col_w}}" for t in src_tokens)
    print("  " + hdr)
    print("  " + "-" * len(hdr))
    for i, tgt_tok in enumerate(tgt_tokens):
        if i >= len(mat):
            break
        row = mat[i]
        mn, mx = row.min(), row.max()
        rng = mx - mn or 1e-9
        cells = "".join(
            f"{HEAT[int((v-mn)/rng*(len(HEAT)-1))]*3:>{col_w}}" for v in row
        )
        print(f"  {tgt_tok:<8}{cells}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
#  LR schedule — cosine annealing with linear warmup
# ─────────────────────────────────────────────────────────────────────────────
def make_lr_lambda(warmup_steps, total_steps, min_lr_ratio=0.1):
    """Linear warmup then cosine decay to min_lr_ratio * peak_lr."""
    def lr_lambda(step):
        step = step + 1
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


# ─────────────────────────────────────────────────────────────────────────────
#  Beam search decode
# ─────────────────────────────────────────────────────────────────────────────
def _has_repeated_trigram(seq):
    """Return True if the last 3 tokens form a trigram seen earlier in seq."""
    if len(seq) < 6:
        return False
    trigram = tuple(seq[-3:])
    for i in range(1, len(seq) - 3):
        if tuple(seq[i:i+3]) == trigram:
            return True
    return False


def beam_search_decode(model, source, source_mask, tokenizer_tgt,
                       max_len, device, beam_size=5, length_penalty=0.6):
    """
    Beam search with length normalization and trigram repetition blocking.
    Returns best hypothesis token ids.
    """
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    def norm_score(score, seq):
        length = max(len(seq) - 1, 1)   # exclude SOS
        return score / (length ** length_penalty)

    model.eval()
    with torch.no_grad():
        encoder_output = model.encode(source, source_mask)

        # Each beam: (log_prob, token_ids)
        beams     = [(0.0, [sos_idx])]
        completed = []

        for _ in range(max_len):
            if not beams:
                break

            candidates = []
            for score, seq in beams:
                if seq[-1] == eos_idx:
                    completed.append((score, seq))
                    continue

                dec_input = torch.tensor([seq], dtype=torch.long, device=device)
                dec_mask  = causal_mask(dec_input.size(1)).to(device)
                out       = model.decode(encoder_output, source_mask, dec_input, dec_mask)
                logits    = model.project(out[:, -1]).float()
                log_probs = torch.log_softmax(logits, dim=-1)

                topk_log_probs, topk_ids = torch.topk(log_probs, beam_size, dim=-1)

                for i in range(beam_size):
                    new_seq   = seq + [int(topk_ids[0, i])]
                    new_score = score + float(topk_log_probs[0, i])

                    # FIX: apply trigram penalty here, before candidates are ranked
                    if _has_repeated_trigram(new_seq):
                        new_score -= 5.0

                    candidates.append((new_score, new_seq))

            if not candidates:
                break

            # Sort by length-normalised score, keep top beam_size active beams
            candidates.sort(key=lambda x: norm_score(x[0], x[1]), reverse=True)
            beams = candidates[:beam_size]

            # Move finished beams to completed
            still_active = []
            for score, seq in beams:
                if seq[-1] == eos_idx:
                    completed.append((score, seq))
                else:
                    still_active.append((score, seq))
            beams = still_active

            if not beams:
                break

        # Drain any remaining active beams
        completed.extend(beams)

        if not completed:
            # Fallback: return SOS + EOS
            return torch.tensor([sos_idx, eos_idx], dtype=torch.long, device=device)

        completed.sort(key=lambda x: norm_score(x[0], x[1]), reverse=True)
        best_seq = completed[0][1]

        return torch.tensor(best_seq, dtype=torch.long, device=device)


# ─────────────────────────────────────────────────────────────────────────────
#  Greedy decode (for detailed debug output with top-k trace)
# ─────────────────────────────────────────────────────────────────────────────
def greedy_decode(model, source, source_mask, tokenizer_tgt,
                  max_len, device, top_k=3):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    model.eval()
    with torch.no_grad():
        encoder_output = model.encode(source, source_mask)
        decoder_input  = torch.empty(1, 1).fill_(sos_idx).long().to(device)
        top_prob_trace = []
        last_attn      = None

        for step in range(max_len):
            dec_mask = causal_mask(decoder_input.size(1)).to(device)
            out      = model.decode(encoder_output, source_mask,
                                    decoder_input, dec_mask)
            logits   = model.project(out[:, -1]).float()
            probs    = torch.softmax(logits, dim=-1)

            topk_p, topk_i = torch.topk(probs, top_k, dim=-1)
            candidates = [
                (tokenizer_tgt.id_to_token(int(topk_i[0, j])),
                 float(topk_p[0, j]))
                for j in range(top_k)
            ]
            top_prob_trace.append((step, candidates))

            last_block = model.decoder.layers[-1]
            if hasattr(last_block.cross_attention_block, 'attention_scores'):
                attn = last_block.cross_attention_block.attention_scores
                if attn is not None:
                    last_attn = attn[0].mean(0).detach().cpu().float().numpy()

            _, next_word = torch.max(probs, dim=1)
            next_id = int(next_word)
            decoder_input = torch.cat([
                decoder_input,
                torch.tensor([[next_id]], dtype=torch.long, device=device),
            ], dim=1)

            if next_id == eos_idx:
                break

    return decoder_input.squeeze(0), top_prob_trace, last_attn


# ─────────────────────────────────────────────────────────────────────────────
#  Validation
# ─────────────────────────────────────────────────────────────────────────────
def run_validation(model, val_dl, tokenizer_src, tokenizer_tgt,
                   max_len, device, global_step, writer, epoch,
                   num_examples=2, beam_size=5, length_penalty=0.6,
                   num_bleu_samples=200):
    """
    Run validation with beam search for metrics and greedy for debug display.
    Computes BLEU over num_bleu_samples for stable measurement.
    """
    section(f"VALIDATION  epoch {epoch}")

    # ── Detailed display examples (greedy with top-k trace) ───────────────
    count = 0
    for batch in val_dl:
        if batch is None or count >= num_examples:
            break
        count += 1

        enc_in   = batch["encoder_input"].to(device)
        enc_mask = batch["encoder_mask"].to(device)
        assert enc_in.size(0) == 1

        # Greedy for detailed trace
        model_out, trace, attn = greedy_decode(
            model, enc_in, enc_mask, tokenizer_tgt,
            max_len, device, top_k=3,
        )

        # Beam search for actual prediction
        beam_out = beam_search_decode(
            model, enc_in, enc_mask, tokenizer_tgt,
            max_len, device, beam_size=beam_size,
            length_penalty=length_penalty,
        )

        src_text    = batch["src_text"][0]
        tgt_text    = batch["tgt_text"][0]
        greedy_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())
        beam_text   = tokenizer_tgt.decode(beam_out.detach().cpu().numpy())

        print(f"\n  --- Example {count} ---")
        print(f"  SOURCE   : {src_text}")
        print(f"  TARGET   : {tgt_text}")
        print(f"  GREEDY   : {greedy_text}")
        print(f"  BEAM({beam_size})  : {beam_text}")

        print()
        print(f"  {'Step':<5} {'Token':<20} {'Conf%':>6}   "
              f"{'2nd':<26} {'3rd'}")
        print(f"  {'─'*75}")
        for step, cands in trace[:20]:
            best, bp = cands[0]
            a1 = f"{cands[1][0]} ({cands[1][1]*100:.1f}%)" if len(cands) > 1 else ""
            a2 = f"{cands[2][0]} ({cands[2][1]*100:.1f}%)" if len(cands) > 2 else ""
            print(f"  {step:<5} {best:<20} {bp*100:>5.1f}%   {a1:<26} {a2}")
        if len(trace) > 20:
            print(f"  ... ({len(trace)-20} more steps)")

        if attn is not None:
            import numpy as np
            src_toks  = tokenizer_src.encode(src_text).tokens
            pred_toks = tokenizer_tgt.encode(greedy_text).tokens
            if src_toks and pred_toks:
                mat = np.array(attn)
                if mat.ndim == 2 and mat.size > 0:
                    print()
                    print("  Cross-Attention Heatmap  "
                          "(row=predicted token  col=source token  "
                          "dense=high attention)")
                    print_attention_heatmap(mat, src_toks, pred_toks)

    # ── BLEU / CER / WER over more samples (beam search) ─────────────────
    # FIX: collect all predictions first, compute metrics once after the loop
    ref_list  = []
    hyp_list  = []
    batch_count = 0

    for batch in val_dl:
        if batch is None or batch_count >= num_bleu_samples:
            break
        batch_count += 1

        enc_in   = batch["encoder_input"].to(device)
        enc_mask = batch["encoder_mask"].to(device)

        beam_out = beam_search_decode(
            model, enc_in, enc_mask, tokenizer_tgt,
            max_len, device, beam_size=beam_size,
            length_penalty=length_penalty,
        )

        tgt_text  = batch["tgt_text"][0]
        pred_text = tokenizer_tgt.decode(beam_out.detach().cpu().numpy())

        # Clean up special tokens for metrics
        for tok in ['[SOS]', '[EOS]', '[PAD]', '[UNK]']:
            pred_text = pred_text.replace(tok, '')
            tgt_text  = tgt_text.replace(tok, '')
        pred_text = ' '.join(pred_text.split())
        tgt_text  = ' '.join(tgt_text.split())

        if pred_text and tgt_text:
            ref_list.append(tgt_text)
            hyp_list.append(pred_text)

    # FIX: compute metrics once here, not inside the loop
    if hyp_list and ref_list:
        cer  = torchmetrics.CharErrorRate()(hyp_list, ref_list).item()
        wer  = torchmetrics.WordErrorRate()(hyp_list, ref_list).item()
        bleu = torchmetrics.BLEUScore(n_gram=4)(
            hyp_list, [[r] for r in ref_list]
        ).item()
    else:
        cer = wer = 1.0
        bleu = 0.0

    # FIX: report actual valid pairs, not batches iterated
    print(f"\n  Metrics ({len(hyp_list)} samples, beam={beam_size}):  "
          f"CER={cer:.4f}   WER={wer:.4f}   BLEU={bleu:.4f}")

    if writer:
        writer.add_scalar('validation/CER',  cer,  global_step)
        writer.add_scalar('validation/WER',  wer,  global_step)
        writer.add_scalar('validation/BLEU', bleu, global_step)
        writer.flush()

    epoch_cer.append((epoch, cer))
    epoch_wer.append((epoch, wer))
    epoch_bleu.append((epoch, bleu))
    return cer, wer, bleu


# ─────────────────────────────────────────────────────────────────────────────
#  Tokenizer + Dataset
# ─────────────────────────────────────────────────────────────────────────────
_COL = {'en': 'english', 'hi': 'hindi'}

def _get_text(item, lang):
    if 'translation' in item:
        return item['translation'][lang]
    return item[_COL.get(lang, lang)]


def get_all_sentences(ds, lang):
    for item in ds:
        yield _get_text(item, lang)


def get_or_build_tokenizer(config, ds, lang):
    path = Path(config['tokenizer_file'].format(lang))
    if not path.exists():
        vocab_size = config.get('vocab_size', 16000)
        print(f"  Building BPE tokenizer for '{lang}'  (vocab_size={vocab_size:,})...")
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
            min_frequency=2,
            show_progress=True,
        )
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(path))
        print(f"  Saved -> {path}  (actual vocab: {tokenizer.get_vocab_size():,})")
    else:
        tokenizer = Tokenizer.from_file(str(path))
        print(f"  Loaded tokenizer: {path}  (vocab: {tokenizer.get_vocab_size():,})")
    return tokenizer


def get_ds(config):
    header("LOADING DATASET")
    ds_raw = load_dataset(
        "Ketan3101/English-Hindi-Translation", "default", split='train'
    )
    print(f"  {len(ds_raw):,} sentence pairs loaded")
    print(f"  Columns : {list(ds_raw[0].keys())}")
    print(f"  Sample  : {ds_raw[0]}\n")

    tok_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tok_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    train_n = int(0.9 * len(ds_raw))
    val_n   = len(ds_raw) - train_n
    train_raw, val_raw = random_split(ds_raw, [train_n, val_n])
    print(f"\n  Train : {train_n:,}   Val : {val_n:,}")

    print("\n  Scanning max sequence lengths (BPE)...")
    max_src = max_tgt = 0
    for item in ds_raw:
        s = len(tok_src.encode(_get_text(item, config['lang_src'])).ids)
        t = len(tok_tgt.encode(_get_text(item, config['lang_tgt'])).ids)
        max_src = max(max_src, s)
        max_tgt = max(max_tgt, t)
    print(f"  max_src={max_src}  max_tgt={max_tgt}  seq_len={config['seq_len']}")
    if max_src > config['seq_len'] or max_tgt > config['seq_len']:
        print(f"  NOTE: sentences longer than seq_len will be dropped.")

    train_ds = BilingualDataset(
        train_raw, tok_src, tok_tgt,
        config['lang_src'], config['lang_tgt'], config['seq_len'],
    )
    val_ds = BilingualDataset(
        val_raw, tok_src, tok_tgt,
        config['lang_src'], config['lang_tgt'], config['seq_len'],
    )

    nw      = config['num_workers']
    use_pin = torch.cuda.is_available()

    train_dl = DataLoader(
        train_ds,
        batch_size=config['batch_size'],
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
        pin_memory=use_pin,
        num_workers=nw,
        persistent_workers=(nw > 0),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    return train_dl, val_dl, tok_src, tok_tgt


def get_model(config, vocab_src, vocab_tgt):
    return build_transformer(
        vocab_src, vocab_tgt,
        config['seq_len'], config['seq_len'],
        d_model=config['d_model'],
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def train_model(config):
    device_str = (
        "cuda" if torch.cuda.is_available()
        else "mps"  if torch.backends.mps.is_available()
        else "cpu"
    )
    use_amp = config.get('use_amp', True) and (device_str == 'cuda')

    header("TRAINING CONFIG")
    print(f"  Device      : {device_str}")
    if device_str == 'cuda':
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM        : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
        print(f"  PyTorch     : {torch.__version__}")
    print(f"  Epochs      : {config['num_epochs']}")
    print(f"  Batch size  : {config['batch_size']}")
    print(f"  d_model     : {config['d_model']}")
    print(f"  seq_len     : {config['seq_len']}")
    print(f"  vocab_size  : {config['vocab_size']:,}  (BPE)")
    print(f"  Peak LR     : {config['lr']}")
    print(f"  Warmup steps: {config['warmup_steps']}")
    print(f"  Beam size   : {config['beam_size']}")
    print(f"  Len penalty : {config['length_penalty']}")
    print(f"  Workers     : {config['num_workers']}")
    print(f"  fp16 AMP    : {use_amp}")

    device = torch.device(device_str)
    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, tok_src, tok_tgt = get_ds(config)
    model = get_model(
        config, tok_src.get_vocab_size(), tok_tgt.get_vocab_size()
    ).to(device)

    total_p     = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Parameters  : {total_p:,} total  /  {trainable_p:,} trainable")
    print(f"  Model size  : {total_p*4/1024**2:.0f} MB fp32  "
          f"/ {total_p*2/1024**2:.0f} MB fp16")

    writer = SummaryWriter(config['experiment_name'])

    # FIX: exclude biases and LayerNorm params from weight decay
    no_decay = {'bias', 'norm', 'LayerNorm'}
    optimizer_groups = [
        {
            'params': [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay) and p.requires_grad
            ],
            'weight_decay': 0.01,
        },
        {
            'params': [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay) and p.requires_grad
            ],
            'weight_decay': 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_groups, lr=config['lr'], eps=1e-9)

    total_steps = len(train_dl) * config['num_epochs']
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_lr_lambda(config['warmup_steps'], total_steps),
    )

    scaler = GradScaler(enabled=use_amp)

    initial_epoch = global_step = 0
    preload = config['preload']
    ckpt = (
        latest_weights_file_path(config) if preload == 'latest'
        else get_weights_file_path(config, preload) if preload
        else None
    )

    if ckpt and Path(ckpt).exists():
        print(f"\n  Resuming: {ckpt}")
        state = torch.load(ckpt, map_location=device)
        # Strip _orig_mod. prefix from torch.compile checkpoints
        model_dict = state['model_state_dict']
        cleaned = {k.replace('_orig_mod.', ''): v for k, v in model_dict.items()}
        model.load_state_dict(cleaned)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step   = state['global_step']
        if 'scheduler_state_dict' in state:
            scheduler.load_state_dict(state['scheduler_state_dict'])
        if 'scaler_state_dict' in state and use_amp:
            scaler.load_state_dict(state['scaler_state_dict'])
        print(f"  Resumed — epoch {initial_epoch}, step {global_step}")
    else:
        print("\n  No checkpoint found — training from scratch.")

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tok_tgt.token_to_id('[PAD]'),
        label_smoothing=0.1,
    ).to(device)

    # ── Epoch loop ────────────────────────────────────────────────────────────
    for epoch in range(initial_epoch, config['num_epochs']):
        if device_str == 'cuda':
            torch.cuda.empty_cache()

        model.train()
        running_loss = 0.0
        window_loss  = deque(maxlen=50)
        batch_count  = 0
        t0           = time.time()
        current_lr   = scheduler.get_last_lr()[0]

        header(f"EPOCH {epoch:03d} / {config['num_epochs'] - 1}")
        print(f"  Batches : {len(train_dl)}   "
              f"LR at start : {current_lr:.4e}   AMP : {use_amp}")
        print()

        pbar = tqdm(
            train_dl,
            desc=f"  Epoch {epoch:03d}",
            unit="batch",
            dynamic_ncols=True,
            file=sys.stdout,
            leave=True,
            smoothing=0.05,
        )

        for batch_idx, batch in enumerate(pbar):
            if batch is None:
                continue

            enc_in   = batch['encoder_input'].to(device)
            dec_in   = batch['decoder_input'].to(device)
            enc_mask = batch['encoder_mask'].to(device)
            dec_mask = batch['decoder_mask'].to(device)
            lbl      = batch['label'].to(device)

            with cuda_autocast(enabled=use_amp):
                enc_out = model.encode(enc_in, enc_mask)
                dec_out = model.decode(enc_out, enc_mask, dec_in, dec_mask)
                logits  = model.project(dec_out)
                loss    = loss_fn(
                    logits.view(-1, tok_tgt.get_vocab_size()),
                    lbl.view(-1),
                )

            scaler.scale(loss).backward()

            # Gradient clipping for stability
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            lv = loss.item()
            running_loss += lv
            batch_count  += 1
            window_loss.append(lv)
            smooth     = sum(window_loss) / len(window_loss)
            current_lr = scheduler.get_last_lr()[0]

            writer.add_scalar('train/loss', lv, global_step)
            writer.add_scalar('train/lr',   current_lr, global_step)
            writer.flush()
            global_step += 1

            pbar.set_postfix(
                loss=f"{lv:.4f}",
                smooth=f"{smooth:.4f}",
                lr=f"{current_lr:.2e}",
            )

            if batch_idx > 0 and batch_idx % 500 == 0:
                elapsed   = time.time() - t0
                its       = batch_idx / elapsed if elapsed > 0 else 0
                remaining = (len(train_dl) - batch_idx) / its if its > 0 else 0
                tqdm.write(
                    f"    step={global_step:7d}  "
                    f"batch={batch_idx:5d}/{len(train_dl)}  "
                    f"loss={lv:.4f}  smooth={smooth:.4f}  "
                    f"lr={current_lr:.3e}  "
                    f"speed={its:.1f} it/s  "
                    f"ETA={remaining/60:.1f}min"
                )

            # Mid-epoch validation every 2000 batches
            if batch_idx > 0 and batch_idx % 2000 == 0:
                run_validation(
                    model, val_dl, tok_src, tok_tgt,
                    config['seq_len'], device, global_step, writer, epoch,
                    num_examples=2,
                    beam_size=config['beam_size'],
                    length_penalty=config['length_penalty'],
                    num_bleu_samples=50,
                )
                model.train()

        pbar.close()

        avg_loss = running_loss / max(batch_count, 1)
        elapsed  = time.time() - t0
        epoch_losses.append((epoch, avg_loss))
        writer.add_scalar('train/epoch_avg_loss', avg_loss, epoch)

        print(f"\n  Epoch {epoch:03d} done")
        print(f"  avg_loss : {avg_loss:.4f}")
        print(f"  time     : {elapsed:.0f}s  ({elapsed/60:.1f} min)")
        print(f"  speed    : {batch_count/elapsed:.1f} batch/s")

        cer, wer, bleu = run_validation(
            model, val_dl, tok_src, tok_tgt,
            config['seq_len'], device, global_step, writer, epoch,
            num_examples=2,
            beam_size=config['beam_size'],
            length_penalty=config['length_penalty'],
            num_bleu_samples=200,
        )

        section(f"EPOCH {epoch:03d} SUMMARY")
        print(f"  avg_loss={avg_loss:.4f}  CER={cer:.4f}  "
              f"WER={wer:.4f}  BLEU={bleu:.4f}  LR={current_lr:.3e}")
        if len(epoch_losses) > 1:
            print(f"\n  Loss curve : {sparkline([l for _,l in epoch_losses])}")
            print(f"  BLEU curve : {sparkline([b for _,b in epoch_bleu])}")
            print(f"  CER  curve : {sparkline([c for _,c in epoch_cer])}")

        ckpt_path = get_weights_file_path(config, f"{epoch:02d}")
        torch.save({
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict':    scaler.state_dict(),
            'global_step':          global_step,
        }, ckpt_path)
        print(f"\n  Checkpoint saved -> {ckpt_path}")
        print("=" * 72)

    header("TRAINING COMPLETE")
    print(f"  Final avg loss : {epoch_losses[-1][1]:.4f}")
    print(f"  Final BLEU     : {epoch_bleu[-1][1]:.4f}")
    print(f"  Final CER      : {epoch_cer[-1][1]:.4f}")
    print(f"  Final WER      : {epoch_wer[-1][1]:.4f}")
    print()
    print(f"  Loss curve : {sparkline([l for _,l in epoch_losses])}")
    print(f"  BLEU curve : {sparkline([b for _,b in epoch_bleu])}")
    print(f"  CER  curve : {sparkline([c for _,c in epoch_cer])}")
    print("=" * 72)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn', force=True)
    warnings.filterwarnings("ignore")
    config = get_config()
    train_model(config)