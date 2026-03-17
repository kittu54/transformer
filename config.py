from pathlib import Path


def get_config():
    return {
        # ── Training ──────────────────────────────────────────────────────────
        "batch_size":      64,
        "num_epochs":      30,        # more epochs — loss was still declining
        "lr":              3e-4,      # lower peak LR for stability
        "warmup_steps":    4000,

        # ── Architecture ─────────────────────────────────────────────────────
        "seq_len":         256,
        "d_model":         512,

        # ── Tokenizer ────────────────────────────────────────────────────────
        "vocab_size":      16000,

        # ── Data ─────────────────────────────────────────────────────────────
        "datasource":      "english_hindi",
        "lang_src":        "en",
        "lang_tgt":        "hi",

        # ── Paths ─────────────────────────────────────────────────────────────
        "model_folder":    "weights",
        "model_basename":  "tmodel_",
        "preload":         "latest",
        "tokenizer_file":  "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel",

        # ── DataLoader ────────────────────────────────────────────────────────
        "num_workers":     0,

        # ── Mixed precision ───────────────────────────────────────────────────
        "use_amp":         True,

        # ── Decoding ──────────────────────────────────────────────────────────
        "beam_size":       5,         # beam search width
        "length_penalty":  0.6,       # penalize short translations
    }


def get_weights_file_path(config, epoch: str):
    folder   = f"{config['datasource']}_{config['model_folder']}"
    filename = f"{config['model_basename']}{epoch}.pt"
    return str(Path('.') / folder / filename)


def latest_weights_file_path(config):
    folder = f"{config['datasource']}_{config['model_folder']}"
    files  = list(Path(folder).glob(f"{config['model_basename']}*"))
    if not files:
        return None
    files.sort()
    return str(files[-1])