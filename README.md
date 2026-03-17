# English to Hindi Transformer

This project trains a custom sequence-to-sequence Transformer for English to Hindi translation using PyTorch and Hugging Face datasets. It includes tokenizer training, mixed-precision training, beam-search decoding, TensorBoard logging, checkpointing, and simple benchmarking utilities.

## Highlights

- Custom encoder-decoder Transformer implemented from scratch in PyTorch
- English to Hindi training pipeline built on `Ketan3101/English-Hindi-Translation`
- BPE tokenizers for source and target languages
- Beam search decoding with trigram repetition blocking
- Cosine learning-rate decay with warmup
- AMP training support on CUDA
- BLEU, CER, and WER validation metrics
- Checkpoint resume support and TensorBoard logging

## Project Structure

```text
.
|-- bench.py
|-- config.py
|-- dataset.py
|-- model.py
|-- train.py
|-- tokenizer_en.json
|-- tokenizer_hi.json
|-- english_hindi_weights/   # generated checkpoints
`-- runs/                    # TensorBoard logs
```

## Requirements

- Python 3.10+
- PyTorch
- `datasets`
- `tokenizers`
- `torchmetrics`
- `tensorboard`
- `tqdm`

Install dependencies with:

```bash
pip install torch datasets tokenizers torchmetrics tensorboard tqdm
```

If you want GPU acceleration, install the CUDA-enabled build of PyTorch that matches your system.

## Dataset

Training uses the Hugging Face dataset:

- `Ketan3101/English-Hindi-Translation`

The training script automatically downloads the dataset when needed, builds tokenizers if they do not exist, and splits the data into train and validation sets.

## Configuration

Main settings live in `config.py`. Current defaults include:

- Batch size: `64`
- Epochs: `30`
- Sequence length: `256`
- Model dimension: `512`
- Vocabulary size: `16000`
- Learning rate: `3e-4`
- Warmup steps: `4000`
- Beam size: `5`

You can adjust training behavior by editing the values returned from `get_config()`.

## Training

Run:

```bash
python train.py
```

The script will:

- load the English-Hindi dataset
- load or build tokenizers
- train the Transformer
- run validation with BLEU, CER, and WER
- save checkpoints in `english_hindi_weights/`
- write TensorBoard logs to `runs/tmodel`

## Monitoring

Launch TensorBoard with:

```bash
tensorboard --logdir runs
```

Then open the local TensorBoard URL in your browser.

## Benchmarking

Use the benchmark script to inspect GPU and training throughput:

```bash
python bench.py
```

This runs a few CUDA-focused performance checks and a short synthetic training benchmark.

## Notes

- The checked-in tokenizer files let you skip tokenizer retraining.
- Training artifacts such as checkpoints, TensorBoard runs, caches, and virtual environments should not be committed.
- The training code prefers CUDA when available, falls back to MPS on Apple Silicon, and otherwise uses CPU.

## Future Improvements

- Add an inference script for translating custom sentences
- Export a reproducible `requirements.txt`
- Add sample training results and qualitative examples
- Add tests for data preprocessing and masking logic

## License

Add the license you want to use for this project.
