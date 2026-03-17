import torch
import time
from torch.cuda.amp import autocast as cuda_autocast
from model import build_transformer
from dataset import causal_mask

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = torch.device('cuda')
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.version.cuda}")
print(f"cuDNN: {torch.backends.cudnn.version()}")
print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
print(f"cuDNN benchmark: {torch.backends.cudnn.benchmark}")
print(f"TF32 matmul: {torch.backends.cuda.matmul.allow_tf32}")
print(f"TF32 cuDNN: {torch.backends.cudnn.allow_tf32}")

# Raw matmul speed test
a = torch.randn(64, 150, 512, device=device, dtype=torch.float16)
b = torch.randn(64, 512, 150, device=device, dtype=torch.float16)

# warmup
for _ in range(10):
    c = torch.bmm(a, b)
torch.cuda.synchronize()

t0 = time.time()
for _ in range(1000):
    c = torch.bmm(a, b)
torch.cuda.synchronize()
elapsed = time.time() - t0
print(f"\nBMM fp16: {elapsed:.3f}s for 1000 iters ({elapsed/1000*1000:.2f}ms each)")

# fp32 comparison
a32 = a.float()
b32 = b.float()
for _ in range(10):
    c = torch.bmm(a32, b32)
torch.cuda.synchronize()

t0 = time.time()
for _ in range(1000):
    c = torch.bmm(a32, b32)
torch.cuda.synchronize()
elapsed = time.time() - t0
print(f"BMM fp32: {elapsed:.3f}s for 1000 iters ({elapsed/1000*1000:.2f}ms each)")


device = torch.device('cuda')
seq_len = 150
batch_size = 64
vocab = 16000

model = build_transformer(vocab, vocab, seq_len, seq_len, d_model=512).to(device)
model.train()

enc_in = torch.randint(0, vocab, (batch_size, seq_len), device=device)
dec_in = torch.randint(0, vocab, (batch_size, seq_len), device=device)
enc_mask = torch.ones(batch_size, 1, 1, seq_len, device=device, dtype=torch.bool)
dec_mask = torch.ones(batch_size, 1, seq_len, seq_len, device=device, dtype=torch.bool)
labels = torch.randint(0, vocab, (batch_size, seq_len), device=device)

loss_fn = torch.nn.CrossEntropyLoss(ignore_index=0)

for _ in range(3):
    with cuda_autocast(enabled=True):
        out = model.encode(enc_in, enc_mask)
        dec_out = model.decode(out, enc_mask, dec_in, dec_mask)
        logits = model.project(dec_out)
        loss = loss_fn(logits.view(-1, vocab), labels.view(-1))
    loss.backward()
    model.zero_grad()

torch.cuda.synchronize()

t0 = time.time()
N = 20
for _ in range(N):
    with cuda_autocast(enabled=True):
        out = model.encode(enc_in, enc_mask)
        dec_out = model.decode(out, enc_mask, dec_in, dec_mask)
        logits = model.project(dec_out)
        loss = loss_fn(logits.view(-1, vocab), labels.view(-1))
    loss.backward()
    model.zero_grad()

torch.cuda.synchronize()
elapsed = time.time() - t0
print(f"\n{elapsed/N:.3f} s/batch  ({N} batches in {elapsed:.1f}s)")

model = torch.compile(model)