import torch
from torch.utils.data import Dataset, DataLoader
from dataset import BehavioralDataset
from model import BehavioralLSTM
import torch.nn as nn
import torch.optim as optim
import os
import nltk

# Ensure NLTK resources are available
nltk.download('punkt')
nltk.download('punkt_tab')

# Dataset wrapper
class SeqDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)
        return x, y

# Training parameters
BATCH_SIZE = 32
SEQ_LEN = 20
EPOCHS = 5
LR = 0.001
HIDDEN_DIM = 256
EMBED_DIM = 128
NUM_LAYERS = 2

# Load dataset
print("Loading dataset...")
dataset_obj = BehavioralDataset(seq_len=SEQ_LEN)
sequences = dataset_obj.get_sequences()
vocab_size = dataset_obj.get_vocab_size()
print(f"Dataset loaded with {len(sequences)} sequences and vocab size {vocab_size}")

seq_dataset = SeqDataset(sequences)
dataloader = DataLoader(seq_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BehavioralLSTM(vocab_size=vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)

# Enable multi-GPU training
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)

model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Training loop
print("Starting training...")
for epoch in range(EPOCHS):
    total_loss = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out, _ = model(x)
        # out shape: (batch, seq_len-1, vocab_size)
        loss = criterion(out.view(-1, vocab_size), y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

# Save model
os.makedirs("checkpoints/behavioral", exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab': dataset_obj.vocab
}, "checkpoints/behavioral/behavioral_model.pt")
print("Behavioral model trained and saved at checkpoints/behavioral/behavioral_model.pt")
