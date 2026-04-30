# ==============================
# BERT + BiLSTM for Mental Health Classification
# ==============================

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

# ------------------------------
# 1. Load Dataset
# ------------------------------
df = pd.read_csv('data.csv')

# ------------------------------
# 2. Encode Labels
# ------------------------------
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['status'])

# ------------------------------
# 3. Train-Test Split
# ------------------------------
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['statement'].astype(str),
    df['label_encoded'],
    test_size=0.3,
    random_state=42
)

# ------------------------------
# 4. Tokenizer
# ------------------------------
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# ------------------------------
# 5. Dataset Class
# ------------------------------
class MentalHealthDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts.tolist()
        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx])
        }

train_dataset = MentalHealthDataset(train_texts, train_labels)
val_dataset = MentalHealthDataset(val_texts, val_labels)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

# ------------------------------
# 6. Model: BERT + BiLSTM
# ------------------------------
class BertBiLSTM(nn.Module):
    def __init__(self, num_labels):
        super(BertBiLSTM, self).__init__()

        self.bert = BertModel.from_pretrained('bert-base-uncased')

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(128 * 2, num_labels)  # *2 for bidirectional

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # token embeddings
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, 768)

        lstm_out, _ = self.lstm(sequence_output)

        # take last timestep
        final_hidden = lstm_out[:, -1, :]  # (batch, hidden*2)

        out = self.dropout(final_hidden)
        logits = self.fc(out)

        return logits

# ------------------------------
# 7. Setup Training
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_labels = len(label_encoder.classes_)
model = BertBiLSTM(num_labels)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

# ------------------------------
# 8. Training Loop
# ------------------------------
epochs = 2

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()

        outputs = model(input_ids, attention_mask)

        loss = criterion(outputs, labels)
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader)}")

# ------------------------------
# 9. Evaluation
# ------------------------------
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for batch in val_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))

# ------------------------------
# 10. Save Model
# ------------------------------
torch.save(model.state_dict(), 'results/bert_bilstm.pt')

print("Saved BERT+BiLSTM model.")
