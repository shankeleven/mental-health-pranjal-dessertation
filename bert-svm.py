# ==============================
# BERT + SVM for Mental Health Classification
# ==============================

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
import numpy as np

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

train_texts = train_texts.tolist()
val_texts = val_texts.tolist()

# ------------------------------
# 4. Load BERT Tokenizer & Model (Feature Extractor)
# ------------------------------
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)
bert_model.eval()  # IMPORTANT: no training

# ------------------------------
# 5. Function to Extract BERT Embeddings
# ------------------------------
def extract_embeddings(texts, batch_size=16):
    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i+batch_size]

        encoding = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)

        with torch.no_grad():
            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)

            # CLS token embedding (first token)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # shape: (batch, 768)

        embeddings.append(cls_embeddings.cpu().numpy())

    return np.vstack(embeddings)

# ------------------------------
# 6. Extract Features
# ------------------------------
print("Extracting BERT embeddings...")
X_train = extract_embeddings(train_texts)
X_val = extract_embeddings(val_texts)

y_train = train_labels.values
y_val = val_labels.values

print(f"Feature shape: {X_train.shape}")

# ------------------------------
# 7. Train SVM
# ------------------------------
svm_model = SVC(kernel='linear', probability=True)

print("Training SVM...")
svm_model.fit(X_train, y_train)

# ------------------------------
# 8. Evaluate
# ------------------------------
y_pred = svm_model.predict(X_val)

print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=label_encoder.classes_))

print("Accuracy:", accuracy_score(y_val, y_pred))

# ------------------------------
# 9. Save Predictions
# ------------------------------
df_preds = pd.DataFrame({
    'true_label': y_val,
    'predicted_label': y_pred
})

df_preds.to_csv('preds/val_predictions_bert_svm.csv', index=False)

# ------------------------------
# 10. Save SVM Model
# ------------------------------
import joblib
joblib.dump(svm_model, 'results/svm_model.pkl')

print("Saved SVM model and predictions.")
