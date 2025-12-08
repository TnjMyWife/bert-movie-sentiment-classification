import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm
import os
import re

# 评论清洗
def clean_text(t):
    t = re.sub(r"<.*?>", " ", t)        # 去 HTML
    t = re.sub(r"[^A-Za-z0-9.,!? ]", " ", t)  # 保留常见字符
    t = re.sub(r"\s+", " ", t).strip()
    return t

class ReviewDataset(Dataset):
    def __init__(self, data, label2id):
        self.data = data
        self.label2id = label2id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        item["review"] = clean_text(item["review"])
        return item["review"], self.label2id[item["sentiment"]]

class SentimentClassifier:
    def __init__(self, model_name="bert-base-uncased", lr=2e-5, batch_size=16, epochs=3, num_workers=4,
                 train_data=None, val_data=None, save_path="sentiment_model.pt"):
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.save_path = save_path

        self.label2id = {"negative": 0, "positive": 1}
        self.id2label = {0: "negative", 1: "positive"}

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Device：", self.device)

        # 模型与分词器
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        ).to(self.device)

        # 数据集
        self.train_loader = DataLoader(
            ReviewDataset(train_data, self.label2id),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            collate_fn=self.collate_fn,
        )
        self.val_loader = DataLoader(
            ReviewDataset(val_data, self.label2id),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=self.collate_fn,
        )

        # 优化器和损失
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.criterion = torch.nn.CrossEntropyLoss()

        # lr调度器和混合精度
        train_steps = len(self.train_loader) * self.epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.1 * train_steps),  # 前10%warmup
            num_training_steps=train_steps,
        )
        self.scaler = GradScaler()

        self.train_losses, self.val_losses = [], []
        self.train_accs, self.val_accs = [], []

    def collate_fn(self, batch):
        reviews, labels = zip(*batch)
        enc = self.tokenizer(
            list(reviews),
            padding="longest",
            max_length=256,
            truncation=True,
            return_tensors="pt"
        )
        return {
            "token_seq": enc["input_ids"],
            "attn_mask": enc["attention_mask"],
            "sentiment": torch.tensor(labels, dtype=torch.long)
        }

    # training
    def train_loop(self):
        self.model.train()
        total_loss = 0
        preds, trues = [], []

        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            token_seqs = batch["token_seq"].to(self.device)
            attn_masks = batch["attn_mask"].to(self.device)
            sentiments = batch["sentiment"].to(self.device)

            # 前向FP混合精度
            with autocast():
                logits = self.model(token_seqs, attention_mask=attn_masks).logits
                loss = self.criterion(logits, sentiments)

            self.optimizer.zero_grad(set_to_none=True)

            # 反向FP16
            self.scaler.scale(loss).backward()

            # 梯度裁剪
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            # 优化器 + scheduler
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(sentiments.cpu().numpy())

            pbar.set_postfix({"loss": loss.item()})

        return total_loss / len(self.train_loader), accuracy_score(trues, preds)

    # validation
    def eval_loop(self, desc="Validating"):
        self.model.eval()
        total_loss = 0
        preds, trues = [], []

        pbar = tqdm(self.val_loader, desc=desc)
        with torch.no_grad():
            for batch in pbar:
                token_seqs = batch["token_seq"].to(self.device)
                attn_masks = batch["attn_mask"].to(self.device)
                sentiments = batch["sentiment"].to(self.device)

                with autocast():
                    logits = self.model(token_seqs, attention_mask=attn_masks).logits
                    loss = self.criterion(logits, sentiments)

                total_loss += loss.item()
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                trues.extend(sentiments.cpu().numpy())

                pbar.set_postfix({"loss": loss.item()})

        return total_loss / len(self.val_loader), accuracy_score(trues, preds)

    # train + validate
    def fit(self, train_data, val_data):
        for ep in range(self.epochs):
            print(f"\n========== Epoch {ep+1}/{self.epochs} ==========")

            tr_loss, tr_acc = self.train_loop()
            val_loss, val_acc = self.eval_loop()

            self.train_losses.append(tr_loss)
            self.train_accs.append(tr_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            print(f"Train Loss={tr_loss:.4f} | Train Acc={tr_acc:.4f}")
            print(f"Val   Loss={val_loss:.4f} | Val   Acc={val_acc:.4f}")

        # 训练完成保存模型
        torch.save(self.model.state_dict(), self.save_path)
        print("model had been saved to：", self.save_path)

        return self.train_losses, self.val_losses, self.train_accs, self.val_accs

    # test
    def test(self, data):
        test_loader = DataLoader(
            ReviewDataset(data, self.label2id),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=self.collate_fn,
        )
        return self.eval_loop()

    def predict(self, text):
        self.model.eval()
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits
        pred = torch.argmax(logits, dim=1).item()
        return self.id2label[pred]

    def plot_curves(self, save_path="train_val_curves.png"):
        plt.figure(figsize=(12, 5))

        x = np.arange(1, self.epochs + 1)

        # ---- Loss subplot ----
        plt.subplot(1, 2, 1)
        plt.plot(x, self.train_losses, marker="o", label="Train Loss")
        plt.plot(x, self.val_losses, marker="s", label="Validation Loss")
        plt.title("Train / Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid()
        plt.legend()

        # ---- Accuracy subplot ----
        plt.subplot(1, 2, 2)
        plt.plot(x, self.train_accs, marker="o", label="Train Accuracy")
        plt.plot(x, self.val_accs, marker="s", label="Validation Accuracy")
        plt.title("Train / Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.ylim(min(min(self.train_accs), min(self.val_accs))-0.05, 1.05)
        plt.grid()
        plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.show()
        print("Training curve had been saved to：", save_path)


if __name__ == "__main__":
    with open("dataset.csv", "r", encoding="utf-8") as f:
        data = list(csv.DictReader(f))

    train_data, val_data = train_test_split(data, test_size=0.4, random_state=88, stratify=[d["sentiment"] for d in data])
    clf = SentimentClassifier(lr=5e-5, batch_size=32, epochs=15, train_data=train_data, val_data=val_data,save_path="sentiment_model.pt")

    loss, acc = clf.test(val_data)
    print(f"\nBefore training: Test Loss={loss:.4f},  Test Acc={acc:.4f}")

    train_losses, val_losses, train_accs, val_accs = clf.fit(train_data, val_data)
    clf.plot_curves()

    loss, acc = clf.test(val_data)
    print(f"\nAfter training: Test Loss={loss:.4f},  Test Acc={acc:.4f}")

    # 单句推理
    print("\nExample prediction:", clf.predict("This movie is amazing!"))
