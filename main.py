import os
import re
import csv
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from tqdm.auto import tqdm


# 设置随机种子
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 评论清洗
def clean_text(t):
    t = t.lower()  # 统一转小写
    t = re.sub(r"<.*?>", " ", t)  # 去 HTML
    t = re.sub(r"http\S+|www.\S+", " ", t)  # 去除网址
    t = re.sub(r"\s+[a-zA-Z]\s+", " ", t)  # 去除单个字母
    t = re.sub(r"[^A-Za-z0-9.,!? ]", " ", t)  # 保留常见字符
    t = re.sub(r"\s+", " ", t).strip()
    return t


# 数据增强：随机替换同义词
def augment_text(text, aug_prob=0.1):
    if random.random() > aug_prob:
        return text

    synonyms = {
        "good": "great", "great": "excellent", "bad": "terrible",
        "terrible": "awful", "happy": "pleased", "sad": "unhappy",
        "love": "like", "hate": "dislike", "best": "top", "worst": "bottom"
    }

    words = text.split()
    new_words = []
    for word in words:
        if word in synonyms and random.random() < 0.3:
            new_words.append(synonyms[word])
        else:
            new_words.append(word)
    return " ".join(new_words)


class ReviewDataset(Dataset):
    def __init__(self, data, label2id, augment=False):
        self.data = data
        self.label2id = label2id
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        review = clean_text(item["review"])         # 清洗
        if self.augment:
            review = augment_text(review)           # 增强

        return review, self.label2id[item["sentiment"]]


class SentimentClassifier:
    def __init__(self, model_name, lr, batch_size, epochs, drop_out, weight_decay, patience, max_grad_norm,
                 train_data=None, val_data=None, test_data=None, save_path="sentiment_model.pt"):
        set_seed()

        self.lr = lr                        # 学习率
        self.batch_size = batch_size        # batchsize
        self.epochs = epochs                # epoch
        self.drop_out = drop_out            # drop out
        self.weight_decay = weight_decay    # 权重衰减
        self.save_path = save_path          # 模型保存路径
        self.patience = patience            # 早停耐心值
        self.max_grad_norm = max_grad_norm  # 梯度裁剪阈值

        self.label2id = {"negative": 0, "positive": 1}
        self.id2label = {0: "negative", 1: "positive"}

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Device：", self.device)

        # 模型与分词器
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            hidden_dropout_prob=drop_out                # 防止过拟合
        ).to(self.device)

        # 数据集
        self.train_loader = DataLoader(
            ReviewDataset(train_data, self.label2id, augment=True),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            collate_fn=self.collate_fn,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            ReviewDataset(val_data, self.label2id, augment=False),
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=self.collate_fn,
            drop_last=False,
        )
        self.test_loader = DataLoader(
            ReviewDataset(test_data, self.label2id, augment=False),
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=4,
            collate_fn=self.collate_fn,
        )

        # 优化器和损失
        no_decay = ['bias', 'LayerNorm.weight']             # 设置 bias 和 LayerNorm.weight 不使用 weight_decay
        optimizer_grouped_parameters = [
            {'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
             'weight_decay': self.weight_decay},
            {'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        self.optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.lr,
        )
        self.criterion = torch.nn.CrossEntropyLoss()

        # 学习率调度器
        total_steps = len(self.train_loader) * self.epochs
        warmup_steps = int(0.1 * total_steps)  # 10% warmup
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # 结果相关
        self.train_losses, self.val_losses = [], []
        self.train_accs, self.val_accs = [], []

        # 早停相关
        self.best_val_acc = 0.0
        self.early_stop_counter = 0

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
            "input_ids": enc["input_ids"],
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
            token_seqs = batch["input_ids"].to(self.device)
            attn_masks = batch["attn_mask"].to(self.device)
            sentiments = batch["sentiment"].to(self.device)

            logits = self.model(token_seqs, attention_mask=attn_masks).logits
            loss = self.criterion(logits, sentiments)

            # 优化器 + scheduler
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(sentiments.cpu().numpy())

            pbar.set_postfix({"loss": loss.item(), "lr": self.scheduler.get_last_lr()[0]})

        return total_loss / len(self.train_loader), accuracy_score(trues, preds)

    # validation
    def eval_loop(self, desc="Validating"):
        self.model.eval()
        total_loss = 0
        preds, trues = [], []

        pbar = tqdm(self.val_loader, desc=desc)
        with torch.no_grad():
            for batch in pbar:
                token_seqs = batch["input_ids"].to(self.device)
                attn_masks = batch["attn_mask"].to(self.device)
                sentiments = batch["sentiment"].to(self.device)

                logits = self.model(token_seqs, attention_mask=attn_masks).logits
                loss = self.criterion(logits, sentiments)

                total_loss += loss.item()
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                trues.extend(sentiments.cpu().numpy())

                pbar.set_postfix({"loss": loss.item()})

        return total_loss / len(self.val_loader), accuracy_score(trues, preds)

    # train + validate
    def trainer(self):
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

            # 保存最优模型+早停机制
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_acc': self.best_val_acc,
                    'epoch': ep + 1
                }, self.save_path)
                print(f"Best model saved! Current best val acc: {self.best_val_acc:.4f}")
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1
                print(f"Early stop counter: {self.early_stop_counter}/{self.patience}")
                if self.early_stop_counter >= self.patience:
                    print("Early stopping triggered!!!")
                    break

        # 加载最优模型
        checkpoint = torch.load(self.save_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"\nFinal best val accuracy: {checkpoint['best_acc']:.4f} (epoch {checkpoint['epoch']})")

        return self.train_losses, self.val_losses, self.train_accs, self.val_accs

    # test
    def test(self):
        # 替换验证loader并评估
        original_val_loader = self.val_loader
        self.val_loader = self.test_loader
        test_loss, test_acc = self.eval_loop(desc="Testing")
        self.val_loader = original_val_loader

        # 打印详细分类报告
        all_preds, all_trues = [], []
        self.model.eval()
        with torch.no_grad():
            for batch in self.test_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attn_mask"].to(self.device)
                labels = batch["sentiment"].to(self.device)
                outputs = self.model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                all_trues.extend(labels.cpu().numpy())

        print("\nClassification Report:")
        print(classification_report(all_trues, all_preds, target_names=["negative", "positive"]))

        return test_loss, test_acc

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

        x = np.arange(1, len(self.train_losses) + 1)

        # ---- Loss subplot ----
        plt.subplot(1, 2, 1)
        plt.plot(x, self.train_losses, marker="o", label="Train Loss")
        plt.plot(x, self.val_losses, marker="s", label="Validation Loss")
        plt.title("Train / Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(alpha=0.3)
        plt.legend()

        # ---- Accuracy subplot ----
        plt.subplot(1, 2, 2)
        plt.plot(x, self.train_accs, marker="o", label="Train Accuracy")
        plt.plot(x, self.val_accs, marker="s", label="Validation Accuracy")
        plt.title("Train / Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.ylim(min(min(self.train_accs), min(self.val_accs)), 1.0)  # 聚焦有效范围
        plt.grid(alpha=0.3)
        plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print("Training curve had been saved to：", save_path)


if __name__ == "__main__":
    with open("dataset.csv", "r", encoding="utf-8") as f:
        data = list(csv.DictReader(f))

    # 数据集划分比例（训练集70%，验证集15%，测试集15%）
    train_data, temp_data = train_test_split(
        data, test_size=0.3, random_state=88, stratify=[d["sentiment"] for d in data]
    )
    val_data, test_data = train_test_split(
        temp_data, test_size=0.5, random_state=88, stratify=[d["sentiment"] for d in temp_data]
    )
    print(f"Train size: {len(train_data)}, Val size: {len(val_data)}, Test size: {len(test_data)}")

    clf = SentimentClassifier(
        model_name='bert-base-uncased',
        lr=2e-5,
        batch_size=16,
        epochs=15,
        drop_out=0.3,
        weight_decay=0.01,
        patience=3,
        max_grad_norm=1.0,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        save_path="sentiment_model.pt")

    # 训练前评估
    init_loss, init_acc = clf.test()
    print(f"\nBefore training: Val Loss={init_loss:.4f},  Val Acc={init_acc:.4f}")

    train_losses, val_losses, train_accs, val_accs = clf.trainer()
    clf.plot_curves()

    # 测试集评估
    test_loss, test_acc = clf.test()
    print(f"\nFinal Test Result - Loss={test_loss:.4f},  Accuracy={test_acc:.4f}")

    # 单句推理
    print("\nExample prediction:", clf.predict("This movie is amazing!"))
