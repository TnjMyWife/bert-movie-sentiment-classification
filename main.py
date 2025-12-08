import os
import re
import csv
import random
import argparse
import numpy as np
from matplotlib import pyplot as plt
from tqdm.auto import tqdm

import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


# 在各进程间收集变长1D tensor（用于收集prediction和label，统计Acc）
# 仅返回给rank 0 完整的concatenated tensor
def gather_tensors(tensor, local_len, device):
    # 先收集每个rank的1D张量长度
    local_len_t = torch.tensor([local_len], device=device)
    world_size = dist.get_world_size()
    lengths = [torch.zeros_like(local_len_t) for _ in range(world_size)]
    dist.all_gather(lengths, local_len_t)
    lengths = [int(l.item()) for l in lengths]
    max_len = max(lengths)

    # 各自padding到最长长度，以方便all_gather
    if local_len < max_len:
        pad = torch.zeros(max_len - local_len, dtype=tensor.dtype, device=device)
        tensor_pad = torch.cat([tensor, pad], dim=0)
    else:
        tensor_pad = tensor

    # gather
    gathered = [torch.zeros_like(tensor_pad) for _ in range(world_size)]
    dist.all_gather(gathered, tensor_pad)

    # 主进程拼接并返回
    if is_main_process():
        parts = []
        for i, g in enumerate(gathered):
            parts.append(g[:lengths[i]].cpu())
        return torch.cat(parts, dim=0).numpy()
    else:
        return None


# 数据清洗，把一些无关的HTML标签去掉
def clean_text(t):
    t = t.lower()                                             # 统一转小写
    t = re.sub(r"<.*?>", " ", t)                # 去 HTML
    t = re.sub(r"http\S+|www.\S+", " ", t)      # 去除网址
    t = re.sub(r"\s+[a-zA-Z]\s+", " ", t)       # 去除单个字母
    t = re.sub(r"[^A-Za-z0-9.,!? ]", " ", t)    # 保留常见字符
    t = re.sub(r"\s+", " ", t).strip()
    return t


# 简单的数据增强，情感同义词替换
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
        review = clean_text(item["review"])                 # 清洗
        if self.augment:
            review = augment_text(review)                   # 增强
        return review, self.label2id[item["sentiment"]]


class SentimentClassifier:
    def __init__(self, args, train_data=None, val_data=None, test_data=None):
        set_seed(args.seed)
        self.args = args

        # label id 映射字典
        self.label2id = {"negative": 0, "positive": 1}
        self.id2label = {0: "negative", 1: "positive"}

        self.distributed = dist.is_available() and dist.is_initialized()        # 是否多GPU训练
        if self.distributed:
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        else:
            self.rank = 0
            self.world_size = 1

        # 确定 device
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            self.device = torch.device(f"cuda:{local_rank}")
        else:
            self.device = torch.device("cpu")

        print("Device:", self.device, "  Rank:", self.rank, "  World size:", self.world_size)

        # tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(args.model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=2,
            hidden_dropout_prob=args.drop_out           # 防止过拟合
        ).to(self.device)

        # 多GPU需包装成DDP模型
        if self.distributed:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[local_rank], output_device=local_rank)

        # datasets and samplers
        self.train_dataset = ReviewDataset(train_data, self.label2id, augment=True)
        self.val_dataset = ReviewDataset(val_data, self.label2id, augment=False)
        self.test_dataset = ReviewDataset(test_data, self.label2id, augment=False)
        self.train_sampler = DistributedSampler(self.train_dataset) if self.distributed else None
        self.val_sampler = DistributedSampler(self.val_dataset, shuffle=False) if self.distributed else None
        self.test_sampler = DistributedSampler(self.test_dataset, shuffle=False) if self.distributed else None

        # dataloaders
        num_workers = args.num_workers
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=args.batch_size,
            sampler=self.train_sampler,
            shuffle=(self.train_sampler is None),
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=self.collate_fn,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=args.batch_size * 2,
            sampler=self.val_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=self.collate_fn,
            drop_last=False,
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=args.batch_size * 2,
            sampler=self.test_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=self.collate_fn,
        )

        # optimizer & loss
        no_decay = ['bias', 'LayerNorm.weight']                     # 设置bias和LayerNorm.weight不使用weight_decay
        optimizer_grouped_parameters = [
            {'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
             'weight_decay': args.weight_decay},
            {'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr)
        self.criterion = torch.nn.CrossEntropyLoss()

        # 学习率调度器
        total_steps = len(self.train_loader) * args.epochs
        warmup_steps = int(args.warmup_ratio * total_steps)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # 训练相关
        self.train_losses, self.val_losses = [], []
        self.train_accs, self.val_accs = [], []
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

    def train_loop(self):
        # DDP训练过程中，数据集的shuffle依赖于epoch，否则每个epoch中，单GPU看到的数据的顺序不变的
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(self.args.epoch)

        self.model.train()
        total_loss = 0.0
        preds, trues = [], []

        pbar = tqdm(self.train_loader, desc=f"Training (rank {self.rank})") if is_main_process() else self.train_loader
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attn_mask = batch["attn_mask"].to(self.device, non_blocking=True)
            labels = batch["sentiment"].to(self.device, non_blocking=True)

            outputs = self.model(input_ids, attention_mask=attn_mask)
            logits = outputs.logits
            loss = self.criterion(logits, labels)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()             # DDP会在此处将每个GPU的梯度进行汇总平均并更新到每个GPU上
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)      # 梯度裁剪避免梯度爆炸

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(labels.cpu().numpy())

            if is_main_process():
                pbar.set_postfix({"loss": loss.item(), "lr": self.scheduler.get_last_lr()[0]})

        # 从每个GPU收集预测信息，以便统计准确率
        if self.distributed:
            # local tensors
            pred_t = torch.tensor(preds, dtype=torch.long, device=self.device) if len(preds) > 0 else torch.tensor([], dtype=torch.long, device=self.device)
            true_t = torch.tensor(trues, dtype=torch.long, device=self.device) if len(trues) > 0 else torch.tensor([], dtype=torch.long, device=self.device)

            all_preds = gather_tensors(pred_t, pred_t.size(0), self.device)
            all_trues = gather_tensors(true_t, true_t.size(0), self.device)

            if is_main_process():
                tr_acc = accuracy_score(all_trues, all_preds)
            else:
                tr_acc = None
        else:
            tr_acc = accuracy_score(trues, preds)

        return total_loss / len(self.train_loader), tr_acc

    def eval_loop(self, loader, desc="Validating"):
        self.model.eval()
        total_loss = 0.0
        preds, trues = [], []

        pbar = tqdm(loader, desc=f"{desc} (rank {self.rank})") if is_main_process() else loader
        with torch.no_grad():
            for batch in pbar:
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attn_mask = batch["attn_mask"].to(self.device, non_blocking=True)
                labels = batch["sentiment"].to(self.device, non_blocking=True)

                outputs = self.model(input_ids, attention_mask=attn_mask)
                logits = outputs.logits
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                trues.extend(labels.cpu().numpy())

                if is_main_process():
                    pbar.set_postfix({"loss": loss.item()})

        # 从每个GPU收集预测信息，以便统计准确率
        if self.distributed:
            pred_t = torch.tensor(preds, dtype=torch.long, device=self.device) if len(preds) > 0 else torch.tensor([], dtype=torch.long, device=self.device)
            true_t = torch.tensor(trues, dtype=torch.long, device=self.device) if len(trues) > 0 else torch.tensor([], dtype=torch.long, device=self.device)

            all_preds = gather_tensors(pred_t, pred_t.size(0), self.device)
            all_trues = gather_tensors(true_t, true_t.size(0), self.device)

            if is_main_process():
                val_acc = accuracy_score(all_trues, all_preds)
            else:
                val_acc = None
        else:
            val_acc = accuracy_score(trues, preds)

        return total_loss / len(loader), val_acc

    def trainer(self):
        for ep in range(self.args.epochs):
            self.args.epoch = ep
            if is_main_process():
                print(f"\n========== Epoch {ep+1}/{self.args.epochs} ==========")

            tr_loss, tr_acc = self.train_loop()
            val_loss, val_acc = self.eval_loop(self.val_loader, desc="Validating")

            # 主进程负责模型保存
            if is_main_process():
                self.train_losses.append(tr_loss)
                self.train_accs.append(tr_acc)
                self.val_losses.append(val_loss)
                self.val_accs.append(val_acc)

                print(f"Train Loss={tr_loss:.4f} | Train Acc={tr_acc:.4f}")
                print(f"Val   Loss={val_loss:.4f} | Val   Acc={val_acc:.4f}")

                # 阻塞等待所有进程完成该轮训练
                if self.distributed:
                    dist.barrier()

                    # 保存最优模型
                    if val_acc > self.best_val_acc:
                        self.best_val_acc = val_acc
                        torch.save({
                            'model_state_dict': self.model.module.state_dict() if hasattr(self.model,
                                                                                          "module") else self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'best_acc': self.best_val_acc,
                            'epoch': ep + 1
                        }, self.args.save_path)
                        print(f"Best model saved! Current best val acc: {self.best_val_acc:.4f}")
                        self.early_stop_counter = 0
                    else:
                        # 早停更新
                        self.early_stop_counter += 1
                        print(f"Early stop counter: {self.early_stop_counter}/{self.args.patience}")
                        if self.early_stop_counter >= self.args.patience:       # 超过耐心值停止训练
                            print("Early stopping triggered!!!")
                            break
            else:
                # 非主进程等待模型保存
                if self.distributed:
                    dist.barrier()

        # 主进程加载最优模型
        if is_main_process():
            checkpoint = torch.load(self.args.save_path, map_location="cpu")
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = None

        # 统一模型
        if self.distributed:
            # 广播模型权重
            state_dict = dist.broadcast_object_list([state_dict], src=0)[0] if not is_main_process() else state_dict
            # set model parameters
            if hasattr(self.model, "module"):
                self.model.module.load_state_dict(state_dict)
            else:
                self.model.load_state_dict(state_dict)
        else:
            if hasattr(self.model, "module"):
                self.model.module.load_state_dict(state_dict)
            else:
                self.model.load_state_dict(state_dict)

        if is_main_process():
            self.plot_curves()
            print(f"\nFinal best val accuracy: {checkpoint['best_acc']:.4f} (epoch {checkpoint['epoch']})")

        if self.distributed:
            dist.barrier()

        print("Training finished!Ready to test...")
        return self.train_losses, self.val_losses, self.train_accs, self.val_accs

    def test(self):
        test_loss, test_acc = self.eval_loop(self.test_loader, desc="Testing")

        all_preds = None
        all_trues = None

        self.model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in self.test_loader:
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attn_mask = batch["attn_mask"].to(self.device, non_blocking=True)
                labels = batch["sentiment"].to(self.device, non_blocking=True)

                outputs = self.model(input_ids, attention_mask=attn_mask)
                logits = outputs.logits
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                trues.extend(labels.cpu().numpy())

        # 收集预测值和真值
        if self.distributed:
            pred_t = torch.tensor(preds, dtype=torch.long, device=self.device) if len(preds) > 0 else torch.tensor([], dtype=torch.long, device=self.device)
            true_t = torch.tensor(trues, dtype=torch.long, device=self.device) if len(trues) > 0 else torch.tensor([], dtype=torch.long, device=self.device)

            gathered_preds = gather_tensors(pred_t, pred_t.size(0), self.device)
            gathered_trues = gather_tensors(true_t, true_t.size(0), self.device)

            if is_main_process():
                all_preds = gathered_preds
                all_trues = gathered_trues
        else:
            all_preds = np.array(preds)
            all_trues = np.array(trues)

        if is_main_process():
            print("\nClassification Report:")
            print(classification_report(all_trues, all_preds, target_names=["negative", "positive"]))

        return test_loss, test_acc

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


def setup_distributed():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        return True
    else:
        return False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--drop_out", type=float, default=0.3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_path", type=str, default="sentiment_model.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = parse_args()

    # 分布式环境初始化
    distributed_inited = False
    if torch.cuda.is_available():
        try:
            distributed_inited = setup_distributed()
        except Exception as e:
            print("Warning: distributed init failed:", e)
            distributed_inited = False

    # 读取数据集
    with open("dataset.csv", "r", encoding="utf-8") as f:
        data = list(csv.DictReader(f))

    # 数据集划分，6:2:2，stratify保证正负样本平衡
    train_data, temp_data = train_test_split(
        data, test_size=0.4, random_state=88, stratify=[d["sentiment"] for d in data]
    )
    val_data, test_data = train_test_split(
        temp_data, test_size=0.5, random_state=88, stratify=[d["sentiment"] for d in temp_data]
    )

    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Train size: {len(train_data)}, Val size: {len(val_data)}, Test size: {len(test_data)}")

    clf = SentimentClassifier(args, train_data=train_data, val_data=val_data, test_data=test_data)

    # 训练前测试
    init_loss, init_acc = clf.test()
    if is_main_process():
        print(f"\nBefore training: Val Loss={init_loss:.4f},  Val Acc={init_acc:.4f}")

    # 训练
    train_losses, val_losses, train_accs, val_accs = clf.trainer()

    # 测试
    test_loss, test_acc = clf.test()
    if is_main_process():
        print(f"\nFinal Test Result - Loss={test_loss:.4f},  Accuracy={test_acc:.4f}")

    # cleanup
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
