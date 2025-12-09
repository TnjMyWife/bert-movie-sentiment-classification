import csv
from sklearn.model_selection import train_test_split
import nlpaug.augmenter.word as naw
import nlpaug.flow as naf
from tqdm import tqdm

def save_dataset_to_csv(filename, data):
    """
    将数据写入 CSV 文件。
    data 为 [{ "review": xxx, "sentiment": yyy}, ...]
    """
    with open(filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "sentiment"])
        writer.writeheader()
        for item in data:
            writer.writerow(item)


def load_dataset_from_csv(filename):
    """
    从 CSV 读取数据，返回 List[Dict]
    """
    with open(filename, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))



def augment_train_data_offline(train_data, num_aug=2):
    """
    对原始train_data进行离线数据增强。
    每条样本生成num_aug条增强样本。
    返回：原样本+增强样本的新数据列表。
    """
    print(f"Offline data augmentation: each sample -> {num_aug} augmented samples")

    aug_pipeline = naf.Sequential([
        naw.ContextualWordEmbsAug(                  # 基于bert的上下文相关替换词
            model_path='bert-base-uncased',
            action='substitute',
            device='cuda',
            aug_p=0.1
        ),
        naw.RandomWordAug(action='swap', aug_p=0.05),           # 随机交换
        naw.RandomWordAug(action='delete', aug_p=0.05),         # 随机删除
    ])

    augmented = []

    for item in tqdm(train_data, desc="Augmenting train data"):
        origin_review = item["review"]
        sentiment = item["sentiment"]

        # 原样本保留
        augmented.append({
            "review": origin_review,
            "sentiment": sentiment
        })

        # 生成num_aug条增强
        for _ in range(num_aug):
            try:
                aug_text = aug_pipeline.augment(origin_review)
                augmented.append({
                    "review": aug_text,
                    "sentiment": sentiment
                })
            except Exception as e:
                # 如果增强失败，保留原文本
                augmented.append({
                    "review": origin_review,
                    "sentiment": sentiment
                })
                continue

    print(f"Original: {len(train_data)}, After augmentation: {len(augmented)}")
    return augmented


if __name__ == "__main__":
    # 读取数据集
    data = load_dataset_from_csv("datasets/dataset.csv")

    # 数据集划分，6:2:2，stratify保证正负样本平衡
    train_data, temp_data = train_test_split(
        data, test_size=0.4, random_state=0, stratify=[d["sentiment"] for d in data]
    )
    val_data, test_data = train_test_split(
        temp_data, test_size=0.5, random_state=0, stratify=[d["sentiment"] for d in temp_data]
    )
    # save_dataset_to_csv("datasets/train_raw.csv", train_data)
    # save_dataset_to_csv("datasets/val.csv", val_data)
    # save_dataset_to_csv("datasets/test.csv", test_data)

    train_data = augment_train_data_offline(train_data, num_aug=2)

    save_dataset_to_csv("datasets/train_augmented.csv", train_data)


