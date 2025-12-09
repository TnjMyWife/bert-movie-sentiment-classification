import random
import nltk
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.corpus import wordnet


def get_synonyms(word):
    synonyms = set()

    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            lemma_name = lemma.name().replace("_", " ").lower()
            if lemma_name != word.lower():
                synonyms.add(lemma_name)

    return list(synonyms)


def synonym_replacement(sentence, n):
    words = sentence.split()
    new_words = words.copy()
    random.shuffle(words)
    num_replaced = 0

    for random_word in words:
        synonyms = get_synonyms(random_word)
        if len(synonyms) >= 1:
            synonym = random.choice(synonyms)
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:
            break

    sentence = ' '.join(new_words)
    return sentence


def random_insertion(sentence, n):
    words = sentence.split()
    new_words = words.copy()

    for _ in range(n):
        add_word(new_words)

    sentence = ' '.join(new_words)
    return sentence


def add_word(new_words):
    synonyms = []
    counter = 0

    while len(synonyms) < 1:
        random_word = new_words[random.randint(0, len(new_words) - 1)]
        synonyms = get_synonyms(random_word)
        counter += 1
        if counter >= 10:
            return

    random_synonym = random.choice(synonyms)
    random_idx = random.randint(0, len(new_words) - 1)
    new_words.insert(random_idx, random_synonym)


def random_swap(sentence, n):
    words = sentence.split()
    new_words = words.copy()

    for _ in range(n):
        new_words = swap_word(new_words)

    sentence = ' '.join(new_words)
    return sentence


def swap_word(new_words):
    random_idx_1 = random.randint(0, len(new_words) - 1)
    random_idx_2 = random_idx_1
    counter = 0

    while random_idx_2 == random_idx_1:
        random_idx_2 = random.randint(0, len(new_words) - 1)
        counter += 1
        if counter >= 3:
            return new_words

    new_words[random_idx_1], new_words[random_idx_2] = new_words[random_idx_2], new_words[random_idx_1]
    return new_words


def random_deletion(sentence, p):
    words = sentence.split()

    if len(words) == 1:
        return sentence

    new_words = [word for word in words if random.uniform(0, 1) > p]

    if len(new_words) == 0:
        return words[random.randint(0, len(words) - 1)]

    sentence = ' '.join(new_words)
    return sentence


def eda(sentence, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, alpha_rd=0.1, num_aug=4):
    words = sentence.split()
    num_words = len(words)

    n_sr = max(1, int(alpha_sr * num_words))
    n_ri = max(1, int(alpha_ri * num_words))
    n_rs = max(1, int(alpha_rs * num_words))
    p_rd = alpha_rd

    augmented_sentences = []

    # 同义词替换
    for _ in range(num_aug):
        a_sentence = synonym_replacement(sentence, n_sr)
        augmented_sentences.append(a_sentence)

    # 随机插入
    for _ in range(num_aug):
        a_sentence = random_insertion(sentence, n_ri)
        augmented_sentences.append(a_sentence)

    # 随机交换
    for _ in range(num_aug):
        a_sentence = random_swap(sentence, n_rs)
        augmented_sentences.append(a_sentence)

    # 随机删除
    for _ in range(num_aug):
        a_sentence = random_deletion(sentence, p_rd)
        augmented_sentences.append(a_sentence)

    augmented_sentences = [sentence] + augmented_sentences
    return augmented_sentences