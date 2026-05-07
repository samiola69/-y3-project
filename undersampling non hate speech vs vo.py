import os
import math
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

import torch
from torch.utils.data import DataLoader, Sampler

from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as ds_set_verbosity_error
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging

# silence HF + Datasets logs/progress bars
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

TEXT_COL = "text"
HD_COL = "hd"
CV_COL = "cv"
VO_COL = "vo"

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True
SEED = 42

# softer than 1:1
MAJORITY_TO_MINORITY_RATIO = 3   # 3:1 NON_HATE:VO


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_nonhate_vs_vo_data(train_path, test_path):
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    def filter_two_classes(df):
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        vo_only = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 1)
        return df[non_hate | vo_only].copy()

    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    train_bin["target"] = np.where(train_bin[VO_COL] == 1, 1, 0)
    test_bin["target"] = np.where(test_bin[VO_COL] == 1, 1, 0)

    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()
    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()
    print(f"[Train] NON_HATE={tr0}  VO={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Test ] NON_HATE={te0}  VO={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    train_df, val_df = train_test_split(
        train_bin[[TEXT_COL, "target"]],
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=SEED
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_bin[[TEXT_COL, "target"]].reset_index(drop=True)


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    ds = ds.map(tok_fn, batched=True)
    ds = ds.rename_column("target", "labels")
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


class RatioBatchSampler(Sampler):
    """
    Semi-balanced batches.
    Example with ratio=3 and batch_size=16:
      12 NON_HATE + 4 VO per batch
    """
    def __init__(self, labels, batch_size, majority_to_minority_ratio=3, minority_class=1, seed=42):
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.ratio = majority_to_minority_ratio
        self.minority_class = minority_class
        self.majority_class = 1 - minority_class
        self.seed = seed

        # minority count per batch
        self.min_per_batch = max(1, batch_size // (self.ratio + 1))
        self.maj_per_batch = batch_size - self.min_per_batch

        self.minority_idx = np.where(self.labels == self.minority_class)[0].tolist()
        self.majority_idx = np.where(self.labels == self.majority_class)[0].tolist()

        if len(self.minority_idx) == 0 or len(self.majority_idx) == 0:
            raise ValueError("Both classes must be present in training data.")

        self.num_batches = math.ceil(len(self.majority_idx) / self.maj_per_batch)

    def __iter__(self):
        rng = random.Random(self.seed + random.randint(0, 10_000_000))

        maj = self.majority_idx.copy()
        mino = self.minority_idx.copy()

        rng.shuffle(maj)
        rng.shuffle(mino)

        maj_needed = self.num_batches * self.maj_per_batch
        min_needed = self.num_batches * self.min_per_batch

        if len(maj) < maj_needed:
            maj.extend(rng.choices(self.majority_idx, k=maj_needed - len(maj)))
        else:
            maj = maj[:maj_needed]

        if len(mino) < min_needed:
            mino.extend(rng.choices(self.minority_idx, k=min_needed - len(mino)))
        else:
            mino = mino[:min_needed]

        for b in range(self.num_batches):
            maj_slice = maj[b * self.maj_per_batch:(b + 1) * self.maj_per_batch]
            min_slice = mino[b * self.min_per_batch:(b + 1) * self.min_per_batch]
            batch = maj_slice + min_slice
            rng.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches


class RatioBatchTrainer(Trainer):
    def get_train_dataloader(self):
        batch_sampler = RatioBatchSampler(
            labels=self.train_dataset["labels"],
            batch_size=self.args.per_device_train_batch_size,
            majority_to_minority_ratio=MAJORITY_TO_MINORITY_RATIO,
            minority_class=1,
            seed=SEED
        )

        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


def find_best_threshold(y_true, y_probs):
    best_t = 0.5
    best_f1 = -1.0
    for t in np.arange(0.10, 0.91, 0.01):
        y_pred = (y_probs >= t).astype(int)
        f1 = f1_score(y_true, y_pred, pos_label=1)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t, best_f1


def train_and_report():
    set_seed(SEED)

    train_df, val_df, test_df = load_nonhate_vs_vo_data(TRAIN_FILE, TEST_FILE)

    print("\nOriginal train class counts:")
    print(train_df["target"].value_counts().sort_index())
    print(f"\nUsing semi-balanced mini-batches ({MAJORITY_TO_MINORITY_RATIO}:1 NON_HATE:VO)")
    print(f"Batch size = {BATCH_SIZE}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification",
    )

    training_args = TrainingArguments(
        output_dir="./semi_balanced_vo_results",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=10,
        report_to="none",
        seed=SEED,
    )

    trainer = RatioBatchTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    # tune threshold on validation
    val_preds = trainer.predict(ds["validation"])
    val_logits = torch.tensor(val_preds.predictions)
    val_probs = torch.softmax(val_logits, dim=-1)[:, 1].numpy()
    best_threshold, best_val_f1 = find_best_threshold(val_preds.label_ids, val_probs)

    # evaluate on test with tuned threshold
    test_preds = trainer.predict(ds["test"])
    test_logits = torch.tensor(test_preds.predictions)
    test_probs = torch.softmax(test_logits, dim=-1)[:, 1].numpy()
    y_true = test_preds.label_ids
    y_pred = (test_probs >= best_threshold).astype(int)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "VO"],
        digits=4
    )

    print("\n Classification Report")
    print(report)


if __name__ == "__main__":
    train_and_report()