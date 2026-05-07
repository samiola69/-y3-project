import math
import os
import random
from typing import Iterator, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader
from sklearn.metrics import classification_report, precision_recall_curve
from sklearn.model_selection import train_test_split

from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as ds_set_verbosity_error
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging


# eeduce unnecessary Hugging Face and datasets output
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"


DATA_FILE = r"C:\Users\samio\Desktop\Year 3 project\Davidson\labeled_data.csv"

TEXT_COL = "tweet"
LABEL_COL = "class"

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True
SEED = 42

# softer than 1:1 balancing
# a ratio of 3 means each batch aims for around 3 OFFENSIVE examples per 1 HATE example
MAJORITY_TO_MINORITY_RATIO = 3

# this allows the final decision threshold to be chosen using validation F1
TUNE_THRESHOLD_ON_VALIDATION = True


class RatioBatchSampler(BatchSampler):
    """
    creates semi-balanced batches during training
    the full dataset is not resampled, but each batch has a controlled class ratio
    """

    def __init__(
        self,
        labels: List[int],
        batch_size: int,
        majority_to_minority_ratio: int = 3,
        seed: int = 42
    ):
        if batch_size < 2:
            raise ValueError("BATCH_SIZE must be at least 2.")

        if majority_to_minority_ratio < 1:
            raise ValueError("majority_to_minority_ratio must be >= 1.")

        self.labels = np.asarray(labels)
        self.batch_size = batch_size
        self.ratio = majority_to_minority_ratio
        self.seed = seed
        self.epoch = 0

        # class 0 is OFFENSIVE and class 1 is HATE in this experiment
        self.class0_idx = np.where(self.labels == 0)[0].tolist()
        self.class1_idx = np.where(self.labels == 1)[0].tolist()

        if len(self.class0_idx) == 0 or len(self.class1_idx) == 0:
            raise ValueError("Both classes must be present to build ratio batches.")

        self.majority_idx = self.class0_idx
        self.minority_idx = self.class1_idx

        # Work out how many examples from each class should appear in a batch.
        self.minority_per_batch = max(1, round(batch_size / (self.ratio + 1)))
        self.majority_per_batch = batch_size - self.minority_per_batch

        if self.majority_per_batch <= 0:
            raise ValueError("Invalid batch composition. Increase batch size or ratio.")

        self.num_batches = math.ceil(len(self.majority_idx) / self.majority_per_batch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)

        maj = self.majority_idx.copy()
        mino = self.minority_idx.copy()

        rng.shuffle(maj)
        rng.shuffle(mino)

        # make sure there are enough examples to form all batches
        # the minority class may be reused because it is smaller
        maj_needed = self.num_batches * self.majority_per_batch

        if len(maj) < maj_needed:
            maj.extend(
                rng.choices(
                    self.majority_idx,
                    k=maj_needed - len(maj)
                )
            )
        else:
            maj = maj[:maj_needed]

        min_needed = self.num_batches * self.minority_per_batch

        if len(mino) < min_needed:
            mino.extend(
                rng.choices(
                    self.minority_idx,
                    k=min_needed - len(mino)
                )
            )
        else:
            mino = mino[:min_needed]

        # create each batch using the planned majority/minority mix
        for b in range(self.num_batches):
            maj_slice = maj[
                b * self.majority_per_batch:(b + 1) * self.majority_per_batch
            ]

            min_slice = mino[
                b * self.minority_per_batch:(b + 1) * self.minority_per_batch
            ]

            batch = maj_slice + min_slice
            rng.shuffle(batch)

            yield batch

    def __len__(self) -> int:
        return self.num_batches


class RatioBatchTrainer(Trainer):
    """
    custom Trainer that replaces the normal training dataloader
    with the semi balanced batch sampler
    """

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        labels = self.train_dataset["labels"]

        batch_sampler = RatioBatchSampler(
            labels=labels,
            batch_size=self.args.train_batch_size,
            majority_to_minority_ratio=MAJORITY_TO_MINORITY_RATIO,
            seed=SEED,
        )

        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


def load_davidson_hate_vs_offensive(data_path):
    """
    loads the Davidson dataset and prepares a binary offensive language vs hate speech task
    """

    df = pd.read_csv(data_path)

    # keep usable text and labels only
    df = df.dropna(subset=[TEXT_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    # keep only class 0 and class 1
    # class 2 labelled as neither is removed
    df = df[df[LABEL_COL].isin([0, 1])].copy()

    # remap labels
    # davidson class 0 = hate speech, class 1 = offensive language
    # New target: 0 = OFFENSIVE, 1 = HATE
    df["target"] = np.where(df[LABEL_COL] == 0, 1, 0)

    df = df[[TEXT_COL, "target"]].reset_index(drop=True)

    # show class balance before and after splitting
    full0 = (df["target"] == 0).sum()
    full1 = (df["target"] == 1).sum()

    print(f"[Full data  ] OFFENSIVE={full0}  HATE={full1}  ratio={(full0 / max(full1, 1)):.2f}:1")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["target"],
        random_state=SEED,
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["target"],
        random_state=SEED,
    )

    tr0 = (train_df["target"] == 0).sum()
    tr1 = (train_df["target"] == 1).sum()
    va0 = (val_df["target"] == 0).sum()
    va1 = (val_df["target"] == 1).sum()
    te0 = (test_df["target"] == 0).sum()
    te1 = (test_df["target"] == 1).sum()

    print(f"[Train split] OFFENSIVE={tr0}  HATE={tr1}  ratio={(tr0 / max(tr1, 1)):.2f}:1")
    print(f"[Val split  ] OFFENSIVE={va0}  HATE={va1}  ratio={(va0 / max(va1, 1)):.2f}:1")
    print(f"[Test split ] OFFENSIVE={te0}  HATE={te1}  ratio={(te0 / max(te1, 1)):.2f}:1")

    print(
        f"Training batches will use about {MAJORITY_TO_MINORITY_RATIO}:1 OFFENSIVE:HATE "
        f"with batch size {BATCH_SIZE}."
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the dataframes into tokenised Hugging Face datasets
    """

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

    # tokenise tweets and prepare labels for the Trainer
    ds = ds.map(tok_fn, batched=True)
    ds = ds.rename_column("target", "labels")
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return ds


def best_threshold_for_f1(y_true, positive_probs):
    """
    finds the threshold that gives the best HATE F1-score on the validation set
    """

    precisions, recalls, thresholds = precision_recall_curve(
        y_true,
        positive_probs
    )

    # the last precision/recall point has no matching threshold, so it is excluded
    f1s = (
        2 * precisions[:-1] * recalls[:-1]
        / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    )

    best_idx = int(np.argmax(f1s))

    return (
        float(thresholds[best_idx]),
        float(f1s[best_idx]),
        float(precisions[best_idx]),
        float(recalls[best_idx])
    )


def train_and_report():
    """
    runs the semi balanced batch experiment on the Davidson dataset
    """

    train_df, val_df, test_df = load_davidson_hate_vs_offensive(DATA_FILE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # load BERT with a two class classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification",
    )

    training_args = TrainingArguments(
        output_dir="./semi_balanced_batch_results_davidson",
        overwrite_output_dir=True,
        save_strategy="no",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=10,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )

    # use the custom Trainer so batches follow the semi-balanced ratio
    trainer = RatioBatchTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    # tune the decision threshold on validation data
    threshold = 0.5

    if TUNE_THRESHOLD_ON_VALIDATION:
        val_preds = trainer.predict(ds["validation"])
        val_logits = val_preds.predictions

        # probability for class 1, which is HATE
        val_probs = torch.softmax(
            torch.tensor(val_logits),
            dim=-1
        ).numpy()[:, 1]

        threshold, best_f1, best_p, best_r = best_threshold_for_f1(
            val_preds.label_ids,
            val_probs
        )

        print(
            f"[Validation] Best HATE threshold={threshold:.4f}  "
            f"F1={best_f1:.4f}  P={best_p:.4f}  R={best_r:.4f}"
        )

    # evaluate on the unchanged test set using the selected threshold
    test_preds = trainer.predict(ds["test"])

    y_true = test_preds.label_ids
    test_logits = test_preds.predictions

    test_probs = torch.softmax(
        torch.tensor(test_logits),
        dim=-1
    ).numpy()[:, 1]

    y_pred = (test_probs >= threshold).astype(int)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["OFFENSIVE", "HATE"],
        digits=4,
    )

    print("Classification Report (Undersampling)")
    print(report)


if __name__ == "__main__":
    train_and_report()