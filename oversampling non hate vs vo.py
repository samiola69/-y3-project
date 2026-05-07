import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch

from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as ds_set_verbosity_error
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging
from sklearn.metrics import classification_report

# silence HF + Datasets logs/progress bars
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech
VO_COL = "vo"      # violence-oriented / target class here

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True
RANDOM_SEED = 42


def load_nonhate_vs_vo_data(train_path, test_path):
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # require text + all three label flags
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # ensure ints
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    # two classes
    # 0 = NON_HATE: hd=0, cv=0, vo=0
    # 1 = VO only:   hd=0, cv=0, vo=1
    def filter_two_classes(df):
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        vo_only   = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 1)
        return df[non_hate | vo_only].copy()

    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # map target label
    def map_target(df):
        df["target"] = np.where(df[VO_COL] == 1, 1, 0)
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print original ratios
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()
    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Original Train] NON_HATE={tr0}  VO={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Original Test ] NON_HATE={te0}  VO={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    # split first
    train_df, val_df = train_test_split(
        train_bin,
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=RANDOM_SEED
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_bin.reset_index(drop=True)
    )


def random_oversample_train(train_df, seed=42):
    """
    randomly oversample the minority class in the training set only
    to create a 1:1 balanced training distribution
    """
    majority = train_df[train_df["target"] == 0].copy()  # NON_HATE
    minority = train_df[train_df["target"] == 1].copy()  # VO

    n_majority = len(majority)

    # oversample minority WITH replacement
    minority_oversampled = minority.sample(
        n=n_majority,
        replace=True,
        random_state=seed
    )

    balanced_train = pd.concat([majority, minority_oversampled], axis=0)
    balanced_train = balanced_train.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    b0 = (balanced_train["target"] == 0).sum()
    b1 = (balanced_train["target"] == 1).sum()
    print(f"[Balanced Train] NON_HATE={b0}  VO={b1}  ratio={(b0 / max(b1,1)):.2f}:1")

    return balanced_train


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


def train_and_report():
    train_df, val_df, test_df = load_nonhate_vs_vo_data(TRAIN_FILE, TEST_FILE)

    # apply random oversampling ONLY to training set
    train_df_balanced = random_oversample_train(train_df, seed=RANDOM_SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df_balanced, val_df, test_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    training_args = TrainingArguments(
        output_dir="./_tmp",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    preds = trainer.predict(ds["test"])
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "VO"],
        digits=4
    )

    print("Classification Report (Random Oversampling)")
    print(report)


if __name__ == "__main__":
    train_and_report()