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
VO_COL = "vo"      # vulgar/offensive

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True  # only if CUDA is available


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    build binary dataset
      target = 0 to NON_HATE  (hd=0, cv=0, vo=0)
      target = 1 to HD        (hd=1, cv=0, vo=0)
    """
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # clean missing
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # ensure int labels
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    # keep only NON_HATE and HD only
    def filter_two_classes(df):
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only  = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        return df[non_hate | hd_only].copy()

    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # map to binary target
    def map_target(df):
        df["target"] = np.where(df[HD_COL] == 1, 1, 0)  # 0=NON_HATE, 1=HD
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print class ratio before split
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()
    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()
    print(f"[Train] NON_HATE={tr0}  HD={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Test ] NON_HATE={te0}  HD={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    # validation split 
    train_df, val_df = train_test_split(
        train_bin,
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=42
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_bin.reset_index(drop=True)


def undersample_train_df(train_df):
    """
    random undersampling on the training set so both classes
    have count = minority class count
    """
    class_counts = train_df["target"].value_counts()
    min_count = class_counts.min()

    balanced = (
        train_df
        .groupby("target", group_keys=False)
        .apply(lambda x: x.sample(n=min_count, random_state=42))
    )

    return balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)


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
    # load NON_HATE vs HD data
    train_df, val_df, test_df = load_nonhate_vs_hd_data(TRAIN_FILE, TEST_FILE)

    print("\nOriginal train class counts:")
    print(train_df["target"].value_counts().sort_index())  # 0=NON_HATE, 1=HD

    # random undersampling 
    train_df_bal = undersample_train_df(train_df)

    print("\nAfter random undersampling (train):")
    print(train_df_bal["target"].value_counts().sort_index())
    print()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df_bal, val_df, test_df, tokenizer)

    # standard BERT classifier 
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification",
    )

    training_args = TrainingArguments(
        output_dir="./_tmp",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    # evaluation on original test set
    preds = trainer.predict(ds["test"])
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "HD"],
        digits=4
    )

    print(report)


if __name__ == "__main__":
    train_and_report()
