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
HD_COL = "hd"      # name of the "human degradation" flag column
VO_COL = "vo"      # name of the "vulgar/offensive" flag column

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True  # only if CUDA is available


'''
    loads two TSV files ,drops rows with missing critical fields
    filters to XOR rows, maps XOR to a single target label, and returns
    (train_df, val_df, test_df) with a held-out validation split from train
'''
def load_xor_data(train_path, test_path):
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # clean missing
    train = train.dropna(subset=[TEXT_COL, HD_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, VO_COL]).copy()

    # XOR filter
    train_xor = train[(train[HD_COL].astype(int) ^ train[VO_COL].astype(int)).astype(bool)].copy()
    test_xor = test[(test[HD_COL].astype(int) ^ test[VO_COL].astype(int)).astype(bool)].copy()

    # map XOR to 0/1 target
    def map_target(df):
        df[HD_COL] = df[HD_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)
        df["target"] = np.where(df[HD_COL] == 1, 0, 1)
        return df[[TEXT_COL, "target"]]

    train_xor = map_target(train_xor)
    test_xor = map_target(test_xor)

    # validation split
    train_df, val_df = train_test_split(
        train_xor,
        test_size=0.175,
        stratify=train_xor["target"],
        random_state=42
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_xor.reset_index(drop=True)


'''
    random undersampling on the training set so that both classes
    have the same number of examples = minority class count
'''
def undersample_train_df(train_df):
    class_counts = train_df["target"].value_counts()
    min_count = class_counts.min()

    balanced = (
        train_df
        .groupby("target", group_keys=False)
        .apply(lambda x: x.sample(n=min_count, random_state=42))
    )

    return balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)


# huggingFace dataset + tokenization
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
    # load and preprocess
    train_df, val_df, test_df = load_xor_data(TRAIN_FILE, TEST_FILE)

    print("Original train class counts:")
    print(train_df["target"].value_counts())

    # random undersampling
    train_df_bal = undersample_train_df(train_df)

    print("\nAfter random undersampling (train):")
    print(train_df_bal["target"].value_counts())
    print()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df_bal, val_df, test_df, tokenizer)

    # standard BERT classifier
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification",
    )

    # trainingArguments 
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

    # standard Trainer 
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    # evaluation
    preds = trainer.predict(ds["test"])
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["HD", "VO"],
        digits=4
    )

    print(report)


if __name__ == "__main__":
    train_and_report()


