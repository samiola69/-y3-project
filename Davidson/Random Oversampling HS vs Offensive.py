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


# reduce unnecessary Hugging Face and datasets output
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
RANDOM_SEED = 42


def load_davidson_hate_vs_offensive(data_path):
    """
    loads the Davidson dataset and prepares a binary offensive language vs hate speech task
    class 2 labelled as neither, is removed
    """

    df = pd.read_csv(data_path)

    # keep only rows with usable tweet text and labels
    df = df.dropna(subset=[TEXT_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    # keep only hate speech and offensive language
    df = df[df[LABEL_COL].isin([0, 1])].copy()

    # remap labels
    # Davidson class 0 = hate speech, class 1 = offensive language
    # New target: 0 = OFFENSIVE, 1 = HATE
    df["target"] = np.where(df[LABEL_COL] == 0, 1, 0)

    df = df[[TEXT_COL, "target"]].reset_index(drop=True)

    # print original class balance
    n_off = (df["target"] == 0).sum()
    n_hate = (df["target"] == 1).sum()

    print(f"[Original Full Data] OFFENSIVE={n_off}  HATE={n_hate}  ratio={(n_off / max(n_hate,1)):.2f}:1")

    # split into train  validation and test sets
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["target"],
        random_state=RANDOM_SEED
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["target"],
        random_state=RANDOM_SEED
    )

    # print class balance for each split
    tr0 = (train_df["target"] == 0).sum()
    tr1 = (train_df["target"] == 1).sum()
    va0 = (val_df["target"] == 0).sum()
    va1 = (val_df["target"] == 1).sum()
    te0 = (test_df["target"] == 0).sum()
    te1 = (test_df["target"] == 1).sum()

    print(f"[Train] OFFENSIVE={tr0}  HATE={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Val  ] OFFENSIVE={va0}  HATE={va1}  ratio={(va0 / max(va1,1)):.2f}:1")
    print(f"[Test ] OFFENSIVE={te0}  HATE={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def random_oversample_train(train_df, seed=42):
    """
    applies random oversampling to the training set only
    the minority HATE class is duplicated until it matches the OFFENSIVE class
    """

    majority = train_df[train_df["target"] == 0].copy()  # OFFENSIVE
    minority = train_df[train_df["target"] == 1].copy()  # HATE

    n_majority = len(majority)

    # oversample the minority class with replacement
    minority_oversampled = minority.sample(
        n=n_majority,
        replace=True,
        random_state=seed
    )

    # combine and shuffle the balanced training data
    balanced_train = pd.concat([majority, minority_oversampled], axis=0)
    balanced_train = balanced_train.sample(
        frac=1.0,
        random_state=seed
    ).reset_index(drop=True)

    b0 = (balanced_train["target"] == 0).sum()
    b1 = (balanced_train["target"] == 1).sum()

    print(f"[Balanced Train] OFFENSIVE={b0}  HATE={b1}  ratio={(b0 / max(b1,1)):.2f}:1")

    return balanced_train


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


def train_and_report():
    """
    runs the random oversampling experiment on the Davidson dataset
    """

    train_df, val_df, test_df = load_davidson_hate_vs_offensive(DATA_FILE)

    # oversampling is applied only to the training set
    # validation and test sets stay unchanged for realistic evaluation
    train_df_balanced = random_oversample_train(
        train_df,
        seed=RANDOM_SEED
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    ds = make_hf_datasets(
        train_df_balanced,
        val_df,
        test_df,
        tokenizer
    )

    # load BERT with a two-class classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # standard training settings using the balanced training data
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

    # evaluate on the original test set
    preds = trainer.predict(ds["test"])
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["OFFENSIVE", "HATE"],
        digits=4
    )

    print(" Classification Report(Random Oversampling)")
    print(report)


if __name__ == "__main__":
    train_and_report()
