import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F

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

DATA_FILE = r"C:\Users\samio\Desktop\Year 3 project\labeled_data.csv"

TEXT_COL = "tweet"
LABEL_COL = "class"

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True


def load_davidson_hate_vs_offensive(data_path):
    """
    loads the Davidson dataset and prepares a binary hate speech vs offensive language task
    """

    df = pd.read_csv(data_path)

    # keep only rows with usable tweet text and labels
    df = df.dropna(subset=[TEXT_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    # keep only class 0 and class 1
    # class 2 is removed because this experiment only compares hate speech and offensive language
    df = df[df[LABEL_COL].isin([0, 1])].copy()

    # remap the labels
    # original class 0 = hate speech, so it becomes target 1
    # original class 1 = offensive language, so it becomes target 0
    df["target"] = np.where(df[LABEL_COL] == 0, 1, 0)

    # only keep the text and final binary target
    df = df[[TEXT_COL, "target"]].reset_index(drop=True)

    # print class balance so the level of imbalance is visible
    n_off = (df["target"] == 0).sum()
    n_hate = (df["target"] == 1).sum()

    print(f"[Full Data] OFFENSIVE={n_off}  HATE={n_hate}  ratio={(n_off / max(n_hate,1)):.2f}:1")

    # split into train, validation and test sets using stratification
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["target"],
        random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["target"],
        random_state=42
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


class PlainCrossEntropyLoss(nn.Module):
    """
    standard unweighted cross entropy loss
    this is used as a baseline because it does not adjust for class imbalance
    """

    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        # compare BERTs raw prediction scores with the true labels
        return F.cross_entropy(logits, targets, reduction=self.reduction)


class CETrainer(Trainer):
    """
    custom Trainer used to make the plain cross entropy loss explicit
    """

    def __init__(self, loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # separate labels from the model inputs
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        logits = outputs.logits

        loss = self._loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the pandas dataframes into Hugging Face datasets and tokenises the tweets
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

    # tokenise all datasets and rename the target column for Hugging Face Trainer
    ds = ds.map(tok_fn, batched=True)
    ds = ds.rename_column("target", "labels")

    # keep only the columns needed by BERT
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return ds


def train_and_report():
    """
    runs the full experiment  load data, tokenise, train BERT and evaluate on the test set
    """

    train_df, val_df, test_df = load_davidson_hate_vs_offensive(DATA_FILE)

    #load tokenizer and prepare the dataset for BERT
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # load BERT with a classification head for two classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # training settings for the baseline model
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

    # train using plain cross entropy
    ce_loss_module = PlainCrossEntropyLoss()

    trainer = CETrainer(
        loss_module=ce_loss_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    # evaluate the trained model on the unseen test set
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

    print("Classification Report(Plain Cross Entropy)")
    print(report)


if __name__ == "__main__":
    train_and_report()