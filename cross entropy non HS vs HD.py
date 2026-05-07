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


# this reduces unnecessary Hugging Face and dataset messages durring training
# it makes the output easier to read  especially when running several experiments
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

# these are the training and testing files used for the GHC dataset
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# these are the main columns used from the dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation label
CV_COL = "cv"      # counter speech label
VO_COL = "vo"      # vulgar/offensive label

# BERT is used as the classification model
MODEL_NAME = "bert-base-uncased"

# main training settings
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    this function loads the original train and test files and prepares them
    for the NON_HATE vs HD classification task
    """

    # load the train and test datasets
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where the text or any of the required labels are missing
    # this avoids errors later when filtering or training the model
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # convert the label columns into integers to make sure comparisons work correctly.
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    # for this experiment, only two clean classes are kept
    # 0 = NON_HATE, where hd=0, cv=0 and vo=0
    # 1 = HD only, where hd=1, cv=0 and vo=0
    
    # the model focuses only on distinguishing non-hate from human degradation
    def filter_two_classes(df):
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)

        return df[non_hate | hd_only].copy()

    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # create the final binary target column . If HD is 1, the target becomes 1.Otherwise, it is treated as NON_HATE and given target 
  
    def map_target(df):
        df["target"] = np.where(df[HD_COL] == 1, 1, 0)
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print the class distribution
    # this is useful for the dissertation because it shows how imbalanced the task is
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()
    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Train] NON_HATE={tr0}  HD={tr1}  ratio={(tr0 / max(tr1, 1)):.2f}:1")
    print(f"[Test ] NON_HATE={te0}  HD={te1}  ratio={(te0 / max(te1, 1)):.2f}:1")

    # split the training data into training and validation sets
    # stratify is used so that both sets keep a similar class balance
    train_df, val_df = train_test_split(
        train_bin,
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=42
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_bin.reset_index(drop=True)


class PlainCrossEntropyLoss(nn.Module):
    """
    this is the standard unweighted cross entropy loss.
    No class weights are used here, so the model treats both classes equally
    in the loss function
    """

    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        # cross entropy compares the model's predicted logits with the true labels
        return F.cross_entropy(logits, targets, reduction=self.reduction)


class CETrainer(Trainer):
    """
    this custom Trainer is used so that the plain cross entropy loss can be
    applied directly during training
    """

    def __init__(self, loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # remove the labels from the input batch because they are used separately
        # when calculating the loss
        labels = inputs.pop("labels")

        # send the remaining inputs through the BERT model
        outputs = model(**inputs)

        # the logits are the raw prediction scores before softmax
        logits = outputs.logits

        # calculate plain cross entropy loss
        loss = self._loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    This function converts the pandas DataFrames into Hugging Face datasets
    and tokenizes the text so that it can be used by BERT.
    """

    # tokenise the text using the BERT tokenizer
    # padding and truncation make sure all inputs have the same maximum length
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # convert the train, validation and test DataFrames into Hugging Face Dataset format
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all three datasets
    ds = ds.map(tok_fn, batched=True)

    # rename the target column to labels because this is what Hugging Face models expect
    ds = ds.rename_column("target", "labels")

    # set the dataset format to PyTorch tensors
    # only the columns needed for training are kept
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return ds


def train_and_report():
    """
    this function runs the full experiment:
    loading the data, preparing BERT, training the model and printing the results
    """

    # load and prepare the NON_HATE vs HD data
    train_df, val_df, test_df = load_nonhate_vs_hd_data(TRAIN_FILE, TEST_FILE)

    # load the tokenizer that matches the selected BERT model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # convert the data into tokenised Hugging Face datasets
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # load BERT with a classification head for two labels
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # define the training settings for the Hugging Face Trainer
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

    # create the plain cross entropy loss function
    ce_loss_module = PlainCrossEntropyLoss()

    # create the trainer using the model, training settings, datasets and custom loss
    trainer = CETrainer(
        loss_module=ce_loss_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model
    trainer.train()

    # usse the trained model to make predictions on the test set
    preds = trainer.predict(ds["test"])

    # get the true labels and predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print the classification report
    # this shows precision, recall and F1-score for both NON_HATE and HD
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "HD"],
        digits=4
    )

    print("Classification Report(Plain Cross Entropy)")
    print(report)


# this makes sure the experiment only runs when the file is executed directly
if __name__ == "__main__":
    train_and_report()