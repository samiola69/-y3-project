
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


# this hides most of the extra Hugging Face and datasets messages
# it keeps the console output cleaner while the model is training
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"


# train and test files from the GHC dataset
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# main columns used from the dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech, excluded in this setup
VO_COL = "vo"      # vulgar/offensive language, also excluded in this setup

# BERT and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    loads the GHC train and test files and prepares the NON_HATE vs HD task
    only clean NON_HATE examples and HD-only examples are kept
    """

    # load the original train and test files
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where text or any of the required label columns are missing
    # this avoids issues when filtering the classes
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # make sure the label columns are integers
    # the filtering below depends on checking 0 and 1 values
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    def filter_two_classes(df):
        # keep only two clean classes
        # NON_HATE: no HD, no CV and no VO
        # HD-only: HD is present, but CV and VO are not
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only  = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)

        return df[non_hate | hd_only].copy()

    # apply the filtering to both train and test data
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    def map_target(df):
        # create the binary target
        # 0 = NON_HATE
        # 1 = HD
        df["target"] = np.where(df[HD_COL] == 1, 1, 0)

        # only keep the text and final target label for modelling
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print the class distribution
    # this is useful in the report because it shows the level of imbalance
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()

    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Train] NON_HATE={tr0}  HD={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Test ] NON_HATE={te0}  HD={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    # spllit the original training data into training and validation sets
    # stratify keeps the class balance similar in both sets
    train_df, val_df = train_test_split(
        train_bin,
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=42
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_bin.reset_index(drop=True)
    )


def class_weights_from_targets(y):
    """
    calculates class weights from the training label.
    the smaller class receives a larger weight  so mistakes on that class
    count more during training
    """

    y = np.asarray(y)

    # count the number of examples in each class
    n0 = (y == 0).sum()
    n1 = (y == 1).sum()
    N = len(y)

    # inverse frequency weighting
    # If HD is the minority classits weight becomes larger
    w0 = N / (2 * max(n0, 1))
    w1 = N / (2 * max(n1, 1))

    return [float(w0), float(w1)]


class WeightedCrossEntropyLoss(nn.Module):
    """
    this is standard cross entropy  but class weights are added
    the aim is to reduce the effect of the majority class dominating the loss
    """

    def __init__(self, class_weights=None, reduction="mean"):
        super().__init__()

        # if no weights are provided  both classes are treated equally
        if class_weights is None:
            class_weights = [1.0, 1.0]

        # store the class weights inside the loss module
        # these are used during training but are not learned parameters
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float)
        )

        self.reduction = reduction

    def forward(self, logits, targets):
        # move the weights to the same device as the model outputs
        # this prevents CPU/GPU mismatch errors
        device = logits.device
        weights = self.class_weights.to(device)

        # apply weighted cross entropy
        return F.cross_entropy(
            logits,
            targets,
            weight=weights,
            reduction=self.reduction
        )


class CETrainer(Trainer):
    """
    custom Trainer used so that weighted cross entropy can be applied
    instead of relying on the default Hugging Face loss
    """

    def __init__(self, loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # take labels out of the input batch so they can be used in the loss
        labels = inputs.pop("labels")

        # run the text inputs through BERT
        outputs = model(**inputs)

        # logits are the raw prediction scores before softmax
        logits = outputs.logits

        # calculate weighted cross entropy loss
        loss = self._loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts pandas DataFrames into Hugging Face datasets and tokenises the text
    this prepares the text so it can be used by BERT
    """

    def tok_fn(batch):
        # tokenise the text using BERTs tokenizer
        # padding and truncation keep all inputs at the same maximum length
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # create Hugging Face datasets for train, validation and test
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all three datasets
    ds = ds.map(tok_fn, batched=True)

    # rename target to labels because this is what Hugging Face Trainer expects
    ds = ds.rename_column("target", "labels")

    # leep only the columns needed by the model and convert them to PyTorch tensors
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def train_and_report():
    """
    runs the full weighted cross entropy experiment for NON_HATE vs HD
    """

    # load the filtered NON_HATE vs HD dataset.
    train_df, val_df, test_df = load_nonhate_vs_hd_data(
        TRAIN_FILE,
        TEST_FILE
    )

    # load the BERT tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # prepare the Hugging Face datasets
    ds = make_hf_datasets(
        train_df,
        val_df,
        test_df,
        tokenizer
    )

    # calculate the class weights from the training set
    cw = class_weights_from_targets(train_df["target"].values)

    print(f"Class weights used: NON_HATE={cw[0]:.4f}, HD={cw[1]:.4f}")

    # load BERT with a classification head for two classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # main training settings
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

    # create the weighted cross entropy loss using the calculated class weights
    ce_loss_module = WeightedCrossEntropyLoss(
        class_weights=cw
    )

    # use the custom Trainer so the weighted loss is used during training
    trainer = CETrainer(
        loss_module=ce_loss_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model
    trainer.train()

    # make predictions on the unseen test set
    preds = trainer.predict(ds["test"])

    # get the real labels and predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print precision  recall and F1 score for NON_HATE and HD
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "HD"],
        digits=4
    )

    print("Classification Report (Weighted Cross Entropy")
    print(report)


# this runs the experiment when the script is executed directly
if __name__ == "__main__":
    train_and_report()