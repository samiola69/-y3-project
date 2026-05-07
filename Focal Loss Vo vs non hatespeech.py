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


# this hides most of the extra Hugging Face and datasets output
# it makes the results easier to read while the model is training
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

# train and test files
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# dataset columns used in this experiment
TEXT_COL = "text"
HD_COL = "hd"      # human degradation  hate flag
CV_COL = "cv"      # counter- speech flag
VO_COL = "vo"      # vulgar/offensive flag

# BERT and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True    # only used if CUDA/GPU is available


def load_nonhate_vs_vo_data(train_path, test_path):
    """
    loads the train and test files and prepares the NON_HATE vs VO task
    For this task  only clean NON_HATE examples and VO-only examples are kept
    """

    # load the original GHC train and test datasets
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where the text or any of the needed label columns are missing
    # this avoids errors during filtering and training
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # make sure the label columns are integers
    # this is needed because the filtering below checks for 0 and 1 values
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    def filter_two_classes(df):
        # keep only two clean groups
        # NON_HATE means hd=0, cv=0 and vo=0.
        # VO-only means vo=1, but hd=0 and cv=0.
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        vo_only  = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 1)

        return df[non_hate | vo_only].copy()

    # apply the filtering to both datasets
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    def map_target(df):
        # create one target column for binary classification
        # 0 = NON_HATE
        # 1 = VO
        df["target"] = np.where(df[VO_COL] == 1, 1, 0)

        # only keep the text and final target label
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print the class balance
    # this is useful evidence for explaining why imbalance methods were tested
    n0 = (train_bin["target"] == 0).sum()
    n1 = (train_bin["target"] == 1).sum()
    ratio = n0 / max(n1, 1)

    print(f"[Train] NON_HATE={n0}  VO={n1}  ratio={ratio:.2f}:1")

    t0 = (test_bin["target"] == 0).sum()
    t1 = (test_bin["target"] == 1).sum()
    tratio = t0 / max(t1, 1)

    print(f"[Test ] NON_HATE={t0}  VO={t1}  ratio={tratio:.2f}:1")

    # dplit part of the training data into a validation set
    # stratify keeps a similar class ratio in both training and validation data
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
    calculates class weights from the training labels
    The smaller class receives a larger weight so misttakes on that class
    count more during training
    """

    y = np.asarray(y)

    # count how many examples are in each class
    n0 = (y == 0).sum()
    n1 = (y == 1).sum()
    N = len(y)

    # the weights are based on inverse class frequency
    # this helps reduce the effect of the majority class dominating the loss
    w0 = N / (2 * max(n0, 1))
    w1 = N / (2 * max(n1, 1))

    return [float(w0), float(w1)]


class FocalLossMulticlass(nn.Module):
    """
    focal loss is used to make the model focus more on difficult examples
    it reduces the effect of easy examples that the model already predicts well
    in this experiment  class weights are also included  so the minority class
    can receive more attention during training
    """

    def __init__(self, class_weights=None, gamma=2.0, reduction="mean"):
        super().__init__()

        # if no class weights are given, both classes are treated equally
        if class_weights is None:
            class_weights = [1.0, 1.0]

        # store the class weights inside the loss module
        # they are used in the loss but are not learned by the model
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float)
        )

        # gamma controls how strongly focal loss focuses on hard examples
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # make sure labels and weights are on the same device as the model outputs
        device = logits.device

        if targets.device != device:
            targets = targets.to(device)

        weights = self.class_weights.to(device)

        # first calculate weighted cross entropy for each example
        # reduction="none" is used because focal loss needs the loss per example
        ce = F.cross_entropy(
            logits,
            targets,
            weight=weights,
            reduction="none"
        )

        # pt is higher when the model predicts the correct class confidently
        # easy examples have higher pt, while harder examples have lower pt
        pt = torch.exp(-ce)

        # this is the focal loss part
        # it reduces the contribution of easy examples and keeps more focus on hard ones
        focal = (1 - pt) ** self.gamma * ce

        # return the final loss depending on the reduction setting
        if self.reduction == "mean":
            return focal.mean()

        elif self.reduction == "sum":
            return focal.sum()

        return focal


class FocalTrainer(Trainer):
    """
    this custom Trainer is used so that focal loss can be used instead of
    the default cross entropy loss from the Hugging Face Trainer
    """

    def __init__(self, focal_loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focal = focal_loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # take the labels out of the input batch so they can be passed into the loss
        labels = inputs.pop("labels")

        # run the input batch through BERT
        outputs = model(**inputs)

        # logits are the raw prediction scores before softmax
        logits = outputs.logits

        # calculate focal loss
        loss = self._focal(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    Converts the pandas DataFrames into Hugging Face datasets and tokenises
    the text so it can be used by BERT.
    """

    def tok_fn(batch):
        # tokenise each text example
        # padding and truncation make all examples the same maximum length
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # put the train, validation and test data into Hugging Face Dataset format
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all three datasets
    ds = ds.map(tok_fn, batched=True)

    # rename target to labels because this is the name expected by Hugging Face
    ds = ds.rename_column("target", "labels")

    # keep only the inputs needed by BERT and convert them into PyTorch tensors
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def train_and_report():
    """
    runs the full NON_HATE vs VO focal loss experiment
    loading data  preparing BERT, training, and printing test results
    """

    # load the filtered NON_HATE vs VO data
    train_df, val_df, test_df = load_nonhate_vs_vo_data(TRAIN_FILE, TEST_FILE)

    # load BERT tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # prepare tokenised Hugging Face datasets
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # calculate class weights from the training labels
    # these are used inside the focal loss
    cw = class_weights_from_targets(train_df["target"].values)

    print(f"Class weights used: NON_HATE={cw[0]:.4f}, VO={cw[1]:.4f}")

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
        logging_steps=1,
    )

    # create focal loss using the calculated class weight
    # gamma=2 is a common setting for focusing on harder examples
    focal = FocalLossMulticlass(
        class_weights=cw,
        gamma=2.0
    )

    # create the custom trainer so focal loss is actually used during training

    trainer = FocalTrainer(
        focal_loss_module=focal,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model
    trainer.train()

    # test the model on the unseen test set
    preds = trainer.predict(ds["test"])

    # get true labels and predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print final precision  recall and F1-score for each class
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "VO"],
        digits=4
    )

    print(report)


# This makes the script run only when it is executed directly.
if __name__ == "__main__":
    train_and_report()