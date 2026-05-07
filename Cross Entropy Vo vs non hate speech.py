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


# this just makes the output cleaner by hiding most of the Hugging Face messages
# and progress bars that are not really needed for the results
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"


# main files and settings used in this experiment
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# columns from the GHC dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech
VO_COL = "vo"      # vulgar/offensive language

# model and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True


def load_nonhate_vs_vo_data(train_path, test_path):
    """
    loads the GHC train and test files and prepares the NON_HATE vs VO task.
    In this task  the model is only trying to separate normal/non-hate text
    from vulgar or offensive language
    """

    # load both datasets
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where the text or any of the needed label columns are missing
    # this avoids problems later when filtering the classes
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # make sure the labels are stored as integers
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    # keep only two clean groups
    # NON_HATE means there is no HD, CV or VO label
    # VO only means the example is vulgar/offensive, but not HD 
    def filter_two_classes(df):
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        vo_only  = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 1)

        return df[non_hate | vo_only].copy()

    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # create the binary target column
    # 0 is used for NON_HATE and 1 is used for VO
    def map_target(df):
        df["target"] = np.where(df[VO_COL] == 1, 1, 0)
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print the number of examples in each class
    # this is useful because it shows the class imbalance before training
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()

    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Train] NON_HATE={tr0}  VO={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Test ] NON_HATE={te0}  VO={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    # split the training data into train and validation sets
    # stratify keeps the class balance similar in both parts
    train_df, val_df = train_test_split(
        train_bin,
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=42
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_bin.reset_index(drop=True)


def class_weights_from_targets(y):
    """
    calculates class weights from the training labels
    The minority class gets a higher weight  so mistakes on that class
    have a bigger effect during training
    """

    y = np.asarray(y)

    # count how many examples there are in each class
    n0 = (y == 0).sum()
    n1 = (y == 1).sum()
    N = len(y)

    # the weights are calculated so that each class contributes more evenly
    # to the loss  even if one class has many more examples
    w0 = N / (2 * max(n0, 1))
    w1 = N / (2 * max(n1, 1))

    return [float(w0), float(w1)]


class WeightedCrossEntropyLoss(nn.Module):
    """
    this is cross entropy loss but with class weights added
    It is different from plain cross entropy because it gives more importance
    to the minority class during training
    """

    def __init__(self, class_weights=None, reduction="mean"):
        super().__init__()

        # if no weights are provided, both classes are treated equally
        if class_weights is None:
            class_weights = [1.0, 1.0]

        # store the weights inside the model/loss object
        # register_buffer keeps them with the module but does not train them
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float)
        )

        self.reduction = reduction

    def forward(self, logits, targets):
        # move the weights to the same device as the model outputs
        # this avoids CPU/GPU mismatch errors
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
    a small custom Trainer is used here so that the weighted cross entropy
    loss can be used instead of the default loss
    """

    def __init__(self, loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # take the labels out of the inputs because they are used separately
        # when calculating the loss
        labels = inputs.pop("labels")

        # run the text inputs through BERT
        outputs = model(**inputs)

        # these are the raw prediction scores from the model
        logits = outputs.logits

        # calculate the weighted cross entropy loss
        loss = self._loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the pandas DataFrames into Hugging Face datasets and tokenises
    the text so it can be used by BERT
    """

    # tokenise the text
    # max_length=128 keeps the input length consistent and manageable
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # convert the three datasets into Hugging Face Dataset format
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all datasets
    ds = ds.map(tok_fn, batched=True)

    # hugging Face expects the label column to be called labels
    ds = ds.rename_column("target", "labels")

    # keep only the model inputs and labels, and convert them to PyTorch format
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def train_and_report():
    """
    runs the full weighted cross entropy experiment
    This includes loading the data, calculating class weights
    training BERT and printing the final test results
    """

    # load the data for the NON_HATE vs VO tas
    train_df, val_df, test_df = load_nonhate_vs_vo_data(TRAIN_FILE, TEST_FILE)

    # load the tokenizer that belongs to bert-base-uncased
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # prepare tokenised Hugging Face dataset
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # calculate class weights using the training labels
    # These weights are then passed into the weighted loss function
    cw = class_weights_from_targets(train_df["target"].values)

    print(f"Class weights used: NON_HATE={cw[0]:.4f}, VO={cw[1]:.4f}")

    # load BERT with a classification head for two classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # training settings for the experiment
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
    ce_loss_module = WeightedCrossEntropyLoss(class_weights=cw)

    # create the custom trainer so the weighted loss is used during training
    trainer = CETrainer(
        loss_module=ce_loss_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model
    trainer.train()

    # make predictions on the test set
    preds = trainer.predict(ds["test"])

    # get the true labels and predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print the classification result
    # the main values needed for the dissertation are precision, recall and F1-score
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "VO"],
        digits=4
    )

    print("Classification Report (Weighted Cross Entropy)")
    print(report)


# this starts the experiment when the script is run directly
if __name__ == "__main__":
    train_and_report()