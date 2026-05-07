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


# this hides mostt of the extra Hugging Face and datasets output
# it just makes the console cleaner when the model is training
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"


# main files and settings used for the experiment
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# main text and label columns from the dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
VO_COL = "vo"      # vulgar/offensive language

# BERT model and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True 


def load_xor_data(train_path, test_path):
    """
    loads the dataset and creates the HD vs VO task using an XOR filter
    This keeps only examples that belong to one class or the other but not both
    """

    # load the train and test files
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where the text, HD label or VO label is missing
    train = train.dropna(subset=[TEXT_COL, HD_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, VO_COL]).copy()

    # the XOR filter keeps examples where only one of the two labels is active
    # so it keeps HD-only and VO-only examples  but removes cases where both are 0
    # or where both HD and VO are 1
    train_xor = train[
        (train[HD_COL].astype(int) ^ train[VO_COL].astype(int)).astype(bool)
    ].copy()

    test_xor = test[
        (test[HD_COL].astype(int) ^ test[VO_COL].astype(int)).astype(bool)
    ].copy()

    def map_target(df):
        # make sure labels are integers before creating the target class
        df[HD_COL] = df[HD_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

        # In this setup
        # target 0 = HD
        # target 1 = VO
        df["target"] = np.where(df[HD_COL] == 1, 0, 1)

        # only keep the text and the final target label
        return df[[TEXT_COL, "target"]]

    # apply the target mapping to train and test data
    train_xor = map_target(train_xor)
    test_xor = map_target(test_xor)

    # split the training data into train and validation sets
    # stratify is used so both sets keep a similar HD/VO balance
    train_df, val_df = train_test_split(
        train_xor,
        test_size=0.175,
        stratify=train_xor["target"],
        random_state=42
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_xor.reset_index(drop=True)
    )


def class_weights_from_targets(y):
    """
    calculates class weights based on how many examples each class has
    The smaller class gets a larger weight during training
    """

    y = np.asarray(y)

    # count each class
    n0 = (y == 0).sum()
    n1 = (y == 1).sum()
    N = len(y)

    # this balances the contribution of each class in the loss function
    # if one class is smaller  its weight becomes larger
    w0 = N / (2 * max(n0, 1))
    w1 = N / (2 * max(n1, 1))

    return [float(w0), float(w1)]


class WeightedCrossEntropyLoss(nn.Module):
    """
    this is weighted cross entropy loss.
    It is used here instead of focal loss, so the model still receives class
    weights but does not use the gamma focusing parameter
    """

    def __init__(self, class_weights=None, reduction="mean"):
        super().__init__()

        # if no weights are given, both classes are treated equally
        if class_weights is None:
            class_weights = [1.0, 1.0]

        # store the class weights with the loss module
        # these weights are not trained; they are only used inside the loss
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float)
        )

        self.reduction = reduction

    def forward(self, logits, targets):
        # move the weights to the same device as the model outputs
        # this prevents errors when using GPU
        device = logits.device
        weights = self.class_weights.to(device)
        
        # standard weighted cross entropy calculation
        return F.cross_entropy(
            logits,
            targets,
            weight=weights,
            reduction=self.reduction
        )


class CETrainer(Trainer):
    """
    this custom Trainer lets the model use the weighted cross entropy loss
    instead of relying only on the default Hugging Face loss
    """

    def __init__(self, loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # remove the labels from the input batch so they can be used in the loss
        labels = inputs.pop("labels")

        # run the batch through BERT
        outputs = model(**inputs)

        # these are the raw scores for the two classes
        logits = outputs.logits

        # calculate weighted cross entropy loss
        loss = self._loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the pandas DataFrames into Hugging Face datasets and tokenises
    the text so it can be passed into BERT
    """
    # tokenise the text data
    # padding and truncation make all inputs the same maximum length
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # create one Hugging Face dataset object for train, validation and test
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all datasets
    ds = ds.map(tok_fn, batched=True)

    # rename target to labels because this is what the Trainer expects
    ds = ds.rename_column("target", "labels")

    # convert the needed columns into PyTorch tensors
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def train_and_report():
    """
    runs the full HD vs VO experiment using weighted cross entropy
    """

    # load the XOR filtered HD vs VO data
    train_df, val_df, test_df = load_xor_data(TRAIN_FILE, TEST_FILE)

    # Load the tokenizer for BERT
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # prepare the tokenised datasets
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # calculate the class weights from the training labels
    cw = class_weights_from_targets(train_df["target"].values)

    print(f"Class weights used: HD={cw[0]:.4f}, VO={cw[1]:.4f}")

    # load BERT with a two class classification head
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

    # create the weighted cross entropy loss
    # this replaces focal loss in this version of the experiment
    ce_loss_module = WeightedCrossEntropyLoss(class_weights=cw)
    
    # use the custom trainer so the weighted loss is applied during training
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

    # extract the real and predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print the final results for HD and VO
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["HD", "VO"],
        digits=4
    )

    print("Classification Report (Weighted Cross Entropy)")
    print(report)  


# this runs the experiment when the script is opened directly
if __name__ == "__main__":
    train_and_report()