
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


# this hides most of the extra Hugging Face and datasets messages
# it keeps the output cleaner while the model is training

hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"



# train and test files 

TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# sataset columns used in this experiment
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech
VO_COL = "vo"      # vulgar/offensive, excluded in this setup

# BERT and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True
RANDOM_SEED = 42


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    loads the GHC train and test files and prepares the NON_HATE vs HD task
    Only clean NON_HATE examples and HD nly examples are kept
    """

    # load the original train and test datasets
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where the text or any of the needed labels are missing
    # this avoids problems later when filtering or training the model
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # make sure the label columns are stored as integers
    # this is important because the filtering uses 0 and 1 values
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    def filter_two_classes(df):
        # Keep only two clear categories
        # NON_HATE means hd=0, cv=0 and vo=0
        # HD-only means hd=1, but cv=0 and vo=0
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only  = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)

        return df[non_hate | hd_only].copy()

    # apply the class filtering to train and test data
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    def map_target(df):
        # create the binary target
        # 0 = NON_HATE
        # 1 = HD
        df["target"] = np.where(df[HD_COL] == 1, 1, 0)

        # only keep the text and final target label
        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print the original class ratios
    # this is useful because it shows the imbalance before oversampling
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()

    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Original Train] NON_HATE={tr0}  HD={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Original Test ] NON_HATE={te0}  HD={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    # split the original training data into train and validation sets first
    # this is important because oversampling should only be applied to the training set
    # not the validation or test data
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
    randomly oversamples the minority class in the training set
    this creates a balanced 1:1 training dataset
    """

    # separate the majority and minority classes
    # in this setup, NON_HATE is usually the majority class and HD is the minority class
    majority = train_df[train_df["target"] == 0].copy()  # NON_HATE
    minority = train_df[train_df["target"] == 1].copy()  # HD

    n_majority = len(majority)

    # randomly duplicate minority examples until the minority class matches
    # the number of majority examples
    # replace=True is used because the minority class does not have enough
    # unique samples to match the majority class without repetition
    minority_oversampled = minority.sample(
        n=n_majority,
        replace=True,
        random_state=seed
    )

    # combine the original majority class with the duplicated minority examples
    balanced_train = pd.concat([majority, minority_oversampled], axis=0)

    # shuffle the balanced training set so the model does not see classes in order
    balanced_train = balanced_train.sample(
        frac=1.0,
        random_state=seed
    ).reset_index(drop=True)

    # print the new training balance after oversampling
    b0 = (balanced_train["target"] == 0).sum()
    b1 = (balanced_train["target"] == 1).sum()

    print(f"[Balanced Train] NON_HATE={b0}  HD={b1}  ratio={(b0 / max(b1,1)):.2f}:1")

    return balanced_train


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the pandas DataFrames into Hugging Face datasets and tokenises
    the text so it can be used by BERT
    """

    def tok_fn(batch):
        # tokenise each text example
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

    # rename target to labels because this is the column name expected by the Trainer
    ds = ds.rename_column("target", "labels")

    # keep only the input columns needed by BERT and convert them to PyTorch tensors
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def train_and_report():
    """
    runs the full random oversampling experiment
    data loading, oversampling, tokenisation, BERT training and final testing
    """

    # load the NON_HATE vs HD data
    train_df, val_df, test_df = load_nonhate_vs_hd_data(TRAIN_FILE, TEST_FILE)

    # apply random oversampling only to the training set
    # the validation and test sets are left unchanged so evaluation stays realistic
    train_df_balanced = random_oversample_train(
        train_df,
        seed=RANDOM_SEED
    )

    # load BERTs tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # prepare the Hugging Face datasets using the balanced training set
    ds = make_hf_datasets(
        train_df_balanced,
        val_df,
        test_df,
        tokenizer
    )

    # load BERT with a classification head for two classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # ,ain training settings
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

    # the standard Hugging Face Trainer is used here
    # since no custom loss is defined, the model uses normal cross entropy loss
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model on the oversampled training data
    trainer.train()

    # evaluate the trained model on the unchanged test set
    preds = trainer.predict(ds["test"])

    # get the real labels and predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print the classification results for both classes
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "HD"],
        digits=4
    )

    print("Classification Report (Random Oversampling)")
    print(report)


# this runs the experiment when the script is executed directly
if __name__ == "__main__":
    train_and_report()