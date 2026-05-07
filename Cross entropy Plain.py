import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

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


#  hides most of the extra Hugging Face messages
# it makes the training output cleaner and easier to read
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"




# dataset files used for training and testing
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# these are the columns needed from the GHC dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech
VO_COL = "vo"      # vulgar/offensive language

# main model and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True


def load_nonhate_vs_vo_data(train_path, test_path):
    """
    this function loads the original GHC training and test files,
    then filters them so only NON_HATE and VO examples are kept
    """

    # load the train and test files
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove any rows where the text or required labels are missing
    # this helps avoid errors during filtering and training
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # convert the label columns to integers
    # this makes sure the filtering conditions work properly
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    # for this experiment  only two clean groups are used
    # 0 = NON_HATE, where hd=0, cv=0 and vo=0
    # 1 = VO only, where hd=0, cv=0 and vo=1
    # examples that contain human degradation or counter speech are removed
    # so that the task focuses only on NON_HATE vs vulgar/offensive language
    def filter_two_classes(df):
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        vo_only = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 1)

        return df[non_hate | vo_only].copy()

    # apply the filtering to both training and test data
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # create a binary target label
    # VO examples are labelled as 1, while NON_HATE examples are labelled as 0
    train_bin["target"] = np.where(train_bin[VO_COL] == 1, 1, 0)
    test_bin["target"] = np.where(test_bin[VO_COL] == 1, 1, 0)

    # split the training data into training and validation sets
    # stratify keeps a similar class balance in both sets
    train_df, val_df = train_test_split(
        train_bin[[TEXT_COL, "target"]],
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=42
    )

    # return clean versions of the train, validation and test datasets
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_bin[[TEXT_COL, "target"]].reset_index(drop=True)
    )


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    this changes the pandas DataFrames into Hugging Face datasets
and tokenises the text so it can be used by BERT
    """

    # tokenise each text example
    # padding and truncation are used so that all inputs have the same length
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # convert the pandas DataFrames into Hugging Face Dataset format
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply the tokenizer to all three datasets
    ds = ds.map(tok_fn, batched=True)

    # hugging Face expects the label column to be called "labels"
    ds = ds.rename_column("target", "labels")

    # keep only the columns needed by the model and convert them to PyTorch tensors
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return ds


def train_and_report():
    """
    this function runs the full experiment 
    data preparation, tokenisation, model training and final testing
    """

    # load the NON_HATE vs VO dataset
    train_df, val_df, test_df = load_nonhate_vs_vo_data(TRAIN_FILE, TEST_FILE)

    # load the tokenizer for the selected BERT model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # prepare the tokenised Hugging Face datasets
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # load BERT with a classification layer for two classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    # these are the main training settings
    # evaluation is done once per epoch, and models are not saved after each epoch
    training_args = TrainingArguments(
        output_dir="./plain_ce_results",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=10,
        seed=42,
    )

    # the standard Hugging Face Trainer is used here
    # since no custom loss is added  it uses normal plain cross entropy by default
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model on the training set
    print("Starting Training")
    trainer.train()

    # test the final trained model using the unseen test set
    print("Evaluating on Test Set")
    preds = trainer.predict(ds["test"])

    # get the real labels and the models predicted labels
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)

    # print precision, recall and F1-score for both classes
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "VO"],
        digits=4
    )

    print(report)


# this makes sure the experiment runs only when the file is executed directly
if __name__ == "__main__":
    train_and_report()