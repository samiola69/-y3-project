import math
import os
import random
from typing import Iterator, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader
from sklearn.metrics import classification_report, precision_recall_curve
from sklearn.model_selection import train_test_split

from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as ds_set_verbosity_error
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging


# this hides most of the extra Hugging Face and datasets output
#it makes the console easier to read when running the experiment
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
CV_COL = "cv"      # counter speech
VO_COL = "vo"      # vulgar/offensive language

# BERT and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True
SEED = 42

# this is softer than making every batch 1:1
# for example a ratio of 3 means each batch aims to contain about
# 3 NON_HATE examples for every 1 HD example
MAJORITY_TO_MINORITY_RATIO = 3

# if this is true  the decision threshold is tuned on the validation set
# instead of always using the default 0.5 threshold
TUNE_THRESHOLD_ON_VALIDATION = True


class RatioBatchSampler(BatchSampler):
    """
    this sampler creates semi balanced training batches
    instead of changing the whole dataset it controls the class balance inside
    each batch. Here  the aim is to include more HD examples per batch than the
    original dataset would normally provide.
    """

    def __init__(
        self,
        labels: List[int],
        batch_size: int,
        majority_to_minority_ratio: int = 3,
        seed: int = 42
    ):
        if batch_size < 2:
            raise ValueError("BATCH_SIZE must be at least 2.")

        if majority_to_minority_ratio < 1:
            raise ValueError("majority_to_minority_ratio must be >= 1.")

        self.labels = np.asarray(labels)
        self.batch_size = batch_size
        self.ratio = majority_to_minority_ratio
        self.seed = seed
        self.epoch = 0

        # find the row indexes for each class
        self.class0_idx = np.where(self.labels == 0)[0].tolist()
        self.class1_idx = np.where(self.labels == 1)[0].tolist()

        if len(self.class0_idx) == 0 or len(self.class1_idx) == 0:
            raise ValueError("Both classes must be present to build ratio batches.")

        # in this experiment
        # class 0 = NON_HATE, which is the majority class
        # class 1 = HD, which is the minority class
        self.majority_idx = self.class0_idx
        self.minority_idx = self.class1_idx

        #work out how many minority and majority examples should be in each batch
        # with batch size 16 and ratio 3:1, this gives about 4 HD and 12 NON_HATE
        self.minority_per_batch = max(1, round(batch_size / (self.ratio + 1)))
        self.majority_per_batch = batch_size - self.minority_per_batch

        if self.majority_per_batch <= 0:
            raise ValueError("Invalid batch composition. Increase batch size or ratio.")

        # number of batches is based on how many majority examples are needed
        self.num_batches = math.ceil(
            len(self.majority_idx) / self.majority_per_batch
        )

    def set_epoch(self, epoch: int) -> None:
        # this allows the random order to change each epoch while still being reproducible
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        # use a seed that changes by epoch so each epoch has a different shuffle
        rng = random.Random(self.seed + self.epoch)

        # copy and shuffle the indexes for both classes
        maj = self.majority_idx.copy()
        mino = self.minority_idx.copy()

        rng.shuffle(maj)
        rng.shuffle(mino)

        # make sure there are enough majority examples for all batches
        # if needed, sample with replacement
        maj_needed = self.num_batches * self.majority_per_batch

        if len(maj) < maj_needed:
            maj.extend(
                rng.choices(
                    self.majority_idx,
                    k=maj_needed - len(maj)
                )
            )
        else:
            maj = maj[:maj_needed]

        # make sure there are enough minority examples for all batches
        # since HD is smaller, this usually means repeating some HD examples
        min_needed = self.num_batches * self.minority_per_batch

        if len(mino) < min_needed:
            mino.extend(
                rng.choices(
                    self.minority_idx,
                    k=min_needed - len(mino)
                )
            )
        else:
            mino = mino[:min_needed]

        # build each batch using the planned number of majority and minority examples
        for b in range(self.num_batches):
            maj_slice = maj[
                b * self.majority_per_batch:(b + 1) * self.majority_per_batch
            ]

            min_slice = mino[
                b * self.minority_per_batch:(b + 1) * self.minority_per_batch
            ]

            # combine both classes and shuffle inside the batch
            batch = maj_slice + min_slice
            rng.shuffle(batch)

            yield batch

    def __len__(self) -> int:
        return self.num_batches


class RatioBatchTrainer(Trainer):
    """
    custom Trainer that uses the semi-balanced batch sampler
    the loss is still normal cross entropy, but the training batches are less imbalanced
    """

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        # get labels from the training dataset
        labels = self.train_dataset["labels"]

        # create the custom batch sampler
        batch_sampler = RatioBatchSampler(
            labels=labels,
            batch_size=self.args.train_batch_size,
            majority_to_minority_ratio=MAJORITY_TO_MINORITY_RATIO,
            seed=SEED,
        )

        # return a DataLoader that uses the custom batch sampler
        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    loads the GHC dataset and prepares the NON_HATE vs HD task
    only clean NON_HATE examples and HD-only examples are kept
    """

    # load the original train and test files
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where text or any of the needed labels are missing
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # convert the label columns into integers
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    def filter_two_classes(df):
        # keep only two clean groups
        # NON_HATE: no HD, CV or VO
        # HD-only: HD is present, but CV and VO are not
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)

        return df[non_hate | hd_only].copy()

    # apply the filtering
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    def map_target(df):
        # create one target column
        # 0 = NON_HATE
        # 1 = HD
        df["target"] = np.where(df[HD_COL] == 1, 1, 0)

        return df[[TEXT_COL, "target"]]

    train_bin = map_target(train_bin)
    test_bin = map_target(test_bin)

    # print the original class distribution
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()

    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Train full ] NON_HATE={tr0}  HD={tr1}  ratio={(tr0 / max(tr1, 1)):.2f}:1")
    print(f"[Test       ] NON_HATE={te0}  HD={te1}  ratio={(te0 / max(te1, 1)):.2f}:1")

    # split the training data into train and validation sets
    # the validation set is kept in the original distribution
    train_df, val_df = train_test_split(
        train_bin,
        test_size=0.175,
        stratify=train_bin["target"],
        random_state=SEED,
    )

    # print the balance in the actual training split
    tr0_split = (train_df["target"] == 0).sum()
    tr1_split = (train_df["target"] == 1).sum()

    print(f"[Train split] NON_HATE={tr0_split}  HD={tr1_split}  ratio={(tr0_split / max(tr1_split, 1)):.2f}:1")

    print(
        f"Training batches will use about {MAJORITY_TO_MINORITY_RATIO}:1 NON_HATE:HD "
        f"with batch size {BATCH_SIZE}."
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_bin.reset_index(drop=True)
    )


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    Converts the pandas DataFrames into Hugging Face datasets and tokenises
    the text so it can be used by BERT.
    """

    def tok_fn(batch):
        # Tokenise the text using BERT's tokenizer.
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # create Hugging Face datasets for train, validation and test.
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation.
    ds = ds.map(tok_fn, batched=True)

    # rename target to labels for Hugging Face Trainer
    ds = ds.rename_column("target", "labels")

    # keep only the columns used by the model
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def best_threshold_for_f1(y_true, positive_probs):
    """
    finds the decision threshold that gives the best F1-score on validation data
    This is useful when 0.5 is not the best threshold for the minority class
    """

    # get precision, recall and thresholds from the validation probabilities
    precisions, recalls, thresholds = precision_recall_curve(
        y_true,
        positive_probs
    )

    # precision_recall_curve returns one extra precision/recall value
    # so the last one is removed when calculating F1
    f1s = (
        2 * precisions[:-1] * recalls[:-1]
        / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    )

    # pick the threshold with the highest F1-score
    best_idx = int(np.argmax(f1s))

    return (
        float(thresholds[best_idx]),
        float(f1s[best_idx]),
        float(precisions[best_idx]),
        float(recalls[best_idx])
    )


def train_and_report():
    """
    runs the semi-balanced batch experiment for NON_HATE vs HD
    the model uses normal cross entropy but the batches contain a controlled
    NON_HATE HD ratio
    """

    # load the filtered dataset
    train_df, val_df, test_df = load_nonhate_vs_hd_data(
        TRAIN_FILE,
        TEST_FILE
    )

    # load the BERT tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # yokenise the datasets
    ds = make_hf_datasets(
        train_df,
        val_df,
        test_df,
        tokenizer
    )

    # load BERT with a two-class classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification",
    )

    # Main training settings.
    training_args = TrainingArguments(
        output_dir="./semi_balanced_batch_results",
        overwrite_output_dir=True,
        save_strategy="no",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=10,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )

    # use the custom Trainer with the ratio-based batch sampler
    trainer = RatioBatchTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # train the model
    trainer.train()

    # start with the normal 0.5 threshold
    threshold = 0.5

    # optionally tune the threshold on the validation set to maximise HD F1-score
    if TUNE_THRESHOLD_ON_VALIDATION:
        val_preds = trainer.predict(ds["validation"])

        val_logits = val_preds.predictions

        # convert logits into probabilities for class 1  which is HD
        val_probs = torch.softmax(
            torch.tensor(val_logits),
            dim=-1
        ).numpy()[:, 1]

        threshold, best_f1, best_p, best_r = best_threshold_for_f1(
            val_preds.label_ids,
            val_probs
        )

        print(
            f"[Validation] Best HD threshold={threshold:.4f}  "
            f"F1={best_f1:.4f}  P={best_p:.4f}  R={best_r:.4f}"
        )

    # evaluate on the test set
    test_preds = trainer.predict(ds["test"])

    y_true = test_preds.label_ids
    test_logits = test_preds.predictions

    # convert test logits into HD probabilities
    test_probs = torch.softmax(
        torch.tensor(test_logits),
        dim=-1
    ).numpy()[:, 1]

    #apply either the tuned threshold or the default 0.5 threshold
    y_pred = (test_probs >= threshold).astype(int)

    # print the final classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NON_HATE", "HD"],
        digits=4,
    )

    print("Classification Report ")
    print(report)


# this runs the experiment when the script is executed directly
if __name__ == "__main__":
    train_and_report()
