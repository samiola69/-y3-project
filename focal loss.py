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

# silence HF + Datasets logs/progress bars
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"
TEXT_COL = "text"
HD_COL = "hd"      # name of the "human degradation" flag column
VO_COL = "vo"      # name of the "vulgar/offensive" flag column

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
USE_FP16 = True  # only if CUDA is available


'''
    loads two TSV files train/test drops rows with missing critical fields
    filters to XOR rows, maps XOR to a single target label and returns
    train_df, val_df, test_df with a held-out validation split from train
'''
def load_xor_data(train_path, test_path):
    train = pd.read_csv(train_path, sep=SEP)  # read train TSV into DataFrame
    test = pd.read_csv(test_path, sep=SEP)    # read test TSV into DataFrame

    # keep only rows that have both text and both label flags present
    train = train.dropna(subset=[TEXT_COL, HD_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, VO_COL]).copy()

    # XOR filter  keep rows where exactly ONE of (hd, vo) is 1
    train_xor = train[(train[HD_COL].astype(int) ^ train[VO_COL].astype(int)).astype(bool)].copy()
    test_xor = test[(test[HD_COL].astype(int) ^ test[VO_COL].astype(int)).astype(bool)].copy()

    '''
        convert (hd, vo) to single target
          target = 0 for HD (hd==1, vo==0)
          target = 1 for VO (hd==0, vo==1)
    '''
    def map_target(df):
        df[HD_COL] = df[HD_COL].astype(int)   # ensure integer 0/1
        df[VO_COL] = df[VO_COL].astype(int)
        df["target"] = np.where(df[HD_COL] == 1, 0, 1)
        return df[[TEXT_COL, "target"]]    # keep only text + label

    train_xor = map_target(train_xor)   # map XOR labels for train
    test_xor = map_target(test_xor)     # map XOR labels for test

    # split a validation set out of the (already) training data
    train_df, val_df = train_test_split(
        train_xor, test_size=0.175, stratify=train_xor["target"], random_state=42
    )

    # return copies with fresh 0..N-1 indices
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_xor.reset_index(drop=True)


# class weights
def class_weights_from_targets(y):
    '''
       compute inverse frequency class weights for a 2 class problem
       this yields larger weights for the minority class
    '''
    y = np.asarray(y)   # ensure numpy array
    n0 = (y == 0).sum()  # count class-0 examples
    n1 = (y == 1).sum()  # count class-1 examples
    N = len(y)           # total examples

    # each weight = N / (2 * n_class). This normalizes so weights roughly average to 1
    w0 = N / (2 * max(n0, 1))
    w1 = N / (2 * max(n1, 1))
    return [float(w0), float(w1)]


class FocalLossMulticlass(nn.Module):
    '''
        standard focal loss for multi-class classification
          FL = (1 - pt)^gamma * CE
        where pt = exp(-CE), CE is cross-entropy 
        gamma>0 down-weights easy examples and focuses on hard ones
    '''
    def __init__(self, class_weights=None, gamma=2.0, reduction="mean"):
        super().__init__()
        if class_weights is None:
            class_weights = [1.0, 1.0]
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float))
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        device = logits.device
        if targets.device != device:
            targets = targets.to(device)
        weights = self.class_weights.to(device)

        # compute per-example cross-entropy with class weighting
        ce = F.cross_entropy(logits, targets, weight=weights, reduction="none")

        # pt = probability for the true class  per example
        pt = torch.exp(-ce)

        # focal loss emphasize hard samples (pt small) by (1-pt)^gamma
        focal = (1 - pt) ** self.gamma * ce

        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal


# trainer using FOCAL LOSS
class FocalTrainer(Trainer):
    '''
        subclass HF Trainer to override compute_loss so we can plug in focal loss
        instead of the default cross-entropy used by the built in Trainer
    '''
    def __init__(self, focal_loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focal = focal_loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = self._focal(logits, labels)
        return (loss, outputs) if return_outputs else loss


# HF datasets/tokenization
def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    def tok_fn(batch):
        return tokenizer(batch[TEXT_COL], padding="max_length", truncation=True, max_length=128)

    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    ds = ds.map(tok_fn, batched=True)   # no disable_tqdm argument
    ds = ds.rename_column("target", "labels")
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


# Train & print ONLY per-class report
def train_and_report():
    train_df, val_df, test_df = load_xor_data(TRAIN_FILE, TEST_FILE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    cw = class_weights_from_targets(train_df["target"].values)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, problem_type="single_label_classification"
    )

    # use only parameters guaranteed to exist in all versions
    training_args = TrainingArguments(
        output_dir="./_tmp",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=USE_FP16 and torch.cuda.is_available(),
        logging_steps=1,  # must be non-zero
    )

    focal = FocalLossMulticlass(class_weights=cw, gamma=2.0)
    trainer = FocalTrainer(
        focal_loss_module=focal,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    trainer.train()

    preds = trainer.predict(ds["test"])
    y_true = preds.label_ids
    y_pred = preds.predictions.argmax(axis=-1)
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["HD", "VO"], digits=4
    )
    print(report)  


if __name__ == "__main__":
    train_and_report()





