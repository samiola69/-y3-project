import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_curve, auc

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


# this hides most of the extra Hugging Face and datasets output
# it makes the console easier to read when running the experiment
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

# dataset files
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# main columns used from the GHC dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech
VO_COL = "vo"      # vulgar/offensive language

# BERT model and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16

# focal loss is trained for more epochs because it focuses more on hard examples
EPOCHS = 5

# a lower learning rate is used so the model updates more carefully
LR = 1e-5


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    loads the GHC dataset and prepares the NON_HATE vs HD classification task
    Only clean NON_HATE examples and HD only examples are kept
    """

    # load train and test data, then remove rows with missing values in the columns needed
    train = pd.read_csv(train_path, sep=SEP).dropna(
        subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]
    )

    test = pd.read_csv(test_path, sep=SEP).dropna(
        subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]
    )

    def filter_two_classes(df):
        # keep only examples that clearly belong to one of the two groups
        # NON_HATE means hd=0, cv=0 and vo=0
        # HD-only means hd=1, but cv=0 and vo=0
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only  = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)

        return df[non_hate | hd_only].copy()

    # apply the filtering to the training and test sets
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # create the binary target variable
    # 0 = NON_HATE
    # 1 = HD
    train_bin["target"] = np.where(train_bin[HD_COL] == 1, 1, 0)
    test_bin["target"] = test_bin[HD_COL].astype(int)

    # split the training data into train and validation sets
    # stratify keeps the NON_HATE/HD ratio similar in both sets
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


class AggressiveFocalLoss(nn.Module):
    """
    focal loss is used to make the model focus more on difficult examples
    In this version  the HD class is also given a higher alpha weight
    """

    def __init__(self, gamma=3.0, alpha_weight=8.0):
        super().__init__()

        # gamma controls how strongly the loss focuses on hard examples
        self.gamma = gamma

        # manual alpha weights
        # class 0 = NON_HATE gets weight 1.0
        # class 1 = HD gets a stronger weight
        self.register_buffer(
            "alpha",
            torch.tensor([1.0, alpha_weight], dtype=torch.float)
        )

    def forward(self, logits, targets):
        # move the class weights to the same device as the model outputs
        weights = self.alpha.to(logits.device)

        # start with weighted cross entropy for each example
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=weights,
            reduction="none"
        )

        # pt is higher when the model is confident about the correct class
        pt = torch.exp(-ce_loss)
        
        # this reduces the loss for easier examples and gives more attention
        # to harder or misclassified examples
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()


class FocalTrainer(Trainer):
    """
    this custom Trainer is used so that the model trains with focal loss
    instead of the default cross entropy loss
    """

    def __init__(self, focal_loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focal = focal_loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # take labels out of the batch so they can be used in the focal loss
        labels = inputs.pop("labels")

        # tun the inputs through BERT
        outputs = model(**inputs)

        # raw prediction scores for NON_HATE and HD
        logits = outputs.logits

        # calculate the focal loss
        loss = self._focal(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the data into Hugging Face datasets and tokenises the text
    This prepares the data so it can be used by BERT
    """

    # tokenise the text
    # padding and truncation make every input the same maximum length
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # put train, validation and test data into Hugging Face Dataset format
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all datasets
    ds = ds.map(tok_fn, batched=True)

    # rename target to labels because Hugging Face Trainer expects this name
    ds = ds.rename_column("target", "labels")

    # keep only the model inputs and labels, then convert them to PyTorch tensors
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def plot_roc_curve(y_true, y_probs):
    """
    creates a ROC curve for the HD class
    This shows how well the model separates NON_HATE and HD across thresholds
    """

    # calculate false positive rate and true positive rate
    fpr, tpr, _ = roc_curve(y_true, y_probs)

    # calculate the AUC score
    roc_auc = auc(fpr, tpr)

    # plot the ROC curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label=f"ROC curve (AUC = {roc_auc:.4f})"
    )

    # this line represents random classification
    plt.plot(
        [0, 1],
        [0, 1],
        color="navy",
        lw=2,
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Focal Loss (NON_HATE vs HD)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    plt.show()


def train_and_report():
    """
    runs the full NON HATE vs HD focal loss experiment
    This includes loading data  training BERT, evaluating the model and plotting the ROC curve
    """

    # load the filtered NON_HATE vs HD data
    train_df, val_df, test_df = load_nonhate_vs_hd_data(TRAIN_FILE, TEST_FILE)

    # load BERTs tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # tokenise and prepare the datasets
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # load BERT with a classification head for two classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # main training settings
    # the save strategy matches the evaluation strategy so the best model can be loaded at the end
    training_args = TrainingArguments(
        output_dir="./aggressive_hd_focal",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LR,
        eval_strategy="epoch",  
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),
    )

    # create the focal loss function
    # gamma focuses the loss on hard examples, while alpha gives more weight to HD
    focal_module = AggressiveFocalLoss(
        gamma=3.0,
        alpha_weight=8.0
    )

    # use the custom Trainer so focal loss is used during training
    trainer = FocalTrainer(
        focal_loss_module=focal_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    # traain the model
    print("--- Training Focal Loss Model (HD Task) ---")
    trainer.train()

    # evaluate the model on the test set
    print("--- Evaluating ---")
    preds = trainer.predict(ds["test"])

    # real test labels
    y_true = preds.label_ids

    # convert logits into probabilities
    # the probability for class 1 is used because class 1 = HD
    logits = torch.from_numpy(preds.predictions)
    y_probs = F.softmax(logits, dim=-1)[:, 1].numpy()

    # convert raw model outputs into final class predictions
    y_pred = np.argmax(preds.predictions, axis=-1)

    # print the final precision, recall and F1-score results
    print("\nClassification Report")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["NON_HATE", "HD"],
            digits=4
        )
    )

    # plot the ROC curve for the HD class
    plot_roc_curve(y_true, y_probs)


# this runs the experiment when the script is executed directly
if __name__ == "__main__":
    train_and_report()