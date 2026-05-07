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


# this reduces unnecessary output from Hugging Face and the datasets library
# it makes the training results easier to read in the console
hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
# training and testing files
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# main dataset columns
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter speech
VO_COL = "vo"      # vulgar/offensive language

# model and training settings
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16

# focal loss is trained for slightly more epochs because it focuses more on
# harder examples  which may take longer to learn properly
EPOCHS = 5

# a lower learning rate is used to make the updates more controlled
LR = 1e-5


def load_nonhate_vs_vo_data(train_path, test_path):
    """
   l oads the GHC dataset and prepares the NON_HATE vs VO classification task
    Only clean NON_HATE and VO-only examples are kept
    """

    # load the train and test datasets, then remove rows with missing values
    # in the columns needed for this experiment
    train = pd.read_csv(train_path, sep=SEP).dropna(
        subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]
    )

    test = pd.read_csv(test_path, sep=SEP).dropna(
        subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]
    )

    def filter_two_classes(df):
        # keep only examples that clearly belong to one of the two groups
        # NON_HATE has no HD, CV or VO label
        # VO-only has the VO label but no HD or CV label
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        vo_only  = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 1)

        return df[non_hate | vo_only].copy()

    # apply the class filtering to the train and test data
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # create the binary target label
    # 0 = NON_HATE
    # 1 = VO
    train_bin["target"] = np.where(train_bin[VO_COL] == 1, 1, 0)
    test_bin["target"] = test_bin[VO_COL].astype(int)

    # split the training data into a training and validation set
    # stratify keeps the class ratio similar in both sets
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
    focal loss gives more attention to difficult examples that the model
    is not already classifying confidently

    in this version the VO class is given a higher alpha weight  which means
    errors on VO examples have a stronger effect during training
    """

    def __init__(self, gamma=3.0, alpha_weight=8.0):
        super().__init__()

        # gamma controls how strongly the loss focuses on harder examples
        self.gamma = gamma

        # alpha gives extra weight to the minority/target class
        # jere  class 0 = NON_HATE has weight 1.0
        # and class 1 = VO has a stronger weight
        self.register_buffer(
            "alpha",
            torch.tensor([1.0, alpha_weight], dtype=torch.float)
        )

    def forward(self, logits, targets):
        # move the class weights to the same device as the model outputs
        weights = self.alpha.to(logits.device)

        # first calculate normal weighted cross entropy for each example
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=weights,
            reduction="none"
        )

        # pt represents how confidently the model predicted the correct class
        # A high pt means the example was easier for the model
        pt = torch.exp(-ce_loss)
        
        # the focal part reduces the loss from easy examples and gives more
        # importance to harder or misclassified examples
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()


class FocalTrainer(Trainer):
    """
    this custom Trainer is needed so that the focal loss function is used
    instead of the default Hugging Face cross entropy loss
    """

    def __init__(self, focal_loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focal = focal_loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # separate the labels from the rest of the model inputs
        labels = inputs.pop("labels")

        # run the input text through BERT
        outputs = model(**inputs)

        # these are the raw prediction scores for each class
        logits = outputs.logits

        # calculate focal loss using the models logits and the true labels
        loss = self._focal(logits, labels)

        return (loss, outputs) if return_outputs else loss


def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    """
    converts the pandas DataFrames into Hugging Face datasets and tokenises
    the text so it can be passed into BERT
    """

    # tokenise the text using BERTs tokenizer
    # padding and truncation make sure all examples are the same maximum length
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    # convert the train, validation and test DataFrames into Hugging Face format
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    # apply tokenisation to all three datasets
    ds = ds.map(tok_fn, batched=True)

    # the Trainer expects the target column to be called labels
    ds = ds.rename_column("target", "labels")

    # keep only the columns needed by BERT and convert them into PyTorch tensors
    ds.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return ds


def plot_roc_curve(y_true, y_probs):
    """
    plots the ROC curve for the VO class.
    This helps show how well the model separates NON_HATE and VO across
    different probability thresholds
    """

    # calculate the false positive rate and true positive rate
    fpr, tpr, _ = roc_curve(y_true, y_probs)

    # calculate the area under the ROC curve
    roc_auc = auc(fpr, tpr)

    # create the ROC plot
    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label=f"ROC curve (AUC = {roc_auc:.4f})"
    )

    # this dashed line represents random classification
    plt.plot(
        [0, 1],
        [0, 1],
        color="navy",
        lw=2,
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Focal Loss")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    plt.show()


def train_and_report():
    """
    runs the full focal loss experiment:
    data filtering, tokenisation, model training, testing and ROC plotting
    """

    # ;oad the NON_HATE vs VO data
    train_df, val_df, test_df = load_nonhate_vs_vo_data(TRAIN_FILE, TEST_FILE)

    #load the BERT tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # tokenise and prepare the datasets
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    # load BERT with a classification layer for two output classes
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification"
    )

    # training settings for this focal loss experiment
    # the best model is loaded at the end based on validation performance
    training_args = TrainingArguments(
        output_dir="./aggressive_focal",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LR,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),
    )

    # create the focal loss function
    # gamma controls the focus on hard examples, while alpha_weight gives more
    # importance to the VO class
    focal_module = AggressiveFocalLoss(
        gamma=3.0,
        alpha_weight=8.0
    )

    # use the custom Trainer so focal loss is applied during training
    trainer = FocalTrainer(
        focal_loss_module=focal_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )

    #train the model
    print("Training Focal Loss Model")
    trainer.train()

    # evaluate the trained model on the test set
    print("Evaluating")
    preds = trainer.predict(ds["test"])

    # True labels from the test set
    y_true = preds.label_ids

    # convert logits into probabilities
    # the probability for class 1 is used because class 1 = VO
    logits = torch.from_numpy(preds.predictions)
    y_probs = F.softmax(logits, dim=-1)[:, 1].numpy()

    #convert logits into final predicted labels
    y_pred = np.argmax(preds.predictions, axis=-1)

    # print the classification report with precision, recall and F1-score
    print("\nClassification Report ")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["NON_HATE", "VO"],
            digits=4
        )
    )

    # plot the ROC curve to show threshold based performance
    plot_roc_curve(y_true, y_probs)


# this runs the experiment when the script is executed directly
if __name__ == "__main__":
    train_and_report()