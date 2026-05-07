import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from sentence_transformers import SentenceTransformer

# train and test files from the GHC dataset
TRAIN_FILE = "ghc_train.tsv"
TEST_FILE = "ghc_test.tsv"
SEP = "\t"

# main columns used from the dataset
TEXT_COL = "text"
HD_COL = "hd"      # human degradation
CV_COL = "cv"      # counter-speech
VO_COL = "vo"      # vulgar/offensive language

# this model converts each text into a sentence embedding
# the embeddings are then used for SMOTE and logistic regression
MODEL_NAME = "all-MiniLM-L6-v2"

# random seed helps make the split and SMOTE process reproducible
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_nonhate_vs_hd_data(train_path, test_path):
    """
    loads the GHC dataset and prepares the NON_HATE vs HD task
    only clean NON_HATE examples and HD only examples are kept
    """

    # load the original train and test files
    train = pd.read_csv(train_path, sep=SEP)
    test = pd.read_csv(test_path, sep=SEP)

    # remove rows where text or any needed label is missing
    # this avoids problems when filtering the classes
    train = train.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()
    test = test.dropna(subset=[TEXT_COL, HD_COL, CV_COL, VO_COL]).copy()

    # make sure the label columns are integers
    # the filtering conditions below rely on 0 and 1 values
    for df in (train, test):
        df[HD_COL] = df[HD_COL].astype(int)
        df[CV_COL] = df[CV_COL].astype(int)
        df[VO_COL] = df[VO_COL].astype(int)

    def filter_two_classes(df):
        # keep only two clean groups
        # NON_HATE: no HD, no CV and no VO
        # HD-only: HD is present, but CV and VO are not
        non_hate = (df[HD_COL] == 0) & (df[CV_COL] == 0) & (df[VO_COL] == 0)
        hd_only = (df[HD_COL] == 1) & (df[CV_COL] == 0) & (df[VO_COL] == 0)

        return df[non_hate | hd_only].copy()

    # apply filtering to both the train and test sets
    train_bin = filter_two_classes(train)
    test_bin = filter_two_classes(test)

    # create the binary target
    # 0 = NON_HATE
    # 1 = HD
    train_bin["target"] = np.where(train_bin[HD_COL] == 1, 1, 0)
    test_bin["target"] = np.where(test_bin[HD_COL] == 1, 1, 0)

    # only keep the text and final target label for the model
    train_bin = train_bin[[TEXT_COL, "target"]].reset_index(drop=True)
    test_bin = test_bin[[TEXT_COL, "target"]].reset_index(drop=True)

    # print the original class balance
    # this is useful evidence for explaining why SMOTE was tested
    tr0 = (train_bin["target"] == 0).sum()
    tr1 = (train_bin["target"] == 1).sum()

    te0 = (test_bin["target"] == 0).sum()
    te1 = (test_bin["target"] == 1).sum()

    print(f"[Original Train] NON_HATE={tr0}  HD={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Original Test ] NON_HATE={te0}  HD={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    # split the training data into train and validation sets
    # SMOTE is applied after this split and only to the training set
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


def encode_texts_sentence_transformer(texts, model, batch_size=64):
    """
    converts text into sentence embeddings
    each text becomes a numerical vector that can be used by SMOTE and logistic regression
    """

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    # float32 keeps the embeddings smaller and compatible with sklearn
    return embeddings.astype(np.float32)


def manual_smote(X, y, minority_class=1, k_neighbors=5, random_state=42):
    """
    simple manual SMOTE implementation.
    It creates synthetic minority-class embeddings until the classes are balanced.
    """

    rng = np.random.default_rng(random_state)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    # separate the minority and majority classes
    X_min = X[y == minority_class]
    X_maj = X[y != minority_class]

    n_min = len(X_min)
    n_maj = len(X_maj)

    print(f"[Before SMOTE] majority={n_maj}, minority={n_min}")


    # number of synthetic examples needed to match the majority class
    n_to_generate = n_maj - n_min

    # k cannot be larger than the number of available minority examples
    k = min(k_neighbors, n_min - 1)

    if k < 1:
        raise ValueError("Need at least 2 minority samples for SMOTE.")

    # find the nearest neighbours among minority-class embeddings
    nn = NearestNeighbors(n_neighbors=k + 1)
    nn.fit(X_min)

    # the first neighbour is usually the point itself, so it is removed later
    neighbor_indices = nn.kneighbors(X_min, return_distance=False)

    synthetic_samples = []

    # generate synthetic HD embeddings
    for _ in range(n_to_generate):

        # pick one random minority example
        i = rng.integers(0, n_min)
        xi = X_min[i]

        # pick one of its nearest minority neighbours
        possible_neighbors = neighbor_indices[i][1:]
        neighbor_idx = rng.choice(possible_neighbors)
        xj = X_min[neighbor_idx]

        # create a synthetic point between the original example and its neighbour
        lam = rng.random()
        x_new = xi + lam * (xj - xi)

        synthetic_samples.append(x_new)

    # add the synthetic embeddings to the original training embeddings
    X_syn = np.vstack(synthetic_samples).astype(np.float32)
    y_syn = np.full(len(X_syn), minority_class)

    X_resampled = np.vstack([X, X_syn])
    y_resampled = np.concatenate([y, y_syn])

    # print the new balance after SMOTE
    n0 = (y_resampled == 0).sum()
    n1 = (y_resampled == 1).sum()

    print(f"[After SMOTE] NON_HATE={n0}  HD={n1}  ratio={(n0 / max(n1,1)):.2f}:1")

    return X_resampled, y_resampled


def train_smote_nonhate_vs_hd_sentence_transformer():
    """
    runs the full SMOTE experiment for NON_HATE vs HD
    data loading, sentence embeddings, SMOTE, logistic regression and evaluation
    """

    # load the filtered NON_HATE vs HD data
    train_df, val_df, test_df = load_nonhate_vs_hd_data(
        TRAIN_FILE,
        TEST_FILE
    )

    # load the sentence transformer model
    st_model = SentenceTransformer(MODEL_NAME)

    # convert train, validation and test text into sentence embeddings
    X_train = encode_texts_sentence_transformer(
        train_df[TEXT_COL].tolist(),
        st_model
    )
    y_train = train_df["target"].values

    X_val = encode_texts_sentence_transformer(
        val_df[TEXT_COL].tolist(),
        st_model
    )
    y_val = val_df["target"].values

    X_test = encode_texts_sentence_transformer(
        test_df[TEXT_COL].tolist(),
        st_model
    )
    y_test = test_df["target"].values

    print(f"Original training embedding shape: {X_train.shape}")

    # qpply SMOTE only to the training embeddings
    # validation and test sets are left unchanged to keep evaluation fair
    X_train_smote, y_train_smote = manual_smote(
        X_train,
        y_train,
        minority_class=1,
        k_neighbors=5,
        random_state=RANDOM_SEED
    )

    print(f"SMOTE training embedding shape: {X_train_smote.shape}")

    # train logistic regression on the SMOTE balanced embeddings
    # this uses the sentence embeddings as features instead of fine-tuning BERT
    clf = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_SEED
    )

    clf.fit(X_train_smote, y_train_smote)

    # evaluate on the original validation and test embedding
    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    print("\nValidation Report (SMOTE + Sentence Transformer)")
    print(
        classification_report(
            y_val,
            val_pred,
            target_names=["NON_HATE", "HD"],
            digits=4
        )
    )

    print("\nTest Report (SMOTE + Sentence Transformer)")
    print(
        classification_report(
            y_test,
            test_pred,
            target_names=["NON_HATE", "HD"],
            digits=4
        )
    )


# this runs the SMOTE experiment when the script is executed directly
if __name__ == "__main__":
    train_smote_nonhate_vs_hd_sentence_transformer()