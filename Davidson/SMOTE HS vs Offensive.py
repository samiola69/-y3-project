import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from sentence_transformers import SentenceTransformer



DATA_FILE = r"C:\Users\samio\Desktop\Year 3 project\Davidson\labeled_data.csv"

TEXT_COL = "tweet"
LABEL_COL = "class"

# sentence transformer used to turn tweets into numerical embeddings
MODEL_NAME = "all-MiniLM-L6-v2"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_davidson_hate_vs_offensive(data_path):
    """
    loads the Davidson dataset and prepares a binary offensive language vs hate speech task
    """

    df = pd.read_csv(data_path)

    # keep only rows with usable tweet text and labels
    df = df.dropna(subset=[TEXT_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    # keep only hate speech and offensive language
    # class 2 labelled as neither  is removed
    df = df[df[LABEL_COL].isin([0, 1])].copy()

    # remap labels
    # davidson class 0 = hate speech, class 1 = offensive language
    # New target: 0 = OFFENSIVE, 1 = HATE
    df["target"] = np.where(df[LABEL_COL] == 0, 1, 0)

    df = df[[TEXT_COL, "target"]].reset_index(drop=True)

    # print the original class balance
    n_off = (df["target"] == 0).sum()
    n_hate = (df["target"] == 1).sum()

    print(f"[Original Full Data] OFFENSIVE={n_off}  HATE={n_hate}  ratio={(n_off / max(n_hate,1)):.2f}:1")

    # split into train, validation and test sets
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["target"],
        random_state=RANDOM_SEED
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["target"],
        random_state=RANDOM_SEED
    )

    # print the class balance for each split
    tr0 = (train_df["target"] == 0).sum()
    tr1 = (train_df["target"] == 1).sum()
    va0 = (val_df["target"] == 0).sum()
    va1 = (val_df["target"] == 1).sum()
    te0 = (test_df["target"] == 0).sum()
    te1 = (test_df["target"] == 1).sum()

    print(f"[Train] OFFENSIVE={tr0}  HATE={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Val  ] OFFENSIVE={va0}  HATE={va1}  ratio={(va0 / max(va1,1)):.2f}:1")
    print(f"[Test ] OFFENSIVE={te0}  HATE={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def encode_texts_sentence_transformer(texts, model, batch_size=64):
    """
    converts tweet text into sentence embeddings
    """

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    return embeddings.astype(np.float32)


def manual_smote(X, y, minority_class=1, k_neighbors=5, random_state=42):
    """
    simple manual SMOTE implementation
    synthetic minority class embeddings are created until the classes are balanced
    """

    rng = np.random.default_rng(random_state)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    # separate majority and minority examples
    X_min = X[y == minority_class]
    X_maj = X[y != minority_class]

    n_min = len(X_min)
    n_maj = len(X_maj)

    print(f"[Before SMOTE] majority={n_maj}, minority={n_min}")

  

    # number of synthetic minority samples needed
    n_to_generate = n_maj - n_min

    k = min(k_neighbors, n_min - 1)


    #find nearest neighbours among minority-class embeddings
    nn = NearestNeighbors(n_neighbors=k + 1)
    nn.fit(X_min)

    neighbor_indices = nn.kneighbors(X_min, return_distance=False)

    synthetic_samples = []

    for _ in range(n_to_generate):
        # pick one minority sample and one of its nearest neighbours
        i = rng.integers(0, n_min)
        xi = X_min[i]

        possible_neighbors = neighbor_indices[i][1:]  # excludes itself
        neighbor_idx = rng.choice(possible_neighbors)
        xj = X_min[neighbor_idx]

        # create a new synthetic point between the two embeddings
        lam = rng.random()
        x_new = xi + lam * (xj - xi)

        synthetic_samples.append(x_new)

    X_syn = np.vstack(synthetic_samples).astype(np.float32)
    y_syn = np.full(len(X_syn), minority_class)

    X_resampled = np.vstack([X, X_syn])
    y_resampled = np.concatenate([y, y_syn])

    # Print new balance after SMOTE
    n0 = (y_resampled == 0).sum()
    n1 = (y_resampled == 1).sum()

    print(f"[After SMOTE] OFFENSIVE={n0}  HATE={n1}  ratio={(n0 / max(n1,1)):.2f}:1")

    return X_resampled, y_resampled


def train_smote_davidson_hate_vs_offensive():
    """
    runs the SMOTE + sentence transformer experiment on the Davidson dataset
    """

    train_df, val_df, test_df = load_davidson_hate_vs_offensive(DATA_FILE)

    # load sentence transformer and convert text into embeddings
    st_model = SentenceTransformer(MODEL_NAME)

    X_train = encode_texts_sentence_transformer(train_df[TEXT_COL].tolist(), st_model)
    y_train = train_df["target"].values

    X_val = encode_texts_sentence_transformer(val_df[TEXT_COL].tolist(), st_model)
    y_val = val_df["target"].values

    X_test = encode_texts_sentence_transformer(test_df[TEXT_COL].tolist(), st_model)
    y_test = test_df["target"].values

    print(f"Original training embedding shape  {X_train.shape}")

    # apply SMOTE only to the training embeddings
    # validation and test sets remain unchanged
    X_train_smote, y_train_smote = manual_smote(
        X_train,
        y_train,
        minority_class=1,   # HATE
        k_neighbors=5,
        random_state=RANDOM_SEED
    )

    print(f"SMOTE training embedding shape{X_train_smote.shape}")

    # train logistic regression on the SMOTE-balanced embeddings
    clf = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_SEED
    )

    clf.fit(X_train_smote, y_train_smote)

    # evaluate on original validation and test data
    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    print("\nValidation Report(SMOTE)")
    print(
        classification_report(
            y_val,
            val_pred,
            target_names=["OFFENSIVE", "HATE"],
            digits=4
        )
    )

    print("\nTest Report (SMOTE)")
    print(
        classification_report(
            y_test,
            test_pred,
            target_names=["OFFENSIVE", "HATE"],
            digits=4
        )
    )


if __name__ == "__main__":
    train_smote_davidson_hate_vs_offensive()