
import streamlit as st
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)


# --------------------------------------------------
# App Title and Introduction
# --------------------------------------------------

st.title("🎫 HelpDesk AI")

st.write(
    """
    Welcome to HelpDesk AI!

    This beginner-friendly machine learning app classifies
    customer support requests into one of three categories:

    - Technology
    - Billing
    - Account Access

    Enter a support request below and let the AI predict
    which department should handle it.
    """
)

st.divider()


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


@st.cache_data
def load_data(csv_contents):
    from io import StringIO

    return pd.read_csv(StringIO(csv_contents))


@st.cache_resource
def train_and_evaluate(csv_contents):

    # Load the original CSV contents
    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    required_columns = {"request", "category"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "The CSV must contain request and category columns."
        )

    # Keep only the required columns
    df = df[["request", "category"]].copy()

    # Check for missing values
    if df.isnull().any().any():
        raise ValueError(
            "The dataset contains missing values."
        )

    # Check for blank values
    if (
        df["request"].astype(str).str.strip().eq("").any()
        or df["category"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "The dataset contains blank values."
        )

    # Check total number of requests
    if len(df) != 90:
        raise ValueError(
            "The dataset must contain exactly 90 requests."
        )

    # Check category counts
    category_counts = df["category"].value_counts().to_dict()

    if category_counts != EXPECTED_COUNTS:
        raise ValueError(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    # Prepare features and labels
    X = df["request"]
    y = df["category"]

    # Split into training and testing datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using unseen test data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return (
        model,
        accuracy,
        len(X_test),
        category_counts
    )


# --------------------------------------------------
# Load, Validate, Train, and Evaluate
# --------------------------------------------------

if not DATA_PATH.exists():

    st.error(
        "⚠️ We couldn't find tickets.csv. "
        "Please place tickets.csv in the same folder as app.py."
    )

    st.stop()

try:

    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    if not csv_contents.strip():
        st.error(
            "Your tickets.csv file is empty. "
            "Please provide the original support request dataset."
        )
        st.stop()

    model, accuracy, test_size, category_counts = (
        train_and_evaluate(csv_contents)
    )

except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:

    st.error(
        f"⚠️ Invalid dataset: {error}"
    )

    st.stop()

except Exception:

    st.error(
        "Something went wrong while loading the dataset. "
        "Please check your tickets.csv file."
    )

    st.stop()


# --------------------------------------------------
# Dataset Overview
# --------------------------------------------------

st.header("📊 Dataset Overview")

st.write(
    "The AI model was trained using your fictional support request dataset."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Technology",
        category_counts["Technology"]
    )

with col2:
    st.metric(
        "Billing",
        category_counts["Billing"]
    )

with col3:
    st.metric(
        "Account Access",
        category_counts["Account Access"]
    )

st.divider()


# --------------------------------------------------
# Model Evaluation
# --------------------------------------------------

st.header("🤖 Model Performance")

metric1, metric2 = st.columns(2)

with metric1:
    st.metric(
        "Test Accuracy",
        f"{accuracy * 100:.2f}%"
    )

with metric2:
    st.metric(
        "Test Examples",
        test_size
    )

st.write(
    """
    **What does accuracy mean?**

    Accuracy measures how many requests the model classified
    correctly in the fictional test dataset.

    The dataset was split into 80% training data and 20%
    testing data.

    Accuracy measures performance on fictional test data.
    It does not represent the confidence of an individual
    prediction.
    """
)

st.divider()


# --------------------------------------------------
# Request Classification Interface
# --------------------------------------------------

st.header("📝 Classify a Support Request")

st.write(
    "Describe the customer's problem below. "
    "The AI will predict the appropriate support category."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications."
    )
)

if st.button(
    "🔍 Classify Request",
    type="primary",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]

        st.subheader("Classification Result")

        st.success(
            f"Predicted Category: {prediction}"
        )


# --------------------------------------------------
# Example Support Requests
# --------------------------------------------------

st.divider()

st.header("💡 Example Support Requests")

st.write(
    "Try entering one of these examples into the text box above."
)

st.markdown(
    """
    **Example 1 — Technology**

    My computer crashes whenever I open large files.

    **Example 2 — Billing**

    I was charged twice for the same subscription.

    **Example 3 — Account Access**

    I forgot my password and cannot sign in to my account.
    """
)


# --------------------------------------------------
# How It Works
# --------------------------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset**

    The app loads 90 fictional support requests from tickets.csv.

    **2. Data Preparation**

    The requests are separated into training data (80%)
    and testing data (20%).

    **3. TF-IDF Vectorization**

    TF-IDF converts text into numerical features that
    the machine learning model can understand.

    **4. Model Training**

    Logistic Regression learns patterns from the training
    requests and their assigned categories.

    **5. Prediction**

    When a new request is entered, the trained model predicts
    whether it belongs to Technology, Billing, or Account Access.

    **6. Evaluation**

    The model's accuracy is measured using the separate
    testing dataset.
    """
)


# --------------------------------------------------
# Privacy and Disclaimer
# --------------------------------------------------

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption(
    "HelpDesk AI | Beginner Machine Learning Classroom Project"
)
