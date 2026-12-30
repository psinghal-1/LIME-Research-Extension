
from pathlib import Path
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
root = Path(__file__).resolve().parent
data_path = root / "data" / "SMSSpamCollection"

df = pd.read_csv(
    data_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1"
)

df = df.dropna().drop_duplicates(subset=["message"])
df = df[df["label"].isin(["ham", "spam"])]
X = df["message"]
y = (df["label"] == "spam").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LogisticRegression(max_iter=1000, class_weight="balanced")
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Total unique messages:", len(df))
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))
print("\nClassification Report:")
print(classification_report(y_test, predictions, digits=3))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
output_dir = root / "models"
output_dir.mkdir(exist_ok=True)
dump(model, output_dir / "spam_model.joblib")
pd.DataFrame({
    "message": X_test,
    "label": y_test
}).to_csv(output_dir / "test_messages.csv", index=False)

print("\nModel and test data saved successfully.")