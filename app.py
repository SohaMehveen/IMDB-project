import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Title
st.title("🎬 IMDB Sentiment Classifier")

# Load dataset
df = pd.read_csv(r"C:\Users\MDKASHEEF\OneDrive\Attachments\Desktop\imdb-project\IMDB Dataset.csv")

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df['review'] = df['review'].apply(clean_text)

# Train model (inside app)
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------------
# User Input
# -------------------------------

review = st.text_area("Enter your movie review:")

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review!")
    else:
        review_clean = clean_text(review)
        data = vectorizer.transform([review_clean])
        result = model.predict(data)[0]

        if result == "positive":
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")

# -------------------------------
# Visualization
# -------------------------------

st.subheader("📊 Dataset Analysis")

sentiment_counts = df['sentiment'].value_counts()

st.write(sentiment_counts)

fig, ax = plt.subplots()
sentiment_counts.plot(kind='bar', ax=ax)

ax.set_title("Sentiment Distribution")
ax.set_xlabel("Sentiment")
ax.set_ylabel("Count")

st.pyplot(fig)