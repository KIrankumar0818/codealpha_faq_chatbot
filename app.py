import streamlit as st
import pandas as pd
import nltk
import string
import base64

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Function for background image
def add_bg_from_local(image_file):

    with open(image_file, "rb") as image:
        encoded_string = base64.b64encode(image.read()).decode()

    st.markdown(
        f"""
        <style>

        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded_string}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        h1, h3, label {{
            color: white !important;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

# Set page
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖"
)

# Load FAQ data
df = pd.read_csv("faq.csv")

# Preprocessing function
def preprocess(text):

    text = text.lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    words = word_tokenize(text)

    stop_words = set(stopwords.words('english'))

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)

# Clean questions
df["Cleaned_Question"] = df["Question"].apply(preprocess)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Cleaned_Question"])

# Chatbot function
def chatbot(user_question):

    cleaned_question = preprocess(user_question)

    user_vector = vectorizer.transform([cleaned_question])

    similarity = cosine_similarity(user_vector, X)

    best_match_index = similarity.argmax()

    best_score = similarity[0][best_match_index]

    if best_score < 0.3:
        return "Sorry, I don't understand."

    answer = df.iloc[best_match_index]["Answer"]

    return answer

# UI
st.markdown(
    "<h1 style='text-align:center;'>🤖 AI FAQ Chatbot</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h3>Ask your question below</h3>",
    unsafe_allow_html=True
)

user_input = st.text_input("")

if st.button("Send"):

    if user_input != "":

        response = chatbot(user_input)

        st.success(response)

    else:
        st.warning("Please enter a question.")