import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the CSV
faq = pd.read_csv('Mental_Health_FAQ.csv')

# Inspect data
#print(faq.head())


# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Fit vectorizer on all questions
X = vectorizer.fit_transform(faq['Questions'])


def get_answer(user_input):
    # Convert user input to vector
    input_vec = vectorizer.transform([user_input])
    
    # Compute similarity with all FAQ questions
    similarities = cosine_similarity(input_vec, X)
    
    # Find the index of the most similar question
    best_idx = similarities.argmax()
    
    # Return the corresponding answer
    return faq['Answers'].iloc[best_idx]

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        print("Chatbot: Goodbye!")
        break
    answer = get_answer(user_input)
    print("Chatbot:", answer)


