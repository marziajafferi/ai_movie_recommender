import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("📥 Loading the massive 5,000-movie database...")

# 1. Load the real-world dataset
try:
    df = pd.read_csv('tmdb_5000_movies.csv')
except FileNotFoundError:
    print("❌ Error: Could not find 'tmdb_5000_movies.csv'. Did you put it in the correct folder?")
    exit()

# 2. Data Cleaning
# We are going to teach the AI to read the 'overview' (plot summary) of every movie.
# Some older movies have blank summaries, so we fill them with empty text to prevent math crashes.
df['overview'] = df['overview'].fillna('')

print("🧠 Teaching the AI to read 5,000 plot summaries... (This might take a few seconds!)")

# 3. Turn Words into Math (TF-IDF)
# TF-IDF is an advanced NLP tool. It ignores boring words like "the" or "and", 
# and focuses on highly unique words like "spaceship" or "wizard" to find matches.
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['overview'])

# 4. Calculate the Cosine Similarity for all 5,000 movies
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 5. Create a reverse lookup so we can find a movie by its title
# We make everything lowercase so it doesn't matter if you type "batman" or "BATMAN"
df['title_lower'] = df['title'].str.lower()
indices = pd.Series(df.index, index=df['title_lower']).drop_duplicates()

def get_recommendations(title):
    title = title.lower()
    if title not in indices:
        print(f"❌ Sorry, '{title}' is not in the database. Try checking your spelling!")
        return
    
    # Find the movie in our database
    idx = indices[title]
    
    # Get the similarity scores for this movie against all 4,999 others!
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort the movies based on the score (highest to lowest)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Grab the top 5 closest matches (skipping [0] because that's the same movie)
    top_5 = sim_scores[1:6]
    
    print(f"\n🎬 Because you watched '{title.title()}', the AI recommends:")
    for i in top_5:
        movie_index = i[0]
        print(f"  👉 {df['title'].iloc[movie_index]}")

# 6. Launch the Interactive Recommender
print("\n--- WELCOME TO AI-FLIX (5000+ Movies) ---")
while True:
    print("-" * 50)
    user_input = input("Enter a movie you like (or type 'quit' to exit): ")
    
    if user_input.lower() == 'quit':
        print("👋 Thanks for using AI-Flix. Goodbye!")
        break
        
    get_recommendations(user_input)