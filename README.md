# 🍿 AI Movie Recommendation Engine (NLP)

A Machine Learning recommendation system built to analyze and suggest movies based on plot summaries using Natural Language Processing (NLP).

## 🚀 Project Overview
Instead of relying on basic genre matching, this AI reads the actual text of 5,000+ movie plot summaries to find deep semantic similarities between films. It acts as a terminal-based "mini-Netflix" search engine.
* **Vectorization:** Used `TfidfVectorizer` to convert text (plot summaries) into mathematical matrices, filtering out "stop words" to focus on unique, identifying keywords.
* **Similarity Metric:** Implemented `cosine_similarity` to calculate the exact angle/distance between movie vectors to find the top 5 closest matches.
* **Dataset:** Engineered using the TMDB 5000 Movie Dataset.

## 🛠️ Tech Stack
* **Python**
* **Pandas** (Data Manipulation & Cleaning)
* **Scikit-Learn** (Machine Learning & NLP)

## 💻 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/yourusername/ai_movie_recommender.git](https://github.com/yourusername/ai_movie_recommender.git)
   cd ai_movie_recommender