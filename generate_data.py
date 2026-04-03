import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_movie_data(num_samples=5000):
    """Generates synthetic IMDb-style movie data."""
    
    # Lists for categorical features
    genres = ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Romance', 'Thriller', 'Horror', 'Fantasy', 'Animation', 'Crime', 'Documentary', 'Mystery']
    directors = [
        'Christopher Nolan', 'Steven Spielberg', 'Martin Scorsese', 'Quentin Tarantino', 
        'James Cameron', 'Ridley Scott', 'Peter Jackson', 'David Fincher', 'Denis Villeneuve', 
        'Wes Anderson', 'Greta Gerwig', 'Bong Joon Ho', 'Alfred Hitchcock', 'Stanley Kubrick', 
        'Francis Ford Coppola', 'Hayao Miyazaki', 'Guillermo del Toro', 'Other'
    ]
    languages = ['English', 'Spanish', 'French', 'Korean', 'Hindi', 'Japanese', 'German', 'Italian', 'Mandarin', 'Arabic']
    
    # Base configuration mapping for ratings
    genre_bonus = {'Drama': 0.8, 'Documentary': 1.0, 'Animation': 0.6, 'Horror': -0.5, 'Action': 0.2, 'Comedy': -0.2}
    director_bonus = {'Christopher Nolan': 1.5, 'Martin Scorsese': 1.2, 'Quentin Tarantino': 1.2, 'Bong Joon Ho': 1.0, 'Other': 0.0}
    language_bonus = {'English': 0.1, 'Korean': 0.3, 'Japanese': 0.2}
    
    data = []
    
    for _ in range(num_samples):
        genre = random.choice(genres)
        director = random.choice(directors)
        language = random.choice(languages)
        
        # Numeric features
        year = random.randint(1980, 2024)
        
        # Duration: Normal distribution centered around 110 mins
        duration = int(np.random.normal(110, 20))
        duration = max(70, min(240, duration))
        
        # Votes: Log-normal distribution to simulate real-world skew
        votes = int(np.random.lognormal(mean=9, sigma=1.5))
        votes = max(100, min(votes, 2500000))
        
        # Calculate rating based on features + noise
        base_rating = 5.5
        rating = base_rating
        
        # Adjust rating based on categorical features
        rating += genre_bonus.get(genre, 0)
        rating += director_bonus.get(director, 0.2)
        rating += language_bonus.get(language, 0)
        
        # Adjust rating based on numeric features
        # Longer movies tend to have slightly higher ratings (epic scale)
        rating += (duration - 100) * 0.005 
        # Movies with more votes generally have better ratings due to survivorship bias
        rating += np.log10(votes) * 0.4
        
        # Add random noise
        rating += np.random.normal(0, 0.8)
        
        # Clamp rating between 1.0 and 10.0 and round
        rating = round(max(1.0, min(10.0, rating)), 1)
        
        data.append({
            'genre': genre,
            'duration': duration,
            'votes': votes,
            'director': director,
            'language': language,
            'year': year,
            'rating': rating
        })
        
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv('movies.csv', index=False)
    print(f"✅ Generated synthetic dataset 'movies.csv' with {num_samples} records.")
    
if __name__ == "__main__":
    generate_movie_data(6000)
