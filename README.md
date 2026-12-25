# FolioMatch — Book Recommendation System (Python + Streamlit)

A beginner-friendly, content-based **Book Recommendation System** built with **Python**, **Pandas**, **Scikit-learn**, **Plotly**, and **Streamlit**.

It recommends books based on your favourite genres, authors, language, rating range, and reading history using **TF-IDF Vectorization** and **Cosine Similarity**.

## Project Structure

```text
book-recommendation-system/
├── app.py               # Streamlit web application (6 interactive pages)
├── recommendation.py    # TF-IDF & Cosine Similarity ML engine
├── data.py              # Dataset loading, cleaning, and JSON history storage
├── books.csv            # Sample catalog with 120 curated books across 12 genres
├── requirements.txt     # Python package dependencies
└── README.md            # Installation and execution instructions
```

## Quick Start in VS Code

1. **Open the project folder** in VS Code:
   ```bash
   cd book-recommendation-system
   ```

2. **Create and activate a virtual environment** (recommended):
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

5. Your browser will open automatically at `http://localhost:8501`.

## How the ML Model Works

- **Weighted Feature Soup**: Each book combines Genre (`3×`), Author (`2×`), Title (`2×`), and Description (`1×`).
- **TF-IDF Vectorizer**: Converts text features into sublinear normalized TF-IDF vectors with unigrams and bigrams, removing English stop words.
- **Cosine Similarity**: Computes similarity between your personal preference profile vector (genres + authors + books marked Read/Reading/Want to Read) and every unread book in the catalog.
- **Feedback Loop**: Changing your reading list or personal star rating immediately updates recommendations.
