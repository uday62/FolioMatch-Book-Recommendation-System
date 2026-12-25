"""
recommendation.py — Content-Based Filtering engine powered by
TF-IDF Vectorization and Cosine Similarity (Scikit-learn).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BookRecommender:
    """
    Content-Based Book Recommendation System using TF-IDF + Cosine Similarity.

    Features combined for each book:
    - Genre (weighted 3x for strong topical clustering)
    - Author name (weighted 2x for style consistency)
    - Book Title (weighted 2x)
    - Description (weighted 1x for semantic themes and keywords)
    """

    def __init__(self, books_df: pd.DataFrame) -> None:
        if books_df is None or books_df.empty:
            raise ValueError("Cannot initialize BookRecommender with an empty dataset.")

        self.df = books_df.copy().reset_index(drop=True)
        self.df["_combined_features"] = self._build_feature_soup(self.df)

        # Build TF-IDF matrix with sublinear term frequency scaling
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            sublinear_tf=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["_combined_features"])
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())

        # Precompute item-to-item cosine similarity matrix
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        # Fast lookup: Book ID -> DataFrame row index
        self.id_to_idx: Dict[int, int] = {
            int(row["Book ID"]): idx for idx, row in self.df.iterrows()
        }

    @staticmethod
    def _build_feature_soup(df: pd.DataFrame) -> pd.Series:
        genre = df["Genre"].fillna("").astype(str)
        author = df["Author"].fillna("").astype(str)
        title = df["Book Title"].fillna("").astype(str)
        desc = df["Description"].fillna("").astype(str)

        return (
            (genre + " ") * 3
            + (author + " ") * 2
            + (title + " ") * 2
            + desc
        ).str.lower()

    def _extract_shared_keywords(
        self, vec_a: np.ndarray, vec_b: np.ndarray, top_k: int = 4
    ) -> List[str]:
        overlap = vec_a * vec_b
        nonzero_indices = np.where(overlap > 0)[0]
        if len(nonzero_indices) == 0:
            return []
        ranked = nonzero_indices[np.argsort(overlap[nonzero_indices])[::-1]][:top_k]
        return [str(self.feature_names[i]) for i in ranked]

    def get_similar_books(self, book_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Recommend books most similar to a given book based on TF-IDF Cosine Similarity.
        """
        if book_id not in self.id_to_idx:
            raise KeyError(f"Book ID {book_id} not found in catalog.")

        idx = self.id_to_idx[book_id]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        # Sort descending, skipping the book itself
        sim_scores = sorted(
            [pair for pair in sim_scores if pair[0] != idx],
            key=lambda x: (x[1], float(self.df.loc[x[0], "Average Rating"])),
            reverse=True,
        )[:top_n]

        target_vec = self.tfidf_matrix[idx].toarray().ravel()
        rows: List[Dict[str, Any]] = []
        for other_idx, raw_sim in sim_scores:
            book_row = self.df.loc[other_idx].to_dict()
            other_vec = self.tfidf_matrix[other_idx].toarray().ravel()
            match_pct = int(min(98, round((raw_sim ** 0.72) * 100 + 12))) if raw_sim > 0.01 else 0
            book_row["Similarity Score"] = round(float(raw_sim), 4)
            book_row["Match Percentage"] = match_pct
            book_row["Shared Keywords"] = ", ".join(
                self._extract_shared_keywords(target_vec, other_vec, top_k=4)
            )
            rows.append(book_row)

        return pd.DataFrame(rows)

    def recommend_for_user(
        self,
        favorite_genres: Optional[List[str]] = None,
        favorite_authors: Optional[List[str]] = None,
        preferred_language: str = "All",
        min_rating: float = 3.5,
        max_rating: float = 5.0,
        seed_book_ids: Optional[List[int]] = None,
        reading_history: Optional[Dict[str, Dict[str, Any]]] = None,
        top_n: int = 10,
        exclude_read: bool = True,
    ) -> pd.DataFrame:
        """
        Generate top-N personalized recommendations by combining a weighted user
        TF-IDF profile vector with genre, author, language, and rating preferences.
        """
        fav_genres = favorite_genres or []
        fav_authors = [a.strip().lower() for a in (favorite_authors or []) if a.strip()]
        seed_ids = seed_book_ids or []
        history = reading_history or {}

        # Build composite preference text for genre and author seeds
        query_parts: List[str] = []
        for g in fav_genres:
            query_parts.extend([g.lower()] * 3)
        for a in fav_authors:
            query_parts.extend([a] * 3)

        user_vec = np.zeros(self.tfidf_matrix.shape[1], dtype=float)
        if query_parts:
            pref_vec = self.vectorizer.transform([" ".join(query_parts)]).toarray().ravel()
            user_vec += pref_vec * 2.0

        # Add seed liked books explicitly chosen by user
        for bid in seed_ids:
            if bid in self.id_to_idx:
                idx = self.id_to_idx[bid]
                user_vec += self.tfidf_matrix[idx].toarray().ravel() * 2.3

        # Incorporate reading history feedback loop
        read_or_reading_ids = set()
        liked_anchor_indices: List[Tuple[int, str]] = []

        for bid in seed_ids:
            if bid in self.id_to_idx:
                idx = self.id_to_idx[bid]
                liked_anchor_indices.append((idx, str(self.df.loc[idx, "Book Title"])))

        for str_id, entry in history.items():
            try:
                bid = int(str_id)
            except (TypeError, ValueError):
                continue
            if bid not in self.id_to_idx:
                continue

            idx = self.id_to_idx[bid]
            status = entry.get("status", "")
            user_rating = float(entry.get("user_rating", 4.5))
            book_vec = self.tfidf_matrix[idx].toarray().ravel()

            if status == "read":
                read_or_reading_ids.add(bid)
                if user_rating >= 4.5:
                    weight = 2.2
                elif user_rating >= 4.0:
                    weight = 1.7
                elif user_rating >= 3.0:
                    weight = 0.9
                else:
                    weight = 0.25
                user_vec += book_vec * weight
                if user_rating >= 4.0:
                    liked_anchor_indices.append((idx, str(self.df.loc[idx, "Book Title"])))
            elif status == "reading":
                read_or_reading_ids.add(bid)
                user_vec += book_vec * 1.5
                liked_anchor_indices.append((idx, str(self.df.loc[idx, "Book Title"])))
            elif status == "want":
                user_vec += book_vec * 0.85

        # Cold-start fallback if user has provided zero signals
        if np.linalg.norm(user_vec) == 0:
            top_indices = self.df["Average Rating"].nlargest(5).index.tolist()
            for idx in top_indices:
                user_vec += self.tfidf_matrix[idx].toarray().ravel()

        # Normalize user profile vector
        norm = np.linalg.norm(user_vec)
        if norm > 0:
            user_vec = user_vec / norm

        # Cosine similarity between user profile and every book
        cos_scores = cosine_similarity(user_vec.reshape(1, -1), self.tfidf_matrix).ravel()

        # Filter candidate pool
        candidate_indices: List[int] = []
        for idx, row in self.df.iterrows():
            bid = int(row["Book ID"])
            if exclude_read and bid in read_or_reading_ids:
                continue
            if bid in seed_ids:
                continue
            rating = float(row["Average Rating"])
            if rating < min_rating or rating > max_rating:
                continue
            if (
                preferred_language != "All"
                and str(row["Language"]).lower() != preferred_language.lower()
            ):
                continue
            candidate_indices.append(idx)

        # Graceful fallback if filters are overly narrow
        if len(candidate_indices) < min(5, top_n):
            candidate_indices = [
                idx
                for idx, row in self.df.iterrows()
                if int(row["Book ID"]) not in read_or_reading_ids
                and int(row["Book ID"]) not in seed_ids
            ]

        rows: List[Dict[str, Any]] = []
        for idx in candidate_indices:
            row = self.df.loc[idx].to_dict()
            raw_cos = float(cos_scores[idx])
            boost = 0.0
            reasons: List[str] = []

            if str(row["Genre"]) in fav_genres:
                boost += 0.14
                reasons.append(f"Matches favourite genre: {row['Genre']}")

            author_lower = str(row["Author"]).lower()
            if any(fav in author_lower for fav in fav_authors):
                boost += 0.18
                reasons.append(f"By favourite author: {row['Author']}")

            best_anchor_title = None
            best_anchor_sim = 0.0
            for anchor_idx, anchor_title in liked_anchor_indices:
                if anchor_idx == idx:
                    continue
                sim = float(self.similarity_matrix[idx, anchor_idx])
                if sim > best_anchor_sim:
                    best_anchor_sim = sim
                    best_anchor_title = anchor_title

            if best_anchor_title and best_anchor_sim >= 0.11:
                reasons.append(f"Similar themes to {best_anchor_title}")

            boost += max(0.0, (float(row["Average Rating"]) - 3.8) * 0.06)
            if not reasons:
                reasons.append(f"Topical match in {row['Genre']}")

            combined = (min(1.0, raw_cos * 1.45) ** 0.62) * 0.78 + boost
            match_pct = int(max(52, min(98, round(combined * 100))))

            row["Cosine Similarity"] = round(raw_cos, 4)
            row["Match Percentage"] = match_pct
            row["Reason"] = " · ".join(reasons[:2])
            book_vec = self.tfidf_matrix[idx].toarray().ravel()
            row["Shared Keywords"] = ", ".join(
                self._extract_shared_keywords(user_vec, book_vec, top_k=4)
            )
            rows.append(row)

        result_df = pd.DataFrame(rows)
        if result_df.empty:
            return result_df

        result_df = result_df.sort_values(
            by=["Match Percentage", "Cosine Similarity", "Average Rating"],
            ascending=[False, False, False],
        ).head(top_n)

        return result_df.reset_index(drop=True)
