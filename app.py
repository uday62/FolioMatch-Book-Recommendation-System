"""
app.py — FolioMatch: Intelligent Book Recommendation System
Built with Python, Pandas, Scikit-learn, Plotly, and Streamlit.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from data import (
    get_unique_authors,
    get_unique_genres,
    get_unique_languages,
    load_books,
    load_reading_history,
    save_reading_history,
)
from recommendation import BookRecommender

# ---------------------------------------------------------------------------
# Page Configuration & Calm Editorial Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FolioMatch — Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F8F9FA; color: #111827; }
    .book-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 16px;
        height: 100%;
    }
    .meta-text {
        color: #6B7280;
        font-size: 0.85rem;
    }
    .match-score {
        color: #1E3A8A;
        font-weight: 600;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & ML Engine Loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_catalog() -> pd.DataFrame:
    return load_books()


@st.cache_resource(show_spinner=False)
def get_recommender(df: pd.DataFrame) -> BookRecommender:
    return BookRecommender(df)


try:
    books_df = get_catalog()
    recommender = get_recommender(books_df)
except Exception as exc:
    st.error(f"Failed to load the book catalog or ML model: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "reading_history" not in st.session_state:
    st.session_state.reading_history = load_reading_history()

if "preferences" not in st.session_state:
    st.session_state.preferences = {
        "favorite_genres": ["Science Fiction", "Mystery & Thriller"],
        "favorite_authors": ["Andy Weir", "Ursula K. Le Guin"],
        "preferred_language": "All",
        "min_rating": 3.8,
        "max_rating": 5.0,
        "seed_book_ids": [1, 25],
    }


def set_book_status(book_id: int, status: str, user_rating: float = 4.5) -> None:
    history = st.session_state.reading_history
    if status == "remove":
        history.pop(str(book_id), None)
    else:
        history[str(book_id)] = {"status": status, "user_rating": user_rating}
    save_reading_history(history)


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("FolioMatch")
    st.caption("Content-based book discovery")
    page = st.radio(
        "Navigate",
        [
            "Home Dashboard",
            "Discover Books",
            "My Preferences",
            "Recommended Books",
            "My Reading History",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    read_count = sum(
        1 for entry in st.session_state.reading_history.values() if entry.get("status") == "read"
    )
    reading_count = sum(
        1 for entry in st.session_state.reading_history.values() if entry.get("status") == "reading"
    )
    want_count = sum(
        1 for entry in st.session_state.reading_history.values() if entry.get("status") == "want"
    )
    st.markdown(
        f"**Library Summary**\n\n"
        f"- Read: **{read_count}**\n"
        f"- Currently Reading: **{reading_count}**\n"
        f"- Want to Read: **{want_count}**"
    )

# Global Top Search Bar
search_query = st.text_input(
    "Quick Search",
    placeholder="Search books by title, author, genre, or theme...",
    label_visibility="collapsed",
)
if search_query.strip() and page == "Home Dashboard":
    page = "Discover Books"


# ---------------------------------------------------------------------------
# Reusable Book Card Renderer
# ---------------------------------------------------------------------------
def render_book_card(row: pd.Series, show_match: bool = False, key_prefix: str = "card") -> None:
    bid = int(row["Book ID"])
    current_entry = st.session_state.reading_history.get(str(bid), {})
    current_status = current_entry.get("status", "none")

    with st.container(border=True):
        cover_url = str(row.get("Cover Image URL", "")).strip()
        if cover_url:
            try:
                st.image(cover_url, use_container_width=True)
            except Exception:
                pass

        if show_match and "Match Percentage" in row:
            st.markdown(
                f"<span class='match-score'>{int(row['Match Percentage'])}% match</span> · "
                f"<span class='meta-text'>★ {float(row['Average Rating']):.1f}</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span class='meta-text'>{row['Genre']} · {int(row['Publication Year'])} · ★ {float(row['Average Rating']):.1f}</span>",
                unsafe_allow_html=True,
            )

        st.markdown(f"#### {row['Book Title']}")
        st.caption(f"by {row['Author']} · {row['Language']}")
        st.write(str(row["Description"])[:165] + ("..." if len(str(row["Description"])) > 165 else ""))

        if show_match and row.get("Reason"):
            st.caption(f"Why it matches: {row['Reason']}")

        options = ["none", "want", "reading", "read"]
        labels = {
            "none": "Add to list...",
            "want": "Want to Read",
            "reading": "Currently Reading",
            "read": "Read",
        }
        selected = st.selectbox(
            "Reading status",
            options,
            index=options.index(current_status) if current_status in options else 0,
            format_func=lambda x: labels[x],
            key=f"{key_prefix}_status_{bid}",
            label_visibility="collapsed",
        )
        if selected != current_status:
            if selected == "none":
                set_book_status(bid, "remove")
            else:
                set_book_status(bid, selected, current_entry.get("user_rating", 4.5))
            st.rerun()


# ---------------------------------------------------------------------------
# Page 1: Home Dashboard
# ---------------------------------------------------------------------------
if page == "Home Dashboard":
    st.title("Home Dashboard")
    st.write("Your personal reading overview and TF-IDF content-based book recommendations.")

    genres = get_unique_genres(books_df)
    history = st.session_state.reading_history
    read_ids = [int(k) for k, v in history.items() if v.get("status") == "read"]
    fav_genre = (
        books_df[books_df["Book ID"].isin(read_ids)]["Genre"].mode().iloc[0]
        if read_ids and not books_df[books_df["Book ID"].isin(read_ids)].empty
        else (st.session_state.preferences["favorite_genres"][0] if st.session_state.preferences["favorite_genres"] else genres[0])
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Books", len(books_df))
    c2.metric("Available Genres", len(genres))
    c3.metric("Books Read", len(read_ids))
    c4.metric("Favourite Genre", fav_genre)

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Books by Genre")
        genre_counts = books_df["Genre"].value_counts().reset_index()
        genre_counts.columns = ["Genre", "Count"]
        fig_genre = px.bar(
            genre_counts,
            x="Count",
            y="Genre",
            orientation="h",
            color_discrete_sequence=["#1E3A8A"],
        )
        fig_genre.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_genre, use_container_width=True)

    with col_right:
        st.subheader("Rating Distribution")
        fig_rating = px.histogram(
            books_df,
            x="Average Rating",
            nbins=12,
            color_discrete_sequence=["#3B82F6"],
        )
        fig_rating.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_rating, use_container_width=True)

    st.subheader("Personalized Recommendations")
    prefs = st.session_state.preferences
    recs = recommender.recommend_for_user(
        favorite_genres=prefs["favorite_genres"],
        favorite_authors=prefs["favorite_authors"],
        preferred_language=prefs["preferred_language"],
        min_rating=prefs["min_rating"],
        max_rating=prefs["max_rating"],
        seed_book_ids=prefs["seed_book_ids"],
        reading_history=history,
        top_n=4,
    )
    cols = st.columns(4)
    for col, (_, row) in zip(cols, recs.iterrows()):
        with col:
            render_book_card(row, show_match=True, key_prefix="dash_rec")

    st.subheader("Top-Rated Books")
    top_books = books_df.sort_values(by=["Average Rating", "Publication Year"], ascending=[False, False]).head(4)
    cols_top = st.columns(4)
    for col, (_, row) in zip(cols_top, top_books.iterrows()):
        with col:
            render_book_card(row, show_match=False, key_prefix="dash_top")


# ---------------------------------------------------------------------------
# Page 2: Discover Books
# ---------------------------------------------------------------------------
elif page == "Discover Books":
    st.title("Discover Books")
    st.write("Search the catalog by title, author, genre, language, and rating range.")

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        selected_genres = st.multiselect("Filter by Genre", get_unique_genres(books_df))
    with f2:
        selected_lang = st.selectbox("Language", ["All"] + get_unique_languages(books_df))
    with f3:
        min_rate = st.slider("Minimum Rating", 3.5, 4.8, 3.5, 0.1)

    filtered = books_df.copy()
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[
            filtered["Book Title"].str.lower().str.contains(q, na=False)
            | filtered["Author"].str.lower().str.contains(q, na=False)
            | filtered["Genre"].str.lower().str.contains(q, na=False)
            | filtered["Description"].str.lower().str.contains(q, na=False)
        ]
    if selected_genres:
        filtered = filtered[filtered["Genre"].isin(selected_genres)]
    if selected_lang != "All":
        filtered = filtered[filtered["Language"] == selected_lang]
    filtered = filtered[filtered["Average Rating"] >= min_rate]

    st.caption(f"Showing {len(filtered)} of {len(books_df)} books")

    # Find Similar Books tool
    with st.expander("Find similar books using Cosine Similarity"):
        book_titles = books_df["Book Title"].tolist()
        picked_title = st.selectbox("Choose a book you enjoyed", book_titles)
        picked_id = int(books_df[books_df["Book Title"] == picked_title].iloc[0]["Book ID"])
        sim_df = recommender.get_similar_books(picked_id, top_n=4)
        sim_cols = st.columns(4)
        for col, (_, row) in zip(sim_cols, sim_df.iterrows()):
            with col:
                render_book_card(row, show_match=True, key_prefix="sim")

    # Display filtered catalog grid
    if filtered.empty:
        st.info("No books match your current search and filters. Try broadening your selection.")
    else:
        rows_list = list(filtered.head(24).iterrows())
        for start in range(0, len(rows_list), 3):
            cols = st.columns(3)
            for col, (_, row) in zip(cols, rows_list[start : start + 3]):
                with col:
                    render_book_card(row, show_match=False, key_prefix="disc")


# ---------------------------------------------------------------------------
# Page 3: My Preferences
# ---------------------------------------------------------------------------
elif page == "My Preferences":
    st.title("My Preferences")
    st.write("Tell FolioMatch what you enjoy. Our TF-IDF model updates your recommendations immediately.")

    prefs = st.session_state.preferences
    with st.form("preferences_form"):
        fav_genres = st.multiselect(
            "Favourite Genres",
            options=get_unique_genres(books_df),
            default=[g for g in prefs["favorite_genres"] if g in get_unique_genres(books_df)],
        )
        fav_authors = st.multiselect(
            "Favourite Authors",
            options=get_unique_authors(books_df),
            default=[a for a in prefs["favorite_authors"] if a in get_unique_authors(books_df)],
        )
        extra_authors = st.text_input(
            "Add other favourite authors (comma-separated)",
            placeholder="e.g., Agatha Christie, Carl Sagan",
        )
        lang = st.selectbox(
            "Preferred Language",
            options=["All"] + get_unique_languages(books_df),
            index=(["All"] + get_unique_languages(books_df)).index(prefs["preferred_language"])
            if prefs["preferred_language"] in ["All"] + get_unique_languages(books_df)
            else 0,
        )
        rating_range = st.slider(
            "Preferred Rating Range",
            min_value=3.5,
            max_value=5.0,
            value=(float(prefs["min_rating"]), float(prefs["max_rating"])),
            step=0.1,
        )
        seed_titles = st.multiselect(
            "Books you already loved (used as TF-IDF similarity anchors)",
            options=books_df["Book Title"].tolist(),
            default=books_df[books_df["Book ID"].isin(prefs["seed_book_ids"])]["Book Title"].tolist(),
        )

        submitted = st.form_submit_button("Save Preferences & Update Recommendations", type="primary")
        if submitted:
            merged_authors = list(fav_authors)
            if extra_authors.strip():
                merged_authors.extend([a.strip() for a in extra_authors.split(",") if a.strip()])
            seed_ids = books_df[books_df["Book Title"].isin(seed_titles)]["Book ID"].astype(int).tolist()
            st.session_state.preferences = {
                "favorite_genres": fav_genres,
                "favorite_authors": merged_authors,
                "preferred_language": lang,
                "min_rating": rating_range[0],
                "max_rating": rating_range[1],
                "seed_book_ids": seed_ids,
            }
            st.success("Preferences saved! Head to Recommended Books to view your updated matches.")


# ---------------------------------------------------------------------------
# Page 4: Recommended Books
# ---------------------------------------------------------------------------
elif page == "Recommended Books":
    st.title("Recommended Books")
    st.write("Your top 10 content-based matches powered by TF-IDF Vectorization and Cosine Similarity.")

    prefs = st.session_state.preferences
    top_n = st.slider("Number of recommendations", 5, 15, 10)
    recs = recommender.recommend_for_user(
        favorite_genres=prefs["favorite_genres"],
        favorite_authors=prefs["favorite_authors"],
        preferred_language=prefs["preferred_language"],
        min_rating=prefs["min_rating"],
        max_rating=prefs["max_rating"],
        seed_book_ids=prefs["seed_book_ids"],
        reading_history=st.session_state.reading_history,
        top_n=top_n,
    )

    if recs.empty:
        st.info("No recommendations available yet. Try adjusting your rating or language filters.")
    else:
        for start in range(0, len(recs), 2):
            cols = st.columns(2)
            for col, (_, row) in zip(cols, recs.iloc[start : start + 2].iterrows()):
                with col:
                    render_book_card(row, show_match=True, key_prefix="rec_page")


# ---------------------------------------------------------------------------
# Page 5: My Reading History
# ---------------------------------------------------------------------------
elif page == "My Reading History":
    st.title("My Reading History")
    st.write("Track Read, Currently Reading, and Want to Read books. Your ratings feed directly back into the ML model.")

    history = st.session_state.reading_history
    if not history:
        st.info("Your reading list is empty. Browse Discover Books or Recommended Books to add titles.")
    else:
        tab_all, tab_read, tab_reading, tab_want = st.tabs(
            ["All Saved", "Read", "Currently Reading", "Want to Read"]
        )
        tab_filters = [
            (tab_all, None),
            (tab_read, "read"),
            (tab_reading, "reading"),
            (tab_want, "want"),
        ]
        for tab, status_filter in tab_filters:
            with tab:
                matched_ids = [
                    int(bid)
                    for bid, info in history.items()
                    if status_filter is None or info.get("status") == status_filter
                ]
                subset = books_df[books_df["Book ID"].isin(matched_ids)]
                if subset.empty:
                    st.caption("No books in this shelf yet.")
                else:
                    for _, row in subset.iterrows():
                        bid = int(row["Book ID"])
                        entry = history[str(bid)]
                        c1, c2, c3 = st.columns([4, 2, 1])
                        with c1:
                            st.markdown(f"**{row['Book Title']}** — {row['Author']}")
                            st.caption(f"{row['Genre']} · {entry['status'].title()}")
                        with c2:
                            new_rating = st.slider(
                                "Your rating",
                                1.0,
                                5.0,
                                float(entry.get("user_rating", 4.5)),
                                0.5,
                                key=f"hist_rate_{status_filter}_{bid}",
                            )
                            if new_rating != float(entry.get("user_rating", 4.5)):
                                set_book_status(bid, entry["status"], new_rating)
                                st.rerun()
                        with c3:
                            if st.button("Remove", key=f"hist_rm_{status_filter}_{bid}"):
                                set_book_status(bid, "remove")
                                st.rerun()
                        st.divider()


# ---------------------------------------------------------------------------
# Page 6: About Project
# ---------------------------------------------------------------------------
else:
    st.title("About FolioMatch")
    st.markdown(
        """
        ### How the Recommendation Engine Works
        FolioMatch uses **Content-Based Filtering** implemented with Python and Scikit-learn:

        1. **Feature Soup Creation** — Each book combines its weighted Genre (3×), Author (2×),
           Title (2×), and Description (1×) into a clean text profile.
        2. **TF-IDF Vectorization** — `TfidfVectorizer` converts every book description into a
           numerical vector reflecting which keywords matter most across the entire catalog.
        3. **Cosine Similarity** — Measures the angle between your preference vector (genres,
           authors, and reading history ratings) and every unread book in the catalog.
        4. **Continuous Learning Loop** — Whenever you mark a book as *Read* and rate it,
           your profile vector shifts immediately to surface closer thematic matches.

        ### Project Structure
        ```
        book-recommendation-system/
        ├── app.py               # Streamlit frontend & navigation
        ├── recommendation.py    # TF-IDF & Cosine Similarity engine
        ├── data.py              # CSV loader, cleaning & history storage
        ├── books.csv            # 120-book sample dataset
        ├── requirements.txt     # Python dependencies
        └── README.md            # Setup & run guide
        ```
        """
    )
