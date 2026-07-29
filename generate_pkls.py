from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# Works in both a Python script and Jupyter Notebook.
try:
    PROJECT_DIR = Path(__file__).resolve().parent
except NameError:
    PROJECT_DIR = Path.cwd()

OUTPUT_DIR = PROJECT_DIR / "artifacts"
OUTPUT_DIR.mkdir(exist_ok=True)


def find_csv(*possible_names):
    """Find a CSV file regardless of filename capitalization."""

    for name in possible_names:
        path = PROJECT_DIR / name

        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find any of these files: "
        + ", ".join(possible_names)
    )


# --------------------------------------------------
# 1. Locate the datasets
# --------------------------------------------------

books_path = find_csv(
    "Books.csv",
    "books.csv"
)

ratings_path = find_csv(
    "Ratings.csv",
    "ratings.csv"
)

print("Project directory:", PROJECT_DIR)
print("Books dataset:", books_path)
print("Ratings dataset:", ratings_path)


# --------------------------------------------------
# 2. Read the datasets
# --------------------------------------------------

print("\nReading CSV files...")

books = pd.read_csv(
    books_path,
    low_memory=False,
    dtype={"ISBN": str}
)

ratings = pd.read_csv(
    ratings_path,
    low_memory=False,
    dtype={"ISBN": str}
)

print("Original books shape:", books.shape)
print("Ratings shape:", ratings.shape)


# --------------------------------------------------
# 3. Validate required columns
# --------------------------------------------------

required_book_columns = {
    "ISBN",
    "Book-Title",
    "Book-Author",
    "Image-URL-M"
}

required_rating_columns = {
    "User-ID",
    "ISBN",
    "Book-Rating"
}

missing_book_columns = (
    required_book_columns - set(books.columns)
)

missing_rating_columns = (
    required_rating_columns - set(ratings.columns)
)

if missing_book_columns:
    raise ValueError(
        "Books.csv is missing columns: "
        f"{missing_book_columns}"
    )

if missing_rating_columns:
    raise ValueError(
        "Ratings.csv is missing columns: "
        f"{missing_rating_columns}"
    )


# --------------------------------------------------
# 4. Clean the book information
# --------------------------------------------------

print("\nCleaning book information...")

# Prevent duplicate ISBN records from multiplying
# ratings during the merge.
books = books.drop_duplicates(
    subset="ISBN"
).copy()

# Remove spaces around text values.
books["Book-Title"] = (
    books["Book-Title"]
    .astype("string")
    .str.strip()
)

books["Book-Author"] = (
    books["Book-Author"]
    .astype("string")
    .str.strip()
)

# Convert Image-URL-M from HTTP to HTTPS.
books["Image-URL-M"] = (
    books["Image-URL-M"]
    .astype("string")
    .str.strip()
    .str.replace(
        r"^http://",
        "https://",
        regex=True
    )
)

# Replace missing image URLs with an empty string.
books["Image-URL-M"] = (
    books["Image-URL-M"]
    .fillna("")
)

print(
    "Books after removing duplicate ISBNs:",
    books.shape
)


# --------------------------------------------------
# 5. Verify HTTPS conversion
# --------------------------------------------------

http_url_count = (
    books["Image-URL-M"]
    .str.startswith("http://")
    .sum()
)

https_url_count = (
    books["Image-URL-M"]
    .str.startswith("https://")
    .sum()
)

empty_url_count = (
    books["Image-URL-M"]
    .eq("")
    .sum()
)

print("\nImage URL verification:")
print("HTTP URLs remaining:", http_url_count)
print("HTTPS URLs:", https_url_count)
print("Missing/empty URLs:", empty_url_count)

if http_url_count > 0:
    raise ValueError(
        "Some Image-URL-M values still use HTTP."
    )


# --------------------------------------------------
# 6. Merge ratings with book information
# --------------------------------------------------

print("\nMerging ratings with book information...")

ratings_with_name = ratings.merge(
    books,
    on="ISBN",
    how="inner"
)

print(
    "Merged dataset shape:",
    ratings_with_name.shape
)


# --------------------------------------------------
# 7. Create popularity-based data
# --------------------------------------------------

print("\nCreating popular-books data...")

popularity_statistics = (
    ratings_with_name
    .groupby("Book-Title")["Book-Rating"]
    .agg(
        num_ratings="count",
        avg_rating="mean"
    )
    .reset_index()
)

popular_df = (
    popularity_statistics[
        popularity_statistics["num_ratings"] >= 250
    ]
    .sort_values(
        by=[
            "avg_rating",
            "num_ratings"
        ],
        ascending=[
            False,
            False
        ]
    )
    .head(50)
)

popular_df = (
    popular_df
    .merge(
        books,
        on="Book-Title",
        how="left"
    )
    .drop_duplicates("Book-Title")
    [
        [
            "Book-Title",
            "Book-Author",
            "Image-URL-M",
            "num_ratings",
            "avg_rating"
        ]
    ]
    .copy()
)

# Round ratings for cleaner display.
popular_df["avg_rating"] = (
    popular_df["avg_rating"].round(2)
)

print("Popular books:", len(popular_df))

print("\nSample popular books:")
print(
    popular_df[
        [
            "Book-Title",
            "Image-URL-M",
            "avg_rating"
        ]
    ].head()
)


# --------------------------------------------------
# 8. Select active users
# --------------------------------------------------

print("\nFiltering active users...")

user_interaction_counts = (
    ratings_with_name
    .groupby("User-ID")["Book-Rating"]
    .count()
)

active_user_ids = (
    user_interaction_counts[
        user_interaction_counts > 200
    ]
    .index
)

filtered_ratings = (
    ratings_with_name[
        ratings_with_name["User-ID"].isin(
            active_user_ids
        )
    ]
)

print("Active users:", len(active_user_ids))
print(
    "Interactions from active users:",
    len(filtered_ratings)
)


# --------------------------------------------------
# 9. Select frequently rated books
# --------------------------------------------------

print("\nFiltering frequently rated books...")

book_interaction_counts = (
    filtered_ratings
    .groupby("Book-Title")["Book-Rating"]
    .count()
)

frequent_book_titles = (
    book_interaction_counts[
        book_interaction_counts >= 50
    ]
    .index
)

final_ratings = (
    filtered_ratings[
        filtered_ratings["Book-Title"].isin(
            frequent_book_titles
        )
    ]
)

print(
    "Collaborative books:",
    len(frequent_book_titles)
)

print(
    "Filtered interactions:",
    len(final_ratings)
)


# --------------------------------------------------
# 10. Create the book-user pivot table
# --------------------------------------------------

print("\nCreating book-user matrix...")

pt = final_ratings.pivot_table(
    index="Book-Title",
    columns="User-ID",
    values="Book-Rating",
    aggfunc="mean"
)

pt = pt.fillna(0)

print("Pivot-table shape:", pt.shape)

if pt.empty:
    raise ValueError(
        "The pivot table is empty. Check the datasets "
        "and filtering thresholds."
    )


# --------------------------------------------------
# 11. Calculate cosine similarity
# --------------------------------------------------

print("\nCalculating cosine similarity...")

similarity_scores = cosine_similarity(pt)

print(
    "Similarity matrix shape:",
    similarity_scores.shape
)


# --------------------------------------------------
# 12. Save the PKL files
# --------------------------------------------------

objects_to_save = {
    "popular.pkl": popular_df,
    "pt.pkl": pt,
    "books.pkl": books,
    "similarity_scores.pkl": similarity_scores
}

print("\nSaving PKL files...")

for filename, obj in objects_to_save.items():
    output_path = OUTPUT_DIR / filename

    with open(output_path, "wb") as file:
        pickle.dump(
            obj,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    size_mb = (
        output_path.stat().st_size
        / (1024 * 1024)
    )

    print(
        f"Created: {output_path.name} "
        f"({size_mb:.2f} MB)"
    )


# --------------------------------------------------
# 13. Reload and verify the PKL files
# --------------------------------------------------

print("\nVerifying generated PKL files...")

for filename in objects_to_save:
    output_path = OUTPUT_DIR / filename

    with open(output_path, "rb") as file:
        loaded_object = pickle.load(file)

    object_shape = getattr(
        loaded_object,
        "shape",
        "No shape"
    )

    print(
        f"Verified: {filename} — "
        f"shape: {object_shape}"
    )


# --------------------------------------------------
# 14. Final HTTPS verification
# --------------------------------------------------

with open(
    OUTPUT_DIR / "books.pkl",
    "rb"
) as file:
    saved_books = pickle.load(file)

saved_http_count = (
    saved_books["Image-URL-M"]
    .fillna("")
    .str.startswith("http://")
    .sum()
)

print(
    "\nHTTP Image-URL-M values in books.pkl:",
    saved_http_count
)

if saved_http_count != 0:
    raise ValueError(
        "books.pkl still contains HTTP image URLs."
    )

print("\nAll PKL files generated successfully.")
print("Output directory:", OUTPUT_DIR)