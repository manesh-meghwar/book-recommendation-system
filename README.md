# 📚 BookWise — Book Recommendation System

> **Turn one book you love into your next great reading list.**

BookWise is an end-to-end machine-learning project that combines a
**popularity-based recommender** with **item-based collaborative filtering**.
It analyzes reader interactions from the Book-Crossing dataset, identifies
trusted community favorites, and recommends books with similar user-rating
patterns.

The project includes data exploration, preprocessing, model development,
cosine-similarity matching, HTTPS cover-image handling, serialized model
artifacts, and an interactive Flask interface.


Click Here  https://book-recommendation-system1-919s.onrender.com to see Book Recommendation System

---

## ✨ Highlights

- 📈 Ranks the **top 50 books** using rating volume and average rating
- 🔍 Finds books with similar reader-rating patterns
- 🧠 Uses **item-based collaborative filtering**
- 📐 Measures book similarity with **cosine similarity**
- ⚡ Loads precomputed objects from Pickle files for fast web responses
- 🖼️ Converts book-cover URLs from HTTP to HTTPS
- 🌗 Includes a responsive interface with light and dark themes
- 📱 Works across desktop, tablet, and mobile screens

---

## 📊 Dataset at a Glance

BookWise uses the **Book-Crossing dataset**.

| Dataset | Records | Main information |
| --- | ---: | --- |
| `Books.csv` | 271,360 | ISBN, title, author, publisher, year and cover URLs |
| `Users.csv` | 278,858 | Anonymous user ID, location and age |
| `Ratings.csv` | 1,149,780 | User ID, ISBN and book rating |

The recommendation model primarily uses `Books.csv` and `Ratings.csv`.
`Users.csv` is explored for data understanding but demographic fields are not
required by the current item-based model.

---

## 🧩 Recommendation Strategies

### 1. Popularity-Based Recommendations

The homepage presents established books rather than titles with only a few
high ratings.

The pipeline:

1. Joins ratings with book metadata using `ISBN`
2. Counts the number of ratings received by each title
3. Calculates each title's average rating
4. Keeps books with at least **250 ratings**
5. Sorts by average rating
6. Displays the top **50 books**

This creates a strong, non-personalized starting point for new visitors.

### 2. Item-Based Collaborative Filtering

The recommendation page finds titles enjoyed by readers with similar behavior.

To reduce noise, the model:

- Keeps users with more than **200 interactions**
- Keeps books with at least **50 interactions** among those active users
- Builds a book-by-user pivot table
- Replaces missing interactions with zero
- Calculates similarity between every eligible pair of books

The resulting similarity matrix has a verified shape of:

```text
(706, 706)
```

### Why Cosine Similarity?

Each book is represented as a vector of user ratings. Cosine similarity
measures the angle between two vectors:

```math
\text{similarity}(A,B)=
\frac{A \cdot B}{\lVert A\rVert \lVert B\rVert}
```

Books receive higher similarity scores when their reader-rating patterns point
in similar directions.

For example, the model's recommendations for **1984** include:

- *Animal Farm*
- *The Handmaid's Tale*
- *Brave New World*
- *The Vampire Lestat*
- *The Hours*

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A["Books.csv"] --> D["Clean and validate data"]
    B["Ratings.csv"] --> D
    C["Users.csv"] --> E["Exploratory analysis"]
    D --> F["Merge books and ratings"]
    F --> G["Popularity model"]
    F --> H["Filter active readers and books"]
    H --> I["Book × user matrix"]
    I --> J["Cosine similarity"]
    G --> K["Pickle artifacts"]
    J --> K
    K --> L["Flask application"]
    L --> M["Interactive BookWise UI"]
```

---

## 🛠️ Technology Stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Similarity method | Cosine similarity |
| Model persistence | Pickle |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Jinja |
| Experimentation | Jupyter Notebook |

---

## 📁 Suggested Project Structure

```text
book-recommender-system/
├── app.py
├── book-recommender-system.ipynb
├── requirements.txt
├── README.md
│
├── data/
│   ├── Books.csv
│   ├── Ratings.csv
│   └── Users.csv
│
├── artifacts/
│   ├── books.pkl
│   ├── popular.pkl
│   ├── pt.pkl
│   └── similarity_scores.pkl
│
└── templates/
    ├── index.html
    └── recommend.html
```

### Serialized Artifacts

| File | Purpose |
| --- | --- |
| `popular.pkl` | Top-ranked books for the homepage |
| `pt.pkl` | Filtered book-by-user pivot table |
| `books.pkl` | Book metadata used when presenting results |
| `similarity_scores.pkl` | Pairwise cosine-similarity matrix |

> **Security note:** Pickle files can execute code while loading. Only load
> artifacts that you created yourself or received from a trusted source.

---

## 🚀 Run the Project Locally

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd book-recommender-system
```

### 2. Create a virtual environment

#### Windows PowerShell

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

#### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If a requirements file is not available:

```bash
python -m pip install flask numpy pandas scikit-learn jupyter
```

### 4. Add the dataset

Place the CSV files in the location expected by the notebook or update its
paths:

```text
data/Books.csv
data/Ratings.csv
data/Users.csv
```

### 5. Run the notebook

```bash
python -m jupyter notebook
```

Open `book-recommender-system.ipynb`, update the CSV paths if necessary, and
run all cells in order.

### 6. Generate the artifacts

Save the prepared objects after training:

```python
import pickle
from pathlib import Path

artifact_directory = Path("artifacts")
artifact_directory.mkdir(exist_ok=True)

objects = {
    "popular.pkl": popular_df,
    "pt.pkl": pt,
    "books.pkl": books,
    "similarity_scores.pkl": similarity_scores,
}

for filename, value in objects.items():
    with open(artifact_directory / filename, "wb") as file:
        pickle.dump(
            value,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
```

### 7. Start Flask

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## 💻 Application Experience

### Discover

The homepage presents the strongest community favorites with:

- Book cover
- Title and author
- Average rating
- Number of reader ratings
- Search and sorting controls

### Recommend

Enter a supported title, such as:

```text
1984
```

The server locates that title in the pivot table, sorts its cosine-similarity
scores, excludes the selected book, and returns the most similar titles.

---

## 🧪 Core Recommendation Logic

```python
def recommend(book_name):
    book_index = np.where(
        pt.index == book_name
    )[0][0]

    similar_items = sorted(
        enumerate(similarity_scores[book_index]),
        key=lambda item: item[1],
        reverse=True,
    )[1:6]

    return [
        pt.index[item_index]
        for item_index, score in similar_items
    ]
```

---

## 🧠 What I Learned

This project demonstrates practical understanding of:

- Joining large datasets through shared identifiers
- Examining missing values and duplicates
- Separating popularity ranking from personalized discovery
- Reducing sparsity with support thresholds
- Building book-user matrices with Pandas
- Applying cosine similarity to recommendation problems
- Persisting trained artifacts
- Connecting an ML workflow to a Flask product
- Designing an interactive, accessible user interface

---

## ⚠️ Current Limitations

- **Cold start:** new or rarely rated books may not enter the collaborative
  catalog.
- **Exact title dependency:** the basic model expects a title found in the
  pivot table.
- **Popularity bias:** interaction thresholds favor established books.
- **No content understanding:** the model does not currently analyze genres,
  descriptions or themes.
- **Historical data:** recommendations reflect the behavior captured by the
  original dataset.
- **No offline ranking evaluation yet:** the current project validates model
  behavior qualitatively rather than reporting unsupported accuracy figures.

---

## 🔭 Future Improvements

- Add fuzzy title matching and autocomplete
- Build personalized recommendations from a user ID
- Combine collaborative and content-based scores
- Add genres and description embeddings
- Evaluate with Precision@K, Recall@K and NDCG@K
- Add diversity and novelty re-ranking
- Store feedback for continuous improvement
- Replace Pickle with a versioned model-artifact workflow
- Package and deploy with Docker and Gunicorn

---

## 📌 Resume-Ready Summary

> Developed an end-to-end book recommendation application using 1.14M+ reader
> interactions. Built popularity-based ranking and item-based collaborative
> filtering with a 706×706 cosine-similarity matrix, serialized the model
> artifacts, and integrated them into an interactive Flask interface.

---

## 📄 License

This project is intended for educational and portfolio use. Add a license file
appropriate for your repository before redistribution.

---

<div align="center">
  <strong>Built for readers, powered by patterns. 📖</strong>
</div>
