import random
import streamlit as st
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="KNN Random Sampling", page_icon="🟣", layout="centered")

st.markdown(
    """
    <style>
    body, .stApp {
      background-color: #1b0f2f;
      color: #e7ddff;
    }

    button {
      background-color: #6f4cff !important;
      color: #ffffff !important;
    }

    h1, h2, h3 {
      color: #d1c1ff;
    }

    .stDataFrame table {
      background-color: #29153f;
      color: #f0ecff;
    }

    #MainMenu,
    footer {
      visibility: hidden;
    }
    """,
    unsafe_allow_html=True,
)

st.title("KNN Random Sampling Comparison")
st.write("This demo oversamples a minority class and compares KNN accuracy before and after sampling.")

raw = [
    [1, 2, 0],
    [2, 1, 0],
    [3, 4, 1],
    [4, 3, 1],
]

data = pd.DataFrame(raw, columns=["x", "y", "label"])

@st.cache_data
def random_sample(dataframe, size):
    rows = dataframe.to_dict("records")
    result = rows.copy()
    while len(result) < size:
        result.append(random.choice(rows))
    return pd.DataFrame(result)

st.subheader("Full Original Dataset")
st.dataframe(data.reset_index(drop=True))

st.sidebar.header("Oversampling controls")
target_size = st.sidebar.number_input(
    "Oversampled dataset size",
    min_value=len(data),
    max_value=len(data) * 6,
    value=len(data),
    step=1,
)

st.sidebar.write("Best k will be selected automatically from 1-5.")

test_x = st.sidebar.number_input("Test point x", value=5, step=1)
test_y = st.sidebar.number_input("Test point y", value=5, step=1)

over_sampled = random_sample(data, target_size)

max_k = min(5, len(data), len(over_sampled))
best_k = 1
best_acc = -1.0
for k in range(1, max_k + 1):
    knn_os = KNeighborsClassifier(n_neighbors=k)
    knn_os.fit(over_sampled[["x", "y"]], over_sampled["label"])
    over_acc_k = accuracy_score(data["label"], knn_os.predict(data[["x", "y"]]))
    if over_acc_k > best_acc:
        best_acc = over_acc_k
        best_k = k

selected_k = best_k

st.sidebar.write(f"Original dataset size: {len(data)}")
st.sidebar.write(f"Oversampled dataset size: {len(over_sampled)}")
st.sidebar.write(f"Selected k = {selected_k}")

X_data = data[["x", "y"]]
y_data = data["label"]
X_oversampled = over_sampled[["x", "y"]]
y_oversampled = over_sampled["label"]

knn = KNeighborsClassifier(n_neighbors=selected_k)
knn.fit(X_data, y_data)
orig_acc = accuracy_score(y_data, knn.predict(X_data))
orig_pred = knn.predict([[test_x, test_y]])[0]

knn_over = KNeighborsClassifier(n_neighbors=selected_k)
knn_over.fit(X_oversampled, y_oversampled)
over_acc = accuracy_score(y_data, knn_over.predict(X_data))
over_pred = knn_over.predict([[test_x, test_y]])[0]

st.subheader("Oversampled Dataset")
st.dataframe(over_sampled.reset_index(drop=True))
st.write(
    "This table starts with the original 4 rows and then appends sampled rows to reach the requested size. "
    "Use the sidebar to add more values to the oversampled dataset."
)

st.write(f"Original dataset accuracy: **{orig_acc:.2f}**")
st.write(f"Oversampled dataset accuracy (evaluated on original 4 rows): **{over_acc:.2f}**")
st.write(f"Test point ({test_x}, {test_y}) prediction with original dataset: **{orig_pred}**")
st.write(f"Test point ({test_x}, {test_y}) prediction with oversampled dataset: **{over_pred}**")

st.markdown("---")
st.write("### How random sampling works")
st.write(
    "The `random_sample` function draws random rows from the training set with replacement until the desired size is reached. "
    "This produces an oversampled training set from the full dataset, not only from one label."
)
