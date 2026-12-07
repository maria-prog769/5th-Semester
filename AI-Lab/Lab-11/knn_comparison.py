
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

df = pd.DataFrame({
    "speed": [2, 3, 4, 5, 6, 7, 8],
    "strength": [3, 4, 5, 6, 5, 5, 5],
    "level": [
        "Beginner", "Beginner", "Beginner", "Beginner",
        "Advanced", "Advanced", "Beginner"
    ]
})

X = df[["speed", "strength"]]
y = df["level"]

new_player = pd.DataFrame({
    "speed": [9],
    "strength": [5]
})

# K = 1
model1 = KNeighborsClassifier(n_neighbors=1)
model1.fit(X, y)
prediction1 = model1.predict(new_player)
print("Prediction with K=1:", prediction1[0])

# K = 3
model3 = KNeighborsClassifier(n_neighbors=3)
model3.fit(X, y)
prediction3 = model3.predict(new_player)
print("Prediction with K=3:", prediction3[0])

# K = 1 and K = 3 give different results because
# they use different numbers of nearest neighbors for voting.
