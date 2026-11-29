#PROGRAM 1:
\# Importing the libraries
import numpy as np
import pandas as pd

\# NumPy operations
arrInp = []
n = int(input("Enter the number of elements you wish to enter: "))
for i in range(n):
    arrInp.append(int(input(f"Enter element {i+1}: ")))

arr = np.array(arrInp)

print("NumPy Array:", arr)
print("Sum:", np.sum(arr))
print("Mean:", np.mean(arr))
print("Maximum:", np.max(arr))

\# Pandas operations
data = {
    'Name': ['Amit', 'Riya', 'Rahul'],
    'Marks': [85, 90, 78]
}

df = pd.DataFrame(data)

print("\nPandas DataFrame:")
print(df)

print("\nStatistical Summary:")
print(df.describe())

#OUTPUT:
Enter the number of elements you wish to enter: 5
Enter element 1: 10
Enter element 2: 20
Enter element 3: 30
Enter element 4: 40
Enter element 5: 50
NumPy Array: [10 20 30 40 50]
Sum: 150
Mean: 30.0
Maximum: 50

Pandas DataFrame:
Name	Marks
0   	Amit     	85
1   	Riya      	90
2  	Rahul    	78

Statistical Summary:
Marks
count   	3.000000
mean   	84.333333
std       	6.027714
min     	78.000000
25%    	81.500000
50%    	85.000000
75%    	87.500000
max    	90.000000 



#PROGRAM 2:
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

\# Sample data
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
Y = np.array([2, 4, 5, 4, 5])

\# Create and train the model
model = LinearRegression()
model.fit(X, Y)

\# Predict values
Y_pred = model.predict(X)

\# Display coefficients
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

\# Predict output for a new input
new_X = np.array([[6]])
prediction = model.predict(new_X)
print("Prediction for X = 6:", prediction[0])

\# Plot the regression line
plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X, Y_pred, color='red', label='Regression Line')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

#OUTPUT:
Slope: 0.6000000000000002
Intercept: 2.1999999999999993
Prediction for X = 6: 5.800000000000001 



#PROGRAM 3:
from sklearn.linear_model import LogisticRegression
import numpy as np

\# Training data: Hours studied
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])

\# Results: 0 = Fail, 1 = Pass
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

\# Create and train the model
model = LogisticRegression()
model.fit(X, y)

\# Predict for a student who studies 'n' hours
n = int(input("Enter the number of hours: "))
hours = np.array([[n]])
prediction = model.predict(hours)

\# Display the result
if prediction[0] == 1:
    print("Student will Pass")
else:
    print("Student will Fail")

#OUTPUT:
Enter the number of hours: 11
Student will Pass

Enter the number of hours: 2
Student will Fail  


#PROGRAM 4:
import pandas as pd
import math
from collections import Counter

\# Calculate entropy
def entropy(data):
    total = len(data)
    counts = Counter(data)
    result = 0
    for count in counts.values():
        p = count / total
        result -= p * math.log2(p)
    return result

\# Calculate information gain
def information_gain(df, attribute, target):
    total_entropy = entropy(df[target])
    weighted_entropy = 0
    for value in df[attribute].unique():
        subset = df[df[attribute] == value]
        weighted_entropy += (
            len(subset) / len(df)
        ) * entropy(subset[target])
    return total_entropy - weighted_entropy

\# Build the ID3 decision tree
def id3(df, attributes, target):
    \# If all examples belong to one class
    if len(df[target].unique()) == 1:
        return df[target].iloc[0]

    if not attributes:
        return df[target].mode()[0]

    best_attribute = max(
        attributes,
        key=lambda attr: information_gain(df, attr, target)
    )

    tree = {best_attribute: {}}
    remaining = [
        attr for attr in attributes if attr != best_attribute
    ]

    \# Create branches for each attribute value
    for value in df[best_attribute].unique():
        subset = df[df[best_attribute] == value]

        if subset.empty:
            tree[best_attribute][value] = df[target].mode()[0]
        else:
            tree[best_attribute][value] = id3(
                subset, remaining, target
            )

    return tree

data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain',
        'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain',
        'Sunny', 'Overcast', 'Overcast', 'Rain'],

    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool',
        'Cool', 'Cool', 'Mild', 'Cool', 'Mild',
        'Mild', 'Mild', 'Hot', 'Mild'],

    'Humidity': ['High', 'High', 'High', 'High', 'Normal',
        'Normal', 'Normal', 'High', 'Normal', 'Normal',
        'Normal', 'High', 'Normal', 'High'],

    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak',
        'Strong', 'Strong', 'Weak', 'Weak', 'Weak',
        'Strong', 'Strong', 'Weak', 'Strong'],

    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes',
        'No', 'Yes', 'No', 'Yes', 'Yes',
        'Yes', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)
attributes = ['Outlook', 'Temperature', 'Humidity', 'Wind']
target = 'Play'

tree = id3(df, attributes, target)
print("Decision Tree using ID3 Algorithm:")
print(tree)

#OUTPUT:
Decision Tree using ID3 Algorithm:
{'Outlook': {
    'Sunny': {'Humidity': {
        'High': 'No',
        'Normal': 'Yes'
    }},
    'Overcast': 'Yes',
    'Rain': {'Wind': {
        'Weak': 'Yes',
        'Strong': 'No'
    }}
}}
 

#PROGRAM 5:
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

\# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

\# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

\# Create and train KNN classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

\# Test model accuracy
y_pred = knn.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")

\# Take flower features from user
print("\nEnter flower measurements in cm:")
sl = float(input("Sepal length: "))
sw = float(input("Sepal width: "))
pl = float(input("Petal length: "))
pw = float(input("Petal width: "))

print(f"\nFeatures Provided:\nSepal Length = {sl}\nSepal Width = {sw}\nPetal Length = {pl}\nPetal Width = {pw}")

\# Predict flower species
features = [[sl, sw, pl, pw]]
prediction = knn.predict(features)

print("Predicted Flower:", iris.target_names[prediction[0]])

#OUTPUT:
Accuracy: 100.0 %

Enter flower measurements in cm:
Sepal length: 5.1
Sepal width: 3.5
Petal length: 1.4
Petal width: 0.2

Features Provided:
Sepal Length = 5.1
Sepal Width = 3.5
Petal Length = 1.4
Petal Width = 0.2

Predicted Flower: setosa
 

#PROGRAM 6:
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

\# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

\# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

\# Create and train Naive Bayes classifier
model = GaussianNB()
model.fit(X_train, y_train)

\# Test the model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")

\# Take input from user
print("\nEnter flower measurements in cm:")
sl = float(input("Sepal Length: "))
sw = float(input("Sepal Width: "))
pl = float(input("Petal Length: "))
pw = float(input("Petal Width: "))

\# Display input features
print(f"\nFeatures Provided:\nSepal Length = {sl}\nSepal Width = {sw}\nPetal Length = {pl}\nPetal Width = {pw}")

\# Predict flower species
features = [[sl, sw, pl, pw]]
prediction = model.predict(features)

print("\nPredicted Flower:", iris.target_names[prediction[0]])

#OUTPUT:
Accuracy: 96.66666666666667 %

Enter flower measurements in cm:
Sepal Length: 5.1
Sepal Width: 3.5
Petal Length: 1.4
Petal Width: 0.2

Features Provided
Sepal Length = 5.1
Sepal Width = 3.5
Petal Length = 1.4
Petal Width = 0.2

Predicted Flower: setosa
 

#PROGRAM 7:
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib.pyplot as plt

\# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

\# Standardize the features
X_scaled = StandardScaler().fit_transform(X)

\# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

\# Apply LDA
lda = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

\# Plot PCA and LDA results
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = ['red', 'green', 'blue']

\# PCA plot
for i, name in enumerate(iris.target_names):
    axes[0].scatter(
        X_pca[y == i, 0], X_pca[y == i, 1],
        color=colors[i], label=name
    )

axes[0].set_title("PCA on Iris Dataset")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].legend()

\# LDA plot
for i, name in enumerate(iris.target_names):
    axes[1].scatter(
        X_lda[y == i, 0], X_lda[y == i, 1],
        color=colors[i], label=name
    )

axes[1].set_title("LDA on Iris Dataset")
axes[1].set_xlabel("Linear Discriminant 1")
axes[1].set_ylabel("Linear Discriminant 2")
axes[1].legend()

plt.tight_layout()
plt.show()

\# Display explained variance for PCA
print("PCA Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Variance Preserved by PCA:")
print(round(sum(pca.explained_variance_ratio_) * 100, 2), "%")

print("\nLDA Output Shape:", X_lda.shape)
print("PCA Output Shape:", X_pca.shape)

#OUTPUT:
  

 
 
#PROGRAM 8:
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

\# Generate sample dataset
X, y = make_moons(n_samples=300, noise=0.08, random_state=42)

\# Apply DBSCAN clustering
dbscan = DBSCAN(eps=0.2, min_samples=5)
labels = dbscan.fit_predict(X)

\# Display clusters
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=40)
plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

\# Print cluster information
print("Cluster labels:", set(labels))
print("Number of clusters:", len(set(labels)) - (1 if -1 in labels else 0))
print("Number of noise points:", list(labels).count(-1))


#OUTPUT:
 
Cluster labels: {np.int64(0), np.int64(1)}
Number of clusters: 2
Number of noise points: 0
 

#PROGRAM 9:
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances

\# Generate sample data
X, y = make_blobs(
    n_samples=200,
    centers=3,
    random_state=42
)

\# K-Medoids algorithm
def kmedoids(X, k, max_iter=100):
    distances = pairwise_distances(X)

    \# Select initial medoids
    medoids = np.random.choice(len(X), k, replace=False)

    for _ in range(max_iter):
        \# Assign points to nearest medoid
        labels = np.argmin(distances[:, medoids], axis=1)
        new_medoids = medoids.copy()

        \# Find the best medoid in each cluster
        for cluster in range(k):
            points = np.where(labels == cluster)[0]

            if len(points) > 0:
                cost = distances[np.ix_(points, points)].sum(axis=1)
                new_medoids[cluster] = points[np.argmin(cost)]

        \# Stop if medoids do not change
        if np.array_equal(medoids, new_medoids):
            break

        medoids = new_medoids

    labels = np.argmin(distances[:, medoids], axis=1)
    return labels, X[medoids]

\# Run algorithm
np.random.seed(42)
labels, medoids = kmedoids(X, 3)

\# Plot clusters
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=40)
plt.scatter(
    medoids[:, 0], medoids[:, 1],
    color="red", marker="X", s=200, label="Medoids"
)

plt.title("K-Medoids Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()

print("Number of clusters:", len(set(labels)))
print("Medoids:\n", medoids)

#OUTPUT:
Number of clusters: 3
Medoids:
 [[-6.78263123 -6.28495257]
 [-6.59863532 -7.50280911]
 [-1.10640331 7.61243507]]
 
 
#PROGRAM 10:
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans

\# Load handwritten digits dataset
digits = load_digits()
X = digits.data
y = digits.target

\# Apply K-Means clustering
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
kmeans.fit(X)

\# Display some handwritten digits with their cluster labels
fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(f"Cluster: {kmeans.labels_[i]}")
    ax.axis('off')

plt.suptitle("K-Means Clustering on Handwritten Digits")
plt.tight_layout()
plt.show()

\# Print results
print("Number of clusters:", kmeans.n_clusters)
print("Cluster labels:", kmeans.labels_[:10])
print("Inertia:", kmeans.inertia_)

#OUTPUT:
Number of clusters: 10
Cluster labels: [1 3 3 6 9 8 5 4 3 8]
Inertia: 1165256.2995073511 

