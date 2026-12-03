EXPERIMENT 1: BASIC IMAGE OPERATIONS

AIM:
To load and display an image, convert it between colour spaces (RGB to Grayscale, HSV, LAB), and perform resizing, cropping, rotation and basic thresholding using OpenCV.

PROGRAM:
# Importing the libraries
import numpy as np
import pandas as pd

# NumPy operations
arrInp = []
n = int(input("Enter the number of elements you wish to enter: "))
for i in range(n):
    arrInp.append(int(input(f"Enter element {i+1}: ")))

arr = np.array(arrInp)

print("NumPy Array:", arr)
print("Sum:", np.sum(arr))
print("Mean:", np.mean(arr))
print("Maximum:", np.max(arr))

# Pandas operations
data = {
    'Name': ['Amit', 'Riya', 'Rahul'],
    'Marks': [85, 90, 78]
}

df = pd.DataFrame(data)

print("\nPandas DataFrame:")
print(df)

print("\nStatistical Summary:")
print(df.describe())

OUTPUT:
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








EXPERIMENT 2: DISTANCE AND SIMILARITY MEASURES

AIM:
To implement Euclidean distance, Manhattan distance, Cosine similarity and Pearson correlation from scratch using NumPy, and compare them.

PROGRAM:
import numpy as np

def euclidean(x, y):
    return np.sqrt(np.sum((x - y) ** 2))

def manhattan(x, y):
    return np.sum(np.abs(x - y))

def cosine_similarity(x, y):
    return np.dot(x, y) / (np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2)))

def pearson(x, y):
    xm, ym = x - x.mean(), y - y.mean()
    return np.sum(xm * ym) / (np.sqrt(np.sum(xm ** 2)) * np.sqrt(np.sum(ym ** 2)))

x = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
y = np.array([1.0, 3.0, 2.0, 7.0, 9.0])
z = 2 * x   # scaled copy of x

print('--- x vs y ---')
print('Euclidean 	:', euclidean(x, y), '| numpy:', np.linalg.norm(x - y))
print('Manhattan:', manhattan(x, y), '| numpy:', np.linalg.norm(x - y, 1))
print('Cosine    	:', cosine_similarity(x, y))
print('Pearson   	:', pearson(x, y), '| numpy:', np.corrcoef(x, y)[0, 1])

print('--- x vs z (z = 2x) ---')
print('Euclidean 	:', euclidean(x, z))
print('Manhattan:', manhattan(x, z))
print('Cosine    	:', cosine_similarity(x, z))
print('Pearson   	:', pearson(x, z))

OUTPUT:
--- x vs y ---
Euclidean 	: 4.47213595499958 | numpy: 4.47213595499958
Manhattan 	: 8.0 | numpy: 8.0
Cosine    	: 0.9663531361973137
Pearson   	: 0.9205746178983234 | numpy: 0.9205746178983233
--- x vs z (z = 2x) ---
Euclidean 	: 14.832396974191326
Manhattan 	: 30.0
Cosine    	: 1.0
Pearson   	: 0.9999999999999998








EXPERIMENT 3: IMAGE ENHANCEMENT AND FILTERING

AIM:
To apply the mean, Gaussian and median filters (including salt-and-pepper noise removal) and the Sobel and Laplacian edge detectors.

PROGRAM:
import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('blossoms.jpg', cv2.IMREAD_GRAYSCALE)

# add salt-and-pepper noise (5% of pixels)
noisy = gray.copy()
rng = np.random.default_rng(0)
mask = rng.random(gray.shape)
noisy[mask < 0.025] = 0
noisy[mask > 0.975] = 255

mean_f = cv2.blur(noisy, (5, 5))
gauss_f = cv2.GaussianBlur(noisy, (5, 5), 1)
median_f = cv2.medianBlur(noisy, 5)

sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.convertScaleAbs(np.sqrt(sobelx ** 2 + sobely ** 2))
laplacian = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))

def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

for name, im in [('Noisy', noisy), ('Mean', mean_f),
                 ('Gaussian', gauss_f), ('Median', median_f)]:
    print(f'PSNR {name:9s}: {psnr(gray, im):.2f} dB')

images = [gray, noisy, mean_f, gauss_f, median_f, sobel, laplacian]
titles = ['Original', 'Salt & Pepper', 'Mean 5x5', 'Gaussian 5x5',
          'Median 5x5', 'Sobel', 'Laplacian']
plt.figure(figsize=(14, 7))
for i, (im, t) in enumerate(zip(images, titles), 1):
    plt.subplot(2, 4, i)
    plt.imshow(im, cmap='gray')
    plt.title(t)
    plt.axis('off')
plt.tight_layout()
plt.show()

OUTPUT:
PSNR Noisy    	: 17.63 dB
PSNR Mean     	: 24.56 dB
PSNR Gaussian 	: 25.52 dB
PSNR Median   	: 27.73 dB





EXPERIMENT 4: HISTOGRAM PROCESSING

AIM:
To compute the intensity histogram of an image and apply histogram equalization to improve a low-contrast image.
 
PROGRAM:
import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('blossoms.jpg', cv2.IMREAD_GRAYSCALE)

# make a low-contrast version (squeeze intensities into 80..160)
low = (gray.astype(np.float32) * (80 / 255) + 80).astype(np.uint8)

hist = cv2.calcHist([low], [0], None, [256], [0, 256]).ravel()

# manual equalization
cdf = hist.cumsum()
cdf_min = cdf[cdf > 0].min()
N = low.size
lut = np.round((cdf - cdf_min) / (N - cdf_min) * 255).clip(0, 255).astype(np.uint8)
manual_eq = lut[low]

# built-in equalization
builtin_eq = cv2.equalizeHist(low)

print('Max difference manual vs built-in:',
      int(np.abs(manual_eq.astype(int) - builtin_eq.astype(int)).max()))

fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for col, (im, t) in enumerate([(low, 'Low contrast'),
                               (manual_eq, 'Equalized (manual)'),
                               (builtin_eq, 'Equalized (OpenCV)')]):
    ax[0, col].imshow(im, cmap='gray', vmin=0, vmax=255)
    ax[0, col].set_title(t)
    ax[0, col].axis('off')
    ax[1, col].hist(im.ravel(), bins=256, range=(0, 256), color='gray')
    ax[1, col].set_title('Histogram')
plt.tight_layout()
plt.show()
 
OUTPUT:
Max difference manual vs built-in: 0





EXPERIMENT 5: MORPHOLOGICAL OPERATIONS

AIM:
To implement dilation, erosion, opening and closing on binary and grayscale images.

PROGRAM:
import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('blossoms.jpg', cv2.IMREAD_GRAYSCALE)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# add small noise: white specks and black holes
rng = np.random.default_rng(1)
noisy = binary.copy()
r = rng.random(binary.shape)
noisy[r < 0.01] = 255
noisy[r > 0.99] = 0

se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

def morph_all(img):
    return [img,
            cv2.erode(img, se),
            cv2.dilate(img, se),
            cv2.morphologyEx(img, cv2.MORPH_OPEN, se),
            cv2.morphologyEx(img, cv2.MORPH_CLOSE, se)]

titles = ['Input', 'Erosion', 'Dilation', 'Opening', 'Closing']
rows = [('Binary', morph_all(noisy)), ('Grayscale', morph_all(gray))]

plt.figure(figsize=(15, 6))
for r_i, (name, imgs) in enumerate(rows):
    for c_i, (im, t) in enumerate(zip(imgs, titles)):
        plt.subplot(2, 5, r_i * 5 + c_i + 1)
        plt.imshow(im, cmap='gray')
        plt.title(f'{name}: {t}')
        plt.axis('off')
plt.tight_layout()
plt.show()






EXPERIMENT 6: IMAGE SEGMENTATION & CONTOUR DETECTION

AIM:
To segment an image using Otsu's thresholding and K-means clustering, and to detect contours using Canny edge detection.

PROGRAM:
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('blossoms.jpg')
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Otsu thresholding
t, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print('Otsu threshold =', t)

# 2. K-means segmentation (K = 4)
pixels = rgb.reshape(-1, 3).astype(np.float32)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
_, labels, centers = cv2.kmeans(pixels, 4, None, criteria, 5,
                                cv2.KMEANS_PP_CENTERS)
segmented = centers.astype(np.uint8)[labels.flatten()].reshape(rgb.shape)

# 3. Canny edges and contours
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
edges = cv2.Canny(blur, 100, 200)
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
contour_img = rgb.copy()
cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
print('Number of contours found:', len(contours))

images = [rgb, otsu, segmented, edges, contour_img]
titles = ['Original', 'Otsu', 'K-means (K=4)', 'Canny edges', 'Contours']
plt.figure(figsize=(15, 4))
for i, (im, t) in enumerate(zip(images, titles), 1):
    plt.subplot(1, 5, i)
    plt.imshow(im, cmap='gray' if im.ndim == 2 else None)
    plt.title(t)
    plt.axis('off')
plt.tight_layout()
plt.show()
	
OUTPUT:
Otsu threshold = 110.0
Number of contours found: 132






EXPERIMENT 7: FEATURE EXTRACTION (HOG & SIFT)

AIM:
To extract HOG and SIFT features from an image and visualise them.

PROGRAM:
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

gray = cv2.imread('blossoms.jpg', cv2.IMREAD_GRAYSCALE)
gray = cv2.resize(gray, (256, 256))

# ---- HOG ----
features, hog_img = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
hog_img = exposure.rescale_intensity(hog_img, in_range=(0, 10))
print('HOG feature vector length:', features.shape[0])

# ---- SIFT ----
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)
print('SIFT keypoints detected :', len(keypoints))
print('SIFT descriptor shape   :', descriptors.shape)

kp_img = cv2.drawKeypoints(gray, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

plt.figure(figsize=(14, 5))
plt.subplot(1, 3, 1); plt.imshow(gray, cmap='gray'); plt.title('Input'); plt.axis('off')
plt.subplot(1, 3, 2); plt.imshow(hog_img, cmap='gray'); plt.title('HOG'); plt.axis('off')
plt.subplot(1, 3, 3); plt.imshow(kp_img, cmap='gray'); plt.title('SIFT keypoints'); plt.axis('off')
plt.tight_layout()
plt.show()
 
OUTPUT:
HOG feature vector length	: 8100
SIFT keypoints detected		: 506
SIFT descriptor shape		: (506, 128)






EXPERIMENT 8: CLASSICAL PATTERN CLASSIFICATION (KNN AND SVM)

AIM:
To classify the Iris dataset using K-Nearest Neighbors (KNN) and Support Vector Machines (SVM) and evaluate their performance.

 
PROGRAM:
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

gray = cv2.imread('blossoms.jpg', cv2.IMREAD_GRAYSCALE)
gray = cv2.resize(gray, (256, 256))

# ---- HOG ----
features, hog_img = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
hog_img = exposure.rescale_intensity(hog_img, in_range=(0, 10))
print('HOG feature vector length:', features.shape[0])

# ---- SIFT ----
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)
print('SIFT keypoints detected :', len(keypoints))
print('SIFT descriptor shape   :', descriptors.shape)

kp_img = cv2.drawKeypoints(gray, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

plt.figure(figsize=(14, 5))
plt.subplot(1, 3, 1); plt.imshow(gray, cmap='gray'); plt.title('Input'); plt.axis('off')
plt.subplot(1, 3, 2); plt.imshow(hog_img, cmap='gray'); plt.title('HOG'); plt.axis('off')
plt.subplot(1, 3, 3); plt.imshow(kp_img, cmap='gray'); plt.title('SIFT keypoints'); plt.axis('off')
plt.tight_layout()
plt.show()
 
OUTPUT:
Best K = 9 | accuracy = 0.9555555555555556

===== KNN =====
Accuracy: 0.9555555555555556
Confusion matrix:
[[15  	0  	0]
[  0 	15  	0]
[  0  	2 	13]]
              		Precision	recall	f1-score		support
setosa      	1.00      		1.00      	1.00        	15
versicolor       	0.88      		1.00     	0.94        	15
virginica       	1.00      		0.87      	0.93        	15

accuracy                           			0.96        	45
macro avg       	0.96      		0.96      	0.96        	45
weighted avg       	0.96      		0.96      	0.96        	45


===== SVM =====
Accuracy: 0.9333333333333333
Confusion matrix:
[[15  	0  	0]
 [  0 	14  	1]
 [  0  	2 	13]]
              		precision    	recall  	f1-score   	support

setosa       	1.00      		1.00      	1.00        	15
versicolor       	0.88      		0.93      	0.90        	15
virginica       	0.93      		0.87      	0.90        	15

accuracy                           			0.93        	45
macro avg       	0.93      		0.93      	0.93        	45
weighted avg       	0.93      		0.93      	0.93        	45






EXPERIMENT 9: GRADIENT DESCENT AND OPTIMIZATION

AIM:
To implement gradient descent for linear regression and logistic regression from scratch.

PROGRAM:
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

gray = cv2.imread('blossoms.jpg', cv2.IMREAD_GRAYSCALE)
gray = cv2.resize(gray, (256, 256))

# ---- HOG ----
features, hog_img = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
hog_img = exposure.rescale_intensity(hog_img, in_range=(0, 10))
print('HOG feature vector length:', features.shape[0])

# ---- SIFT ----
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)
print('SIFT keypoints detected :', len(keypoints))
print('SIFT descriptor shape   :', descriptors.shape)

kp_img = cv2.drawKeypoints(gray, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

plt.figure(figsize=(14, 5))
plt.subplot(1, 3, 1); plt.imshow(gray, cmap='gray'); plt.title('Input'); plt.axis('off')
plt.subplot(1, 3, 2); plt.imshow(hog_img, cmap='gray'); plt.title('HOG'); plt.axis('off')
plt.subplot(1, 3, 3); plt.imshow(kp_img, cmap='gray'); plt.title('SIFT keypoints'); plt.axis('off')
plt.tight_layout()
plt.show()
 
OUTPUT:
Linear regression: intercept = 4.940, slope = 2.980
Logistic regression accuracy: 100.00%






EXPERIMENT 10: CNN IMAGE CLASSIFICATION ON MNIST

AIM:
To build a basic Convulational Neural Network using TensorFlow/Keras to classify handwritten digits from the MNIST dataset.

PROGRAM:
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = (x_train / 255.0).astype('float32')[..., np.newaxis]
x_test = (x_test / 255.0).astype('float32')[..., np.newaxis]

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])
model.summary()

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=5, batch_size=128,
                    validation_split=0.1)

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print('Test accuracy: %.4f' % test_acc)

# accuracy curves
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='validation')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.title('Accuracy')
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.title('Loss')
plt.tight_layout(); plt.show()

# sample predictions
pred = model.predict(x_test[:10]).argmax(axis=1)
plt.figure(figsize=(12, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap='gray')
    plt.title(f'P:{pred[i]} T:{y_test[i]}')
    plt.axis('off')
plt.show()
	
OUTPUT:
Model: "sequential"

Total params: 34,826 (136.04 KB)
Trainable params: 34,826 (136.04 KB)
Non-trainable params: 0 (0.00 B)

