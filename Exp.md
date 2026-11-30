SOURCE CODE 2 - Installing Keras, Tensorflow and Pytorch libraries and making use of them:
import numpy as np
import tensorflow as tf
import keras
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# 1. LOAD AND PREPROCESS MNIST DATASET

print("\nLoading MNIST Dataset...")

# Keras / TensorFlow dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 2. KERAS IMPLEMENTATION

print("\nTraining Keras Model...")

keras_model = keras.Sequential([
    keras.layers.Input(shape=(28, 28)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])
keras_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
keras_model.fit(
    x_train, y_train,
    epochs=3,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)
keras_loss, keras_accuracy = keras_model.evaluate(
    x_test, y_test, verbose=0
)
print("Keras Accuracy:", keras_accuracy * 100, "%")

# 3. TENSORFLOW IMPLEMENTATION

print("\nTraining TensorFlow Model...")

tf_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])
tf_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
tf_model.fit(
    x_train, y_train,
    epochs=3,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)
tf_loss, tf_accuracy = tf_model.evaluate(
    x_test, y_test, verbose=0
)
print("TensorFlow Accuracy:", tf_accuracy * 100, "%")

# 4. PYTORCH IMPLEMENTATION

print("\nTraining PyTorch Model...")

transform = transforms.ToTensor()
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)

torch_model = DigitModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    torch_model.parameters(),
    lr=0.001
)

# Training
for epoch in range(3):
    torch_model.train()
    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = torch_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"PyTorch Epoch {epoch+1}/3 completed")

# Evaluation
torch_model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = torch_model(images)
        predictions = torch.argmax(outputs, dim=1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()

torch_accuracy = correct / total
print("PyTorch Accuracy:", torch_accuracy * 100, "%")

# 5. COMPARE ALL THREE MODELS

print("\n========== FINAL COMPARISON ==========")

print(f"Keras Accuracy:      {keras_accuracy*100:.2f}%")
print(f"TensorFlow Accuracy: {tf_accuracy*100:.2f}%")
print(f"PyTorch Accuracy:    {torch_accuracy*100:.2f}%")

# 6. PREDICT A HANDWRITTEN DIGIT

sample = x_test[0]

# Keras prediction
keras_prediction = np.argmax(
    keras_model.predict(sample.reshape(1, 28, 28), verbose=0)
)

# TensorFlow prediction
tf_prediction = np.argmax(
    tf_model.predict(sample.reshape(1, 28, 28), verbose=0)
)

# PyTorch prediction
torch_input = torch.tensor(
    sample,
    dtype=torch.float32
).unsqueeze(0).unsqueeze(0).to(device)

torch_model.eval()

with torch.no_grad():
    torch_prediction = torch.argmax(
        torch_model(torch_input), dim=1
    ).item()

print("\n========== DIGIT PREDICTIONS ==========")
print("Actual Digit:     ", y_test[0])
print("Keras Prediction: ", keras_prediction)
print("TensorFlow Prediction:", tf_prediction)
print("PyTorch Prediction:", torch_prediction)
 
SOURCE CODE 3 - Implement Q-learning with pure Python to play a game
•	Environment set up and intro to openAI Gym
•	Write Q-learning algorithm and train agents to play game
•	Watch trained agent play game:
import gymnasium as gym
import random
import time

# 1. CREATE ENVIRONMENT
env = gym.make("FrozenLake-v1", is_slippery=True)
states = env.observation_space.n
actions = env.action_space.n
print("Number of States:", states)
print("Number of Actions:", actions)

# 2. INITIALIZE Q-TABLE
q_table = [[0.0 for _ in range(actions)] for _ in range(states)]
# Learning parameters
learning_rate = 0.8
discount_factor = 0.95
epsilon = 1.0
epsilon_decay = 0.9995
min_epsilon = 0.01
episodes = 30000
max_steps = 100

# 3. SELECT ACTION
def choose_action(state, epsilon):
    # Exploration
    if random.random() < epsilon:
        return env.action_space.sample()
    # Exploitation
    values = q_table[state]
    best_value = max(values)
    best_actions = [a for a in range(actions) if values[a] == best_value]
    return random.choice(best_actions)

# 4. Q-LEARNING TRAINING
print("\nTraining Q-Learning Agent...")
for episode in range(episodes):
    state, info = env.reset()
    for step in range(max_steps):
        action = choose_action(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        # Q-learning update
        if terminated or truncated:
            max_future = 0
        else:
            max_future = max(q_table[next_state])
        old_value = q_table[state][action]
        new_value = old_value + learning_rate * (reward + discount_factor * max_future - old_value)
        q_table[state][action] = new_value
        state = next_state
        if terminated or truncated:
            break
    # Reduce exploration over time
    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    if (episode + 1) % 5000 == 0:
        print("Episodes:", episode + 1, "Epsilon:", round(epsilon, 3))
env.close()

# 5. DISPLAY LEARNED Q-TABLE
print("\nLearned Q-Table:")
for row in q_table:
    print([round(value, 3) for value in row])

# 6. EVALUATE TRAINED AGENT
test_env = gym.make("FrozenLake-v1")
success = 0
test_episodes = 100
for episode in range(test_episodes):
    state, info = test_env.reset()
    for step in range(max_steps):
        action = choose_action(state, 0)
        state, reward, terminated, truncated, info = (test_env.step(action))
        if terminated or truncated:
            if reward == 1:
                success += 1
            break
print("\nEvaluation Results")
print("Successful Games:", success)
print("Total Games:", test_episodes)
print("Success Rate:", success / test_episodes * 100, "%")

test_env.close()

# 7. WATCH TRAINED AGENT PLAY
print("\nWatching Trained Agent...")
play_env = gym.make("FrozenLake-v1", render_mode="human")
for episode in range(5):
    state, info = play_env.reset()
    print("\nPlaying Episode:", episode + 1)
    for step in range(max_steps):

        # Choose the best learned action
        action = choose_action(state, 0)
        state, reward, terminated, truncated, info = (play_env.step(action))
        time.sleep(0.5)
        if terminated or truncated:
            if reward == 1:
                print("Agent reached the goal!")
            else:
                print("Agent fell into a hole!")
            break
play_env.close()
print("\nQ-Learning Project Completed!")
 
SOURCE CODE 4 - Implement deep Q-network with PyTorch:
import random
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Hyperparameters
GAMMA = 0.99
LEARNING_RATE = 0.001
BATCH_SIZE = 64
MEMORY_SIZE = 10000
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
TARGET_UPDATE = 10
EPISODES = 500

# Environment
env = gym.make("CartPole-v1")

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

# Deep Q-Network
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
    def forward(self, x):
        return self.network(x)

# Initialize networks
policy_net = DQN(state_size, action_size).to(device)
target_net = DQN(state_size, action_size).to(device)

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
loss_fn = nn.SmoothL1Loss()

# Experience replay memory
memory = deque(maxlen=MEMORY_SIZE)

# Choose action using epsilon-greedy policy
def select_action(state, epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()
    state = torch.FloatTensor(state).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = policy_net(state)
    return q_values.argmax().item()

# Store experience
def store_experience(state, action, reward, next_state, done):
    memory.append((state, action, reward, next_state, done))

# Train the DQN
def train():
    if len(memory) < BATCH_SIZE:
        return
    batch = random.sample(memory, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
    states = torch.FloatTensor(np.array(states)).to(device)
    actions = torch.LongTensor(actions).unsqueeze(1).to(device)
    rewards = torch.FloatTensor(rewards).to(device)
    next_states = torch.FloatTensor(np.array(next_states)).to(device)
    dones = torch.FloatTensor(dones).to(device)

    # Current Q-values
    current_q = policy_net(states).gather(1, actions).squeeze(1)

    # Target Q-values
    with torch.no_grad():
        next_q = target_net(next_states).max(1)[0]
        target_q = rewards + GAMMA * next_q * (1 - dones)

    # Calculate loss
    loss = loss_fn(current_q, target_q)

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10)
    optimizer.step()

# Training loop
epsilon = EPSILON
rewards_history = []

for episode in range(EPISODES):
    state, _ = env.reset()
    total_reward = 0
    while True:
        # Select action
        action = select_action(state, epsilon)

        # Perform action
        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        # Store experience
        store_experience(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        # Train network
        train()

        state = next_state
        total_reward += reward

        if done:
            break

    # Decay exploration rate
    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

    # Update target network
    if (episode + 1) % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    rewards_history.append(total_reward)

    if (episode + 1) % 10 == 0:
        avg_reward = np.mean(rewards_history[-10:])

        print(
            f"Episode: {episode + 1:3d}, "
            f"Reward: {total_reward:5.0f}, "
            f"Average Reward: {avg_reward:.2f}, "
            f"Epsilon: {epsilon:.3f}"
        )

# Plot training rewards
plt.figure(figsize=(10, 5))
plt.plot(rewards_history, label="Episode Reward")
plt.plot(
    np.convolve(
        rewards_history,
        np.ones(20) / 20,
        mode="valid"
    ),
    label="Moving Average (20)"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("DQN Training Performance")
plt.legend()
plt.grid()
plt.show()

# Save trained model
torch.save(policy_net.state_dict(), "dqn_cartpole.pth")
print("Model saved successfully!")
env.close()
 
SOURCE CODE 5 - Python implementation of iterative policy evaluation and update:
import numpy as np

# Gridworld configuration
ROWS = 4
COLS = 4
GAMMA = 1.0
THETA = 1e-4

# Actions: Up, Down, Left, Right
actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

action_names = ['↑', '↓', '←', '→']

# Initialize policy with equal probabilities
policy = np.ones((ROWS, COLS, 4)) / 4

# Initialize state values
V = np.zeros((ROWS, COLS))

# Terminal states
terminal_states = [(0, 0), (3, 3)]

# Take action and get next state
def step(state, action):

    if state in terminal_states:
        return state, 0

    dr, dc = actions[action]

    nr = state[0] + dr
    nc = state[1] + dc

    # Prevent moving outside grid
    if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS:
        return state, -1

    return (nr, nc), -1

# -----------------------------
# Iterative Policy Evaluation
# -----------------------------
def policy_evaluation(policy, V):

    while True:

        delta = 0

        for r in range(ROWS):
            for c in range(COLS):
                state = (r, c)
                if state in terminal_states:
                    continue
                old_value = V[r, c]
                new_value = 0
                for action in range(4):
                    next_state, reward = step(state, action)
                    nr, nc = next_state
                    new_value += policy[r, c, action] * (
                        reward + GAMMA * V[nr, nc]
                    )
                V[r, c] = new_value
                delta = max(delta, abs(old_value - new_value))

        if delta < THETA:
            break

    return V

# -----------------------------
# Policy Improvement / Update
# -----------------------------
def policy_improvement(V):

    new_policy = np.zeros((ROWS, COLS, 4))

    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)

            if state in terminal_states:
                continue
            action_values = []

            for action in range(4):
                next_state, reward = step(state, action)
                nr, nc = next_state
                value = reward + GAMMA * V[nr, nc]

                action_values.append(value)

            best_actions = np.flatnonzero(
                np.isclose(action_values, np.max(action_values))
            )

            for action in best_actions:
                new_policy[r, c, action] = 1 / len(best_actions)

    return new_policy

# -----------------------------
# Policy Iteration
# -----------------------------
iteration = 0

while True:

    iteration += 1

    # Evaluate current policy
    V = policy_evaluation(policy, V)

    # Improve policy
    new_policy = policy_improvement(V)

    print(f"\nIteration {iteration}")
    print("Value Function:")
    print(np.round(V, 2))

    if np.allclose(policy, new_policy):
        break

    policy = new_policy

# Display final policy
print("\nOptimal Policy:")

for r in range(ROWS):
    for c in range(COLS):

        if (r, c) in terminal_states:
            print(" T ", end=" ")
        else:
            best_action = np.argmax(policy[r, c])
            print(f" {action_names[best_action]} ", end=" ")

    print()

print("\nPolicy Iteration Completed!")
 
SOURCE CODE 6 - Write a program to implement Chatbot using bi-directional LSTMs:
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Bidirectional, LSTM,
    Dense, RepeatVector, TimeDistributed
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Training Dataset
# -----------------------------

questions = [
    "hello",
    "hi",
    "how are you",
    "what is your name",
    "what can you do",
    "bye",
    "good morning",
    "thank you",
    "who created you",
    "what is ai"
]

answers = [
    "hello how can i help you",
    "hi nice to meet you",
    "i am fine thank you",
    "i am an ai chatbot",
    "i can answer your questions",
    "goodbye have a nice day",
    "good morning how are you",
    "you are welcome",
    "i was created using python",
    "ai means artificial intelligence"
]

# -----------------------------
# Tokenization
# -----------------------------

tokenizer = Tokenizer(filters='')
tokenizer.fit_on_texts(questions + answers)

vocab_size = len(tokenizer.word_index) + 1

input_sequences = tokenizer.texts_to_sequences(questions)
output_sequences = tokenizer.texts_to_sequences(answers)

max_input_len = max(len(seq) for seq in input_sequences)
max_output_len = max(len(seq) for seq in output_sequences)

X = pad_sequences(
    input_sequences,
    maxlen=max_input_len,
    padding='post'
)

Y = pad_sequences(
    output_sequences,
    maxlen=max_output_len,
    padding='post'
)

# -----------------------------
# Build Bi-LSTM Chatbot
# -----------------------------

embedding_dim = 64
lstm_units = 64

# Encoder
encoder_input = Input(shape=(max_input_len,))

encoder_embedding = Embedding(
    vocab_size,
    embedding_dim,
    mask_zero=True
)(encoder_input)

encoder_output = Bidirectional(
    LSTM(lstm_units)
)(encoder_embedding)

# Decoder input
decoder_input = RepeatVector(max_output_len)(encoder_output)

decoder_output = LSTM(
    lstm_units * 2,
    return_sequences=True
)(decoder_input)

# Output layer
output = TimeDistributed(
    Dense(vocab_size, activation='softmax')
)(decoder_output)

# Model
model = Model(encoder_input, output)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# Prepare target data
# -----------------------------

Y = np.expand_dims(Y, axis=-1)

# -----------------------------
# Train Model
# -----------------------------

model.fit(
    X,
    Y,
    epochs=300,
    batch_size=2,
    verbose=1
)

# -----------------------------
# Chatbot Response Function
# -----------------------------

def chatbot_response(text):

    sequence = tokenizer.texts_to_sequences([text.lower()])

    padded = pad_sequences(
        sequence,
        maxlen=max_input_len,
        padding='post'
    )

    prediction = model.predict(padded, verbose=0)

    predicted_ids = np.argmax(prediction[0], axis=1)

    words = []

    for idx in predicted_ids:

        if idx == 0:
            continue

        word = tokenizer.index_word.get(idx)

        if word:
            words.append(word)

    return " ".join(words)


# -----------------------------
# Chat Interface
# -----------------------------

print("\nBi-LSTM Chatbot is Ready!")
print("Type 'exit' to stop chatting.\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == 'exit':
        print("Bot: Goodbye!")
        break

    response = chatbot_response(user_input)

    print("Bot:", response)
 
SOURCE CODE 7 - Create a program for Image classification on MNIST dataset (CNN model with fully connected layer):
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape images for CNN (28x28x1)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Build CNN model
model = models.Sequential([

    # Input layer
    layers.Input(shape=(28, 28, 1)),

    # Convolutional layer
    layers.Conv2D(32, (3, 3), activation='relu'),

    # Max pooling layer
    layers.MaxPooling2D((2, 2)),

    # Second convolutional layer
    layers.Conv2D(64, (3, 3), activation='relu'),

    # Second max pooling layer
    layers.MaxPooling2D((2, 2)),

    # Flatten layer
    layers.Flatten(),

    # Fully connected layer
    layers.Dense(128, activation='relu'),

    # Output layer (10 classes)
    layers.Dense(10, activation='softmax')
])

# Display model architecture
model.summary()

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

# Evaluate model
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

print("\nTest Accuracy:", round(test_acc * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))

# Plot training accuracy and loss
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# Predict sample images
predictions = model.predict(x_test[:10])

predicted_labels = np.argmax(predictions, axis=1)

# Display predictions
plt.figure(figsize=(12, 4))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(x_test[i].squeeze(), cmap='gray')

    plt.title(
        f"Predicted: {predicted_labels[i]}\nActual: {y_test[i]}"
    )

    plt.axis('off')

plt.tight_layout()
plt.show()
 
SOURCE CODE 8 - Write a program to Train a sentiment analysis model on IMDB dataset, use RNN layers with LSTM/GRU:
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# 1. Load IMDB dataset
vocab_size = 10000
max_length = 200

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=vocab_size
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 2. Pad sequences to make all reviews equal length
X_train = pad_sequences(
    X_train, maxlen=max_length, padding='post', truncating='post'
)

X_test = pad_sequences(
    X_test, maxlen=max_length, padding='post', truncating='post'
)

# 3. Build LSTM model
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=128,
              input_length=max_length),

    LSTM(64),

    Dropout(0.5),

    Dense(32, activation='relu'),

    Dense(1, activation='sigmoid')
])

# 4. Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# 5. Train the model
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# 6. Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# 7. Plot training and validation accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# 8. Plot training and validation loss
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 9. Test with a sample review
word_index = imdb.get_word_index()

def preprocess_review(review):
    words = review.lower().split()

    encoded_review = [
        word_index.get(word, 2) + 3
        for word in words
    ]

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=max_length,
        padding='post',
        truncating='post'
    )

    return padded_review

sample_review = "This movie was fantastic and I really enjoyed it"

prediction = model.predict(preprocess_review(sample_review))

if prediction[0][0] >= 0.5:
    print("\nSentiment: Positive")
else:
    print("\nSentiment: Negative")
 
SOURCE CODE 9 - Apply the Deep learning models in the field of Natural Language Processing:
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# Sample dataset
sentences = [
    "I love this movie",
    "This movie is fantastic",
    "The film was amazing",
    "I enjoyed the movie",
    "This is a wonderful experience",
    "The product is excellent",
    "I really like this",
    "The movie was boring",
    "I hate this movie",
    "This film is terrible",
    "The experience was bad",
    "I disliked the product",
    "This is very disappointing",
    "The movie was horrible",
    "I will never watch it again",
    "The product is useless"
]

# Labels: 1 = Positive, 0 = Negative
labels = np.array([
    1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0
])

# Tokenization
tokenizer = Tokenizer(num_words=500, oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)

# Padding
max_length = 10
X = pad_sequences(
    sequences,
    maxlen=max_length,
    padding='post'
)

# Build LSTM model
model = Sequential([
    Embedding(input_dim=500, output_dim=32),
    LSTM(32),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# Train model
history = model.fit(
    X,
    labels,
    epochs=50,
    batch_size=4,
    verbose=1
)

# Test with new sentences
test_sentences = [
    "I really love this amazing movie",
    "This movie is very bad",
    "The product is excellent",
    "I hate this terrible experience"
]

# Convert test sentences into sequences
test_sequences = tokenizer.texts_to_sequences(test_sentences)

test_padded = pad_sequences(
    test_sequences,
    maxlen=max_length,
    padding='post'
)

# Predict sentiment
predictions = model.predict(test_padded)

print("\nSentiment Analysis Results:")

for sentence, prediction in zip(test_sentences, predictions):
    sentiment = "Positive" if prediction[0] >= 0.5 else "Negative"

    print("\nSentence:", sentence)
    print("Predicted Sentiment:", sentiment)
    print("Confidence:", round(float(prediction[0]) * 100, 2), "%")

# Plot training accuracy
plt.plot(history.history['accuracy'])
plt.title('LSTM Model Training Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()

# Plot training loss
plt.plot(history.history['loss'])
plt.title('LSTM Model Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()
 
SOURCE CODE 10 - Applying the Convolution Neural Network on computer vision problems:
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# Sample dataset
sentences = [
    "I love this movie",
    "This movie is fantastic",
    "The film was amazing",
    "I enjoyed the movie",
    "This is a wonderful experience",
    "The product is excellent",
    "I really like this",
    "The movie was boring",
    "I hate this movie",
    "This film is terrible",
    "The experience was bad",
    "I disliked the product",
    "This is very disappointing",
    "The movie was horrible",
    "I will never watch it again",
    "The product is useless"
]

# Labels: 1 = Positive, 0 = Negative
labels = np.array([
    1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0
])

# Tokenization
tokenizer = Tokenizer(num_words=500, oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)

# Padding
max_length = 10
X = pad_sequences(
    sequences,
    maxlen=max_length,
    padding='post'
)

# Build LSTM model
model = Sequential([
    Embedding(input_dim=500, output_dim=32),
    LSTM(32),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# Train model
history = model.fit(
    X,
    labels,
    epochs=50,
    batch_size=4,
    verbose=1
)

# Test with new sentences
test_sentences = [
    "I really love this amazing movie",
    "This movie is very bad",
    "The product is excellent",
    "I hate this terrible experience"
]

# Convert test sentences into sequences
test_sequences = tokenizer.texts_to_sequences(test_sentences)

test_padded = pad_sequences(
    test_sequences,
    maxlen=max_length,
    padding='post'
)

# Predict sentiment
predictions = model.predict(test_padded)

print("\nSentiment Analysis Results:")

for sentence, prediction in zip(test_sentences, predictions):
    sentiment = "Positive" if prediction[0] >= 0.5 else "Negative"

    print("\nSentence:", sentence)
    print("Predicted Sentiment:", sentiment)
    print("Confidence:", round(float(prediction[0]) * 100, 2), "%")

# Plot training accuracy
plt.plot(history.history['accuracy'])
plt.title('LSTM Model Training Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()

# Plot training loss
plt.plot(history.history['loss'])
plt.title('LSTM Model Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()
