# import tensorflow as tf
# from tensorflow.keras import layers

# # bangun deep Q-learning (DQN)
# model = tf.keras.Sequential([
#     tf.keras.Input(shape=(4,)),
#     layers.Dense(24, activation='relu'),
#     layers.Dense(24, activation='relu'),
#     layers.Dense(2, activation='linear') # Output: Q-values untuk 2 actions
# ])

# # loss function (Huber loss) dan optimizer
# model.compile(optimizer='adam', loss=tf.keras.losses.Huber())

# print("Model berhasil dibuat!")

import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import gymnasium as gym  # Ganti 'gym' dengan 'gymnasium'
from collections import deque
import random

# 1. Buat environment
env = gym.make('CartPole-v1')

# 2. Buat model DQN
def create_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        layers.Dense(24, activation='relu'),
        layers.Dense(24, activation='relu'),
        layers.Dense(2, activation='linear')
    ])
    model.compile(optimizer='adam', loss=tf.keras.losses.Huber())
    return model

model = create_model()
target_model = create_model()

# 3. Hyperparameters
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 32
memory = deque(maxlen=2000)

# 4. Fungsi untuk pilih action
def get_action(state, epsilon):
    if np.random.rand() <= epsilon:
        return env.action_space.sample()
    q_values = model.predict(state, verbose=0)
    return np.argmax(q_values[0])

# 5. Training loop
episodes = 100
for episode in range(episodes):
    state, info = env.reset()  # ⚠️ PERBAIKAN: Gymnasium return tuple (state, info)
    state = np.reshape(state, [1, 4])
    total_reward = 0
    
    for time_step in range(500):
        action = get_action(state, epsilon)
        
        # ⚠️ PERBAIKAN: Gymnasium return 5 values (bukan 4)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated  # Gabungkan kedua kondisi done
        
        next_state = np.reshape(next_state, [1, 4])
        memory.append((state, action, reward, next_state, done))
        
        state = next_state
        total_reward += reward
        
        # Training dari replay buffer
        if len(memory) > batch_size:
            minibatch = random.sample(memory, batch_size)
            
            states = np.array([m[0][0] for m in minibatch])
            actions = np.array([m[1] for m in minibatch])
            rewards = np.array([m[2] for m in minibatch])
            next_states = np.array([m[3][0] for m in minibatch])
            dones = np.array([m[4] for m in minibatch])
            
            targets = model.predict(states, verbose=0)
            next_q_values = target_model.predict(next_states, verbose=0)
            
            for i in range(batch_size):
                if dones[i]:
                    targets[i][actions[i]] = rewards[i]
                else:
                    targets[i][actions[i]] = rewards[i] + gamma * np.max(next_q_values[i])
            
            model.fit(states, targets, epochs=1, verbose=0)
        
        if done:
            break
    
    # Update target network
    if episode % 10 == 0:
        target_model.set_weights(model.get_weights())
    
    # Decay epsilon
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
    
    print(f"Episode {episode+1}/{episodes} - Reward: {total_reward:.0f} - Epsilon: {epsilon:.3f}")

print("\n✅ Training selesai! Testing agent...")

# 6. Test agent
env_test = gym.make('CartPole-v1', render_mode='human')  # Render visual
state, info = env_test.reset()
state = np.reshape(state, [1, 4])
total_reward = 0

for _ in range(500):
    q_values = model.predict(state, verbose=0)
    action = np.argmax(q_values[0])
    next_state, reward, terminated, truncated, info = env_test.step(action)
    done = terminated or truncated
    
    state = np.reshape(next_state, [1, 4])
    total_reward += reward
    
    if done:
        break

print(f"🎯 Test Reward: {total_reward}")
env_test.close()
env.close()