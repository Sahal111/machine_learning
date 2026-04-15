import numpy as np

# Definisi environment (maze 3x3)
# 0 =jalan, 1 = tembok, 2 = goal

maze = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 2]
])

# Inialisasi Q-table (states x actions)
q_table = np.zeros((9, 4)) #9 states (3x3), 4 actions (up, down, left, right)

# Hyperparameters
alpha = 0.1 # Learning rate
gamma = 0.9 # Discount factor
epsilon = 0.1 # Exploration rate

def take_action(state, action, maze):
    # Konversi state (0–8) ke posisi (row, col)
    row, col = divmod(state, 3)

    # Aksi: 0=up, 1=down, 2=left, 3=right
    if action == 0:  # up
        row -= 1
    elif action == 1:  # down
        row += 1
    elif action == 2:  # left
        col -= 1
    elif action == 3:  # right
        col += 1

    # Cek keluar batas
    if row < 0 or row >= 3 or col < 0 or col >= 3:
        return state, -1, False  # tetap di tempat, penalti

    # Cek tembok
    if maze[row, col] == 1:
        return state, -1, False  # nabrak tembok

    # Cek goal
    if maze[row, col] == 2:
        next_state = row * 3 + col
        return next_state, 10, True  # reward besar, selesai

    # Jalan biasa
    next_state = row * 3 + col
    return next_state, -0.1, False

# Training loop
for episode in range(1000):
    state = 0 # Start at (0, 0)
    done = False
    
    while not done:
        # Epsilon-greedy action selection
        if np.random.uniform(0, 1) < epsilon:
            action =np.random.randint(0, 4)
        else:
            action =np.argmax(q_table[state])
            
        # Execute action
        next_state, reward, done = take_action(state, action, maze)
        
        # Update Q-table
        q_table[state, action] += alpha * (reward + gamma * np.max(q_table[
            next_state]) - q_table[state, action])
        state = next_state
        
        
print("Q-Table hasil training:")
print(q_table)