import numpy as np
import matplotlib.pyplot as plt

# Create a random matrix
def create_matrix(size, condition_number):
    random_matrix = np.random.rand(size, size)
    u, _, v = np.linalg.svd(random_matrix)
    singular_values = np.linspace(1, condition_number, size)
    return u @ np.diag(singular_values) @ v

# Generate problem data
def generate_data(dimension, num_parts, condition_number):
    A = []
    b = []
    for _ in range(num_parts):
        A.append(create_matrix(dimension, condition_number))
        b.append(np.random.rand(dimension, 1))
    return A, b

# Generate a graph for this code
def test_graph(num_parts):
    graph = np.random.rand(num_parts, num_parts)
    graph = graph / graph.sum(axis=1, keepdims=True)  # Normalize rows
    return graph

# Optimizer
def optimizer(x_init, num_iterations, learning_rate, graph, A, b):
    x = x_init.copy()
    losses = []

    for _ in range(num_iterations):
        x_new = x.copy()
        for i in range(len(A)):
            gradient = A[i].T @ (A[i] @ x[i].reshape(-1, 1) - b[i])
            x_new[i] = x[i] - learning_rate * gradient.flatten() + learning_rate * (graph @ x - x)[i]
        x = x_new
        loss = sum(np.linalg.norm(A[i] @ x[i].reshape(-1, 1) - b[i]) ** 2 for i in range(len(A)))
        losses.append(loss)

    return x, losses

# Main function
if __name__ == '__main__':
    num_parts = 3   # Number of parts (nodes)
    dimension = 2   # Dimension of each part
    condition_number = 10  # Condition number for random matrix
    num_iterations = 100   # Number of iterations for optimization
    learning_rate = 0.01   # Learning rate for optimization

    A, b = generate_data(dimension, num_parts, condition_number)
    x_init = np.random.rand(num_parts, dimension)
    
    random_graph_structure = test_graph(num_parts)

    x_random, loss_random = optimizer(x_init, num_iterations, learning_rate, random_graph_structure, A, b)

    plt.plot(loss_random, label='Graph')
    plt.legend()
    plt.show()