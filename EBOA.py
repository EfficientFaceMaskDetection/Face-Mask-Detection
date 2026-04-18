import numpy as np
import time

# Define the EBOA algorithm
def EBOA(candidates, fitness_function, lb, ub, num_iterations):

    # Parameters for EBOA
    num_candidates, dim = candidates.shape[0], candidates.shape[1]

    best_candidate = candidates[0]  # Initialize the best candidate
    best_fitness = fitness_function(best_candidate)
    Convergence = np.zeros((num_iterations, 1))
    ct = time.time()
    for iteration in range(num_iterations):
        # Evaluate fitness for each candidate
        fitness_values = np.array([fitness_function(candidate) for candidate in candidates])

        # Update the best candidate and best fitness
        if np.min(fitness_values) < best_fitness:
            best_fitness = np.min(fitness_values)
            best_candidate = candidates[np.argmin(fitness_values)]

        # Perform election (selection) based on fitness
        probabilities = 1.0 / (fitness_values + 1e-10)  # Add a small value to avoid division by zero
        probabilities /= np.sum(probabilities)
        elected_indices = np.random.choice(np.arange(num_candidates), size=num_candidates)  # , p=probabilities)

        # Update candidates based on election results
        candidates = candidates[elected_indices]
        # Update bounds (optional)
        Convergence[iteration] = np.mean(best_candidate)
        ct = time.time() - ct

    return best_fitness, Convergence, best_candidate, ct