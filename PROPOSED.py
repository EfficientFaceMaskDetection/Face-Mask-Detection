import numpy as np
import time


def PROPOSED(population, objective_func, lower_bounds, upper_bounds, n_iterations):
    # Enhanced Wild Geese Migration Optimization (EGMO)
    # Proposed Update iss done at line 47
    [N, dim] = population.shape   # N = total individuals

    # Parameters
    M = 5                         # number of groups
    b = N // M                    # individuals per group

    # Initialize fitness
    fitness = np.array([objective_func(ind) for ind in population])

    # Select initial head geese (best in each group)
    heads = np.zeros((M, dim))
    for j in range(M):
        group = population[j*b:(j+1)*b]
        group_fit = fitness[j*b:(j+1)*b]
        heads[j] = group[np.argmin(group_fit)]

    # Global best
    best_idx = np.argmin(fitness)
    best_solution = population[best_idx].copy()
    best_fitness = fitness[best_idx]

    Convergence = np.zeros(n_iterations)
    ct = time.time()

    # ================= MAIN LOOP =================
    for t in range(n_iterations):

        # ----------- Rebuild Migration Groups (Eq.1 concept) -----------
        for j in range(M):
            for i in range(b):
                idx = j*b + i
                # Move toward head goose (group center)
                population[idx] = population[idx] + \
                                  np.random.rand() * (heads[j] - population[idx])

        # ----------- IF-ELSE (Core Logic) -----------
        # Proposed update is done at here
        # c1 = np.random.rand()
        c1 = (np.min(fitness) / np.max(fitness)) * 0.2
        if c1 > 0.5:
            # -------- Synchronous Flight (Eq.2 & 3) --------
            for j in range(M):
                for i in range(b):
                    idx = j*b + i

                    r1, r2 = np.random.rand(), np.random.rand()

                    # movement toward head + global best
                    population[idx] = population[idx] + \
                                      r1 * (heads[j] - population[idx]) + \
                                      r2 * (best_solution - population[idx])

        else:
            # -------- Free Foraging (Eq.4) --------
            for j in range(M):
                for i in range(b):
                    idx = j*b + i

                    random_ind = population[np.random.randint(N)]

                    # random exploration
                    population[idx] = population[idx] + \
                                      np.random.rand() * (random_ind - population[idx])

        # ----------- Boundary Control -----------
        population = np.clip(population, lower_bounds, upper_bounds)

        # ----------- Recalculate Fitness -----------
        fitness = np.array([objective_func(ind) for ind in population])

        # ----------- Update Heads (Best in each group) -----------
        for j in range(M):
            group = population[j*b:(j+1)*b]
            group_fit = fitness[j*b:(j+1)*b]
            heads[j] = group[np.argmin(group_fit)]

        # ----------- Update Global Best -----------
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_solution = population[current_best_idx].copy()
            best_fitness = fitness[current_best_idx]

        # ----------- Record Convergence -----------
        Convergence[t] = best_fitness

    ct = time.time() - ct

    return best_fitness, Convergence, best_solution, ct

