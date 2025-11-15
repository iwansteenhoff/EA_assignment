from typing import Tuple 
import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
import ioh
from ioh import get_problem, logger, ProblemClass

budget = 5000

# To make your results reproducible (not required by the assignment), you could set the random seed by
np.random.seed(42)

def tournament_selection(population, tournament_size):
    # population: list of (genome, fitness)
    idx = np.random.choice(len(population), size=tournament_size, replace=False)
    tournament = [population[i] for i in idx]
    # MAXIMIZATION; use min if it's a minimization problem
    winner = max(tournament, key=lambda ind: ind[1])
    return winner[0]   # return genome only


def uniform_crossover(parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Perform uniform crossover between two parents."""
    child1 = parent1.copy()
    child2 = parent2.copy()
    for i in range(len(parent1)):
        if np.random.rand() < 0.5:
            child1[i], child2[i] = child2[i], child1[i]
    return child1, child2

def bitflip_mutation(individual: np.ndarray, p: float):
    # flip each bit with probability p
    mask = np.random.rand(individual.size) < p
    individual = individual.copy()
    individual[mask] = 1 - individual[mask]
    return individual

def studentnumber1_studentnumber2_GA(problem: ioh.problem.PBO) -> None:
    pop_size = 100
    n_var = problem.meta_data.n_variables

    # --- init population ---
    pop = []
    for _ in range(pop_size):
        x = np.random.randint(0, 2, size=n_var)
        f = problem(x)
        pop.append((x, f))

    tournament_size = 5
    mutation_rate = 1.0 / n_var   # classic choice: flip on average 1 bit
    crossover_rate = 0.9          # for example

    while problem.state.evaluations < budget:
        new_pop = []

        # --- elitism (optional but common) ---
        # keep the best individual
        best_ind = max(pop, key=lambda ind: ind[1])
        new_pop.append(best_ind)

        # --- create offspring until we reach pop_size ---
        while len(new_pop) < pop_size:
            # parent selection via tournament
            p1 = tournament_selection(pop, tournament_size)
            p2 = tournament_selection(pop, tournament_size)

            # crossover
            if np.random.rand() < crossover_rate:
                c1, c2 = uniform_crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()

            # mutation
            c1 = bitflip_mutation(c1, mutation_rate)
            c2 = bitflip_mutation(c2, mutation_rate)

            # evaluate children
            f1 = problem(c1)
            new_pop.append((c1, f1))
            if problem.state.evaluations >= budget:
                break

            f2 = problem(c2)
            if problem.state.evaluations >= budget:
                break
            new_pop.append((c2, f2))


        # replace old population
        pop = new_pop

    # no return needed


def create_problem(dimension: int, fid: int) -> Tuple[ioh.problem.PBO, ioh.logger.Analyzer]:
    # Declaration of problems to be tested.
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.PBO)

    # Create default logger compatible with IOHanalyzer
    # `root` indicates where the output files are stored.
    # `folder_name` is the name of the folder containing all output. You should compress the folder 'run' and upload it to IOHanalyzer.
    l = logger.Analyzer(
        root="data",  # the working directory in which a folder named `folder_name` (the next argument) will be created to store data
        folder_name="run",  # the folder name to which the raw performance data will be stored
        algorithm_name="genetic_algorithm",  # name of your algorithm
        algorithm_info="Practical assignment of the EA course",
    )
    # attach the logger to the problem
    problem.attach_logger(l)
    return problem, l


if __name__ == "__main__":
    # this how you run your algorithm with 20 repetitions/independent run
    # create the LABS problem and the data logger
    F18, _logger = create_problem(dimension=50, fid=18)
    for run in range(20): 
        studentnumber1_studentnumber2_GA(F18)
        F18.reset() # it is necessary to reset the problem after each independent run
    _logger.close() # after all runs, it is necessary to close the logger to make sure all data are written to the folder

    # create the N-Queens problem and the data logger
    F23, _logger = create_problem(dimension=49, fid=23)
    for run in range(20): 
        studentnumber1_studentnumber2_GA(F23)
        F23.reset()
    _logger.close()