import numpy as np
from Solution import Solution
import copy
import time

class New_Dnsga2:
    # zeta is the percentage of the population that is replaced by random or mutated solutions after entries for a time-step are computed
    # tau_t is the number of evolution cycles a population goes through to compute entries of a single time-step   
    # nt is the number of time-steps or seasons (in the context of crop rotation)
    # normalize ensures the sum of the variables in each dictionary entry is 1
    # def pt is the number of solutions propogated forward
    def __init__(self, objective_list, constraints, num_vars, min_values, max_values, previous_solution, population_size=100, mutation_percent=.3, 
                 dynamic_parent_percent=.1, dynamic_type='a', zeta = .4, detection_cutoff = 0, nt = 10, tau_t = 5,
                 pt = 5, beginning_lookback = 0, normalize = True):
        self.min_values = min_values
        self.max_values = max_values
        self.objective_list = objective_list
        self.objective_num = len(objective_list)
        self.num_vars = num_vars
        self.population_size = population_size
        self.generation_num = 0
        self.mutation_percent = mutation_percent
        self.constraints = constraints
        self.parent_percent = dynamic_parent_percent
        self.dynamic_type = dynamic_type
        self.zeta = zeta
        self.detection_cutoff = detection_cutoff
        self.nt = nt
        self.tau_t = tau_t
        self.pt = pt
        self.normalize = normalize
        self.prev_sol = previous_solution

        self.solutions = [] #list of solution objects

        for _ in range(self.population_size):
            self.solutions.append(Solution())
        self.solutions = np.array(self.solutions,dtype=Solution)
                     
    # checks if population fulfills all constraints
    def fulfills_constraints(self, population, t):
        constraint_values = np.full((len(population),), True)
        for constraint in self.constraints:
            fulfills = np.apply_along_axis(constraint, 1, population, t)
            constraint_values = np.logical_and(constraint_values, fulfills)
        return constraint_values
    
    # initializes the population either from random entries or from previously propagated solutions
    def initialize_solutions(self, recalculate=False, t=0.0, previous_solution=None, keep_solutions=False):
        # convert a single previous solution into a solution dictionary
        if type(previous_solution) == list:
            previous_solution = {round(-1/self.nt, 5): previous_solution}
    
        # populate every solution with copies of the propagated solution
        if not previous_solution is None:
            for i in range(self.population_size):
                if keep_solutions:
                    # preserve the current time-step while replacing previous entries
                    curr_sol = self.solutions[i].solution_dict[t].copy()
                    self.solutions[i].solution_dict = previous_solution.copy()
                    self.solutions[i].solution_dict[t] = curr_sol
                else:
                    self.solutions[i].solution_dict = previous_solution.copy()
    
        # no initialization required when only updating solution histories
        if keep_solutions:
            return
    
        # replace part of the current population with newly generated entries
        if recalculate:
            replacement_size = min(1, int(self.population_size*self.zeta))
            replacement_arr = np.random.choice(np.arange(self.population_size), (replacement_size,))
    
            if self.dynamic_type == 'a':
                fulfills_constraints = np.full((replacement_size,), False)
                new_solutions = np.empty((replacement_size, self.num_vars))
    
                # continue generating replacements until all satisfy the constraints
                while np.any(np.logical_not(fulfills_constraints)):
                    for i in range(self.num_vars):
                        # initialize replacement entries to random values in the given ranges
                        solution_values = np.random.uniform(self.min_values[i], self.max_values[i],
                                                            (len(np.where(np.logical_not(fulfills_constraints))[0]),))
    
                        # assign the generated values to unconverged entries
                        new_solutions[np.where(np.logical_not(fulfills_constraints)), i] = solution_values
    
                    # check whether the replacement entries satisfy all constraints
                    fulfills_constraints = self.fulfills_constraints(solution_values, 0)
    
                    # normalize each replacement entry if requested
                    if self.normalize:
                        new_solutions = new_solutions/new_solutions.sum(axis=1)
    
            else:
                # sample replacement entries from the existing population
                new_solutions = self.population[np.random.choice(np.arange(self.population_size), (replacement_size,))]
    
                if self.normalize:
                    new_solutions = new_solutions/new_solutions.sum(axis=1)
    
            # insert the replacement entries into the population
            self.population[replacement_arr] = new_solutions
    
            # update the current time-step for every solution object
            for i in range(self.population_size):
                self.solutions[i].solution_dict[t] = self.population[i,:]
    
            return
    
        # initialize a new random population
        self.population = np.empty((self.population_size, self.num_vars))
        fulfills_constraints = np.full((self.population_size,), False)
    
        # continue generating entries until every solution satisfies the constraints
        while np.any(np.logical_not(fulfills_constraints)):
            for i in range(self.num_vars):
                # initialize entries to random values in the given ranges
                solution_values = np.random.uniform(self.min_values[i], self.max_values[i],
                                                    (len(np.where(np.logical_not(fulfills_constraints))[0]),))
                self.population[np.where(np.logical_not(fulfills_constraints)),i] = solution_values
    
            # check whether all generated entries satisfy the constraints
            fulfills_constraints = self.fulfills_constraints(self.population, 0)
    
        # normalize every solution so the variables sum to one
        self.population = self.population/np.expand_dims(self.population.sum(axis=1), axis=1)
    
        # store the initialized population in the current time-step
        for i in range(self.population_size):
            self.solutions[i].solution_dict[t] = self.population[i,:]
    
        return

    # evaluates the objective values of every solution at the current time-step
    def evaluate_fitness(self, t, population=None, solutions=None):
        if population is None:
            population = self.population
            solutions = self.solutions
        else:
            population = population
            solutions = solutions
    
        objective_values = np.empty((len(population), self.objective_num))
    
        # evaluate every objective function for each solution
        for i in range(len(self.objective_list)):
            for j in range(len(population)):
                objective_values[j,i] = self.objective_list[i](solutions[j].solution_dict[t],
                                                               solutions[j].solution_dict[round(t-1/self.nt,5)])
        return objective_values

    # assigns every solution to its corresponding Pareto front
    def non_dominated_sorting(self, values, population=None):
        if population is None:
            population = self.population
        else:
            population = population
    
        front_assignments = np.zeros((len(population),))
    
        # initialize all front assignments as unassigned
        front_assignments -= 1
    
        # stores the dominance relationship between every pair of solutions
        # columns represent dominating solutions and rows represent dominated solutions
        dominance_list = np.zeros((len(population), len(population)))
    
        # determine which solutions dominate one another
        for i in range(len(population)):
            # all objective values must be less than or equal, with at least one strictly smaller
            dominance_boolean = (np.all(values[i] <= values, axis=1) &
                                 np.any(values[i] < values, axis=1))
            dominance_list[:,i] += dominance_boolean.astype(int)
    
        front_count = 0
    
        # continue assigning fronts until every solution has been assigned
        while np.any(front_assignments < 0):
            # non-dominated solutions have a dominance count of zero
            dominance_sum = np.sum(dominance_list, axis=1)
    
            # identify unassigned solutions belonging to the current front
            solutions_to_add = np.logical_and(dominance_sum == 0, front_assignments == -1)
    
            # relax the dominance requirement if no solutions qualify
            while not np.any(solutions_to_add):
                dominance_sum -= 1
                solutions_to_add = np.logical_and(dominance_sum == 0, front_assignments == -1)
    
            front_assignments[solutions_to_add] = front_count
    
            # remove the assigned solutions from future dominance calculations
            trues = np.full((self.population_size,), True)
            dominance_list[np.ix_(trues, solutions_to_add)] = 0
    
            front_count += 1
    
        return front_assignments
    
    # calculates the crowding distance of every solution within its front
    def calculate_crowding_distance(self, values, population=None):
        if population is None:
            population = self.population
        else:
            population = population
    
        crowding_distance = np.zeros((len(population),))
    
        for i in range(self.objective_num):
            # sort the solutions according to the current objective
            sorted_rows = np.argsort(values[:,i])
    
            # boundary solutions have an infinite crowding distance
            if values[[sorted_rows[0]],i] == values[[sorted_rows[-1]],i]:
                crowding_distance[sorted_rows] += 0
    
            # calculate the crowding distance of interior solutions
            else:
                crowding_distance[[sorted_rows[0], sorted_rows[-1]]] = np.inf
                crowding_distance[sorted_rows[1:-1]] += ((values[sorted_rows[2:],i]-values[sorted_rows[:-2],i])/
                    (values[[sorted_rows[-1]],i]-values[[sorted_rows[0]],i]))
    
        return crowding_distance
    
    # mutates the decision variables of the given child solution
    def mutation(self, child, t):
        mutate = np.random.random((self.num_vars,))
    
        # evaluate whether the mutated solution fulfills all constraints
        fulfills = np.full((self.population_size,), False)
    
        for i in range(self.num_vars):
            if mutate[i] < self.mutation_percent:
                fulfills = self.fulfills_constraints([child], t)
    
                # replace the selected variable with a random value in its range
                value = np.random.uniform(self.min_values[i], self.max_values[i])
                child[i] = value
    
        return child
    
    
    # Performs single-point crossover between two parents
    def crossover(self, parent_1, parent_2):
        #select a random crossover point
        cross_over_point =  np.random.randint(0, self.num_vars)
        child = np.zeros((self.num_vars,))
        #choose objective values up until crossover point from parent 1
        child[:cross_over_point] = parent_1[:cross_over_point]
        #choose objective values after crossover point from parent 2
        child[cross_over_point:] = parent_2[cross_over_point:]
        return child

    # Executes binary tournament selection based on Pareto front ranks and crowding distances
    def binary_tournament(self, fronts, crowding):
        #generate 2 arrays of parents for binary tournament of length 2*population size
        binary_1 = np.random.randint(0,self.population_size, (2*self.population_size,))
        binary_2 = np.random.randint(0,self.population_size, (2*self.population_size,))

        #array for remaining parents from binary tournament
        parents = np.zeros((2*self.population_size, self.num_vars))
        solutions = np.ndarray((2*self.population_size,), Solution)

        #where front of 1st solution is better than the 2nd
        binary_1_smaller = fronts[binary_1] < fronts[binary_2]
        #where front of 2nd solution is better than the 1st
        binary_2_smaller = fronts[binary_2] < fronts[binary_1]
        #fronts are the same, so 1st solution has geq crowding distance
        binary_1_crowding = (fronts[binary_1] == fronts[binary_2]) & (crowding[binary_1] >= crowding[binary_2])
        #fronts are the same, so 2nd solution has better crowding distance
        binary_2_crowding = (fronts[binary_1] == fronts[binary_2]) & (crowding[binary_2] > crowding[binary_1])
        #combining all the above masks into 1 array
        parents[np.where(binary_1_smaller),:] = self.population[binary_1[np.where(binary_1_smaller)],:]
        parents[np.where(binary_2_smaller),:] = self.population[binary_2[np.where(binary_2_smaller)],:]
        parents[np.where(binary_1_crowding),:] = self.population[binary_1[np.where(binary_1_crowding)],:]
        parents[np.where(binary_2_crowding),:] = self.population[binary_2[np.where(binary_2_crowding)],:]

        solutions[np.where(binary_1_smaller)] = self.solutions[binary_1[np.where(binary_1_smaller)]]
        solutions[np.where(binary_2_smaller)] = self.solutions[binary_2[np.where(binary_2_smaller)]]
        solutions[np.where(binary_1_crowding)] = self.solutions[binary_1[np.where(binary_1_crowding)]]
        solutions[np.where(binary_2_crowding)] = self.solutions[binary_2[np.where(binary_2_crowding)]]

        #setting odd rows as parent 1 and even rows as parent 2
        parents_1 = parents[::2,:]
        parents_2 = parents[1::2,:]

        solutions_1 = solutions[::2,]
        solutions_2 = solutions[1::2]
        return parents_1, parents_2, solutions_1, solutions_2
    
    # performs solution-level crossover between two parent solutions up to time-step t
    def solution_crossover(self, solution_1, solution_2, t):
        solution = Solution()
        for i in range(-1,int(t*self.nt+1)):
            # randomly select entry from parent 1 or parent 2 for each time-step
            rand = np.random.randint(0, 2)
            if rand == 0:
                solution.solution_dict[round(i/self.nt,5)] = solution_1.solution_dict[round(i/self.nt,5)]
            else:
                solution.solution_dict[round(i/self.nt,5)] = solution_2.solution_dict[round(i/self.nt,5)]
        return solution

    # selects parents using binary tournament and applies crossover and mutation to produce children
    def generate_children(self, fronts, crowding, t):
        #binary tournament phase:
        parents_1, parents_2, sols_1, sols_2 = self.binary_tournament(fronts, crowding)
        children = np.empty((len(self.population), self.num_vars))
        solutions = np.ndarray((self.population_size,), Solution)
        for i in range(len(parents_1)):
            child = self.mutation(self.crossover(parents_1[i,:], parents_2[i,:]), t)
            if self.normalize:
                child = child/child.sum()
            # combine parent solution entries and update current time-step entry
            child_sol = self.solution_crossover(sols_1[i], sols_2[i], t)
            child_sol.solution_dict[t] = child
            # if child already exists in population, mutate again until unique
            while (np.any(np.all(self.population == child, axis=1))):
                child = self.mutation(self.crossover(parents_1[i,:], parents_2[i,:]), t)
                if self.normalize:
                    child = child/child.sum()
                child_sol.solution_dict[t] = child
            children[i,:] = child
            solutions[i] = child_sol
        return children, solutions

    # selects the self.population_size fittest entries and solutions from the combined set
    def generate_new_population(self, combined_pop, combined_sols, t):
        objective_values = self.evaluate_fitness(t, combined_pop, combined_sols)
        fronts = self.non_dominated_sorting(objective_values, combined_pop)
        crowding_values = self.calculate_crowding_distance(objective_values, combined_pop)
        sort_order = np.lexsort((-crowding_values, fronts))
        combined_pop = combined_pop[sort_order]
        combined_sols = combined_sols[sort_order]
        self.solutions = combined_sols[:self.population_size]
        self.population = combined_pop[:self.population_size]

    # selects top solutions with fittest entries for time-step t to propagate forward
    def select_propogate_values(self, t, solutions, population, last_iteration = False):
        objective_values = self.evaluate_fitness(t, population=population, solutions=solutions)
        fronts = self.non_dominated_sorting(objective_values, population=population)
        crowding_values = self.calculate_crowding_distance(objective_values, population=population)
        sort_order = np.lexsort((-crowding_values, fronts))
        print('sorted for t=',t)
        for i in range(len(sort_order)):
            print(solutions[sort_order][i].solution_dict)

        # deep copy solutions to break references
        for i in range(len(solutions)):
            foo = copy.copy(solutions[i])
            solutions[i] = Solution()
            solutions[i].solution_dict = foo.solution_dict.copy()
        
        if last_iteration:
            return solutions[sort_order][:self.population_size]

        return solutions[sort_order][:self.pt]
    
    # executes a single generation step of evolution for time-step t
    def generation_step(self, t):
        # get objective values
        objective_values = self.evaluate_fitness(t)
        # assign fronts and crowding values
        fronts = self.non_dominated_sorting(objective_values)
        crowding_values = self.calculate_crowding_distance(objective_values)
        # generate children
        children, child_sols = self.generate_children(fronts, crowding_values, t)
        combined_population = np.concatenate((children, self.population))
        combined_sols = np.concatenate((child_sols, self.solutions))
        # generate new population by taking top solutions
        self.generate_new_population(combined_population, combined_sols, t)

    # runs evolution for the initial time-step t=0 and selects solutions to propagate
    def original_iteration(self, t):
        for i in range(self.tau_t):
            print('generation',i)
            self.generation_step(t)
            # time.sleep(.3)
            
        propogate_solutions = self.select_propogate_values(t=t, solutions=self.solutions, population=self.population)

        return propogate_solutions
    
    # runs evolution for subsequent time-steps using each propagated solution from the previous step
    def future_iteration(self, t, top_solutions, last_iteration = False):
        for i in range(len(top_solutions)):
            foo = copy.copy(top_solutions[i])
            top_solutions[i] = Solution()
            top_solutions[i].solution_dict = foo.solution_dict.copy()
        
        original_population = self.population.copy()
        total_solutions = np.ndarray((self.pt*self.population_size,), 
                                     Solution)
        total_population = np.ndarray((self.pt*self.population_size,self.num_vars))
        print('top solutions for',t, 'len', len(top_solutions))
        for i in range(len(top_solutions)):
            print(top_solutions[i].solution_dict)
        print('\n')
        
        #For each propogated solution
        for i in range(len(top_solutions)):
            self.population = original_population
            self.solutions = self.solutions.copy()
            self.initialize_solutions(t=t,previous_solution=top_solutions[i].solution_dict.copy(), 
                                      keep_solutions=True)
            for j in range(self.tau_t):
                self.generation_step(t)

            # store evolved solutions across all propagated parents
            for j in range(len(self.solutions)):
                foo = copy.copy(self.solutions[j])
                total_solutions[i*self.population_size+j] = Solution()
                total_solutions[i*self.population_size+j].solution_dict = foo.solution_dict.copy()
        for i in range(self.pt*self.population_size):
            total_population[i] = total_solutions[i].solution_dict[t]
        total_obj_values = self.evaluate_fitness(t, population=total_population, solutions=total_solutions)
        if last_iteration:
            return self.select_propogate_values(t=t, solutions=total_solutions,population=total_population,
                                               last_iteration=last_iteration)
        propogate_solutions = self.select_propogate_values(t=t, solutions=total_solutions, population=total_population)
            
        return propogate_solutions
    
    # tests if solutions have converged against extreme boundary points
    def test_convergence(self):
        possible_sols = [np.array([1,0,0]), np.array([0,1,0]), np.array([0,0,1])]
        random_sols = np.random.randint(low=0, high=len(self.solutions),size=(10,))
        convergences = []
        for sol in random_sols:
            converge = True
            for pos in possible_sols:
                for t in range(self.nt):
                    obj_vals = []
                    for obj in self.objective_list:
                        val1 = obj(self.solutions[sol].solution_dict[round(t/self.nt, 5)], 
                                   self.solutions[sol].solution_dict[round((t-1)/self.nt)])
                        val2 = obj(pos, self.solutions[sol].solution_dict[round((t-1)/self.nt, 5)])
                        if (val1 - val2)/abs(val2) > .1:
                            converge = False
            convergences.append(converge)
        conv_values, conv_counts = np.unique(convergences, return_counts=True)
        print(conv_values, '\n',conv_counts)
        if conv_values[np.argmax(conv_counts)]:
            return True
        return False
                            
    # runs the overall looped formulation across multiple time-steps and loops
    def run_newdnsga2(self, num_loops):
        self.initialize_solutions(previous_solution=self.prev_sol)
        propogation_sols = self.original_iteration(t=0.0)
        for step in range(1, self.nt): # because there will be nt-1 iterations (not including the 1st iteration)
            t = round(1/self.nt * step,5)
            print('time',t)
            self.initialize_solutions(recalculate=True, t=t)
            propogation_sols = self.future_iteration(t, propogation_sols)
        for i in range(len(propogation_sols)):
            propogation_sols[i].solution_dict[round(-1/self.nt,5)] = self.solutions[i].solution_dict[round(1-1/self.nt,5)]
        self.test_convergence()
        # execute remaining loops over time-steps
        for loop in range(1, num_loops):
            for step in range(self.nt): # because there will be nt-1 iterations (not including the 1st iteration)
                t = round(1/self.nt * step,5)
                print('time',t)
                self.initialize_solutions(recalculate=True, t=t)
                if step == self.nt - 1 and loop == num_loops-1:
                    self.solutions = self.future_iteration(t, propogation_sols, last_iteration=True)
                propogation_sols = self.future_iteration(t, propogation_sols)
            for i in range(len(propogation_sols)):
                propogation_sols[i].solution_dict[round(-1/self.nt,5)] = self.solutions[i].solution_dict[round(1-1/self.nt,5)]
            self.test_convergence()
        values = []
        # compute final objective values for each time-step
        for step in range(self.nt):
            t = round(1/self.nt * step,5)
            for i in range(self.population_size):
                self.population[i] = self.solutions[i].solution_dict[t]
                # self.solutions[i].solution_dict.pop(self.solutions[i].solution_dict[round(-1/self.nt,5)], None)
            obj_vals = self.evaluate_fitness(t=t)
            values.append(obj_vals)
        return values, self.solutions
