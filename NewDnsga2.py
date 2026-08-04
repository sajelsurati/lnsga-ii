import numpy as np
from Solution import Solution
import copy
import time

class New_Dnsga2:

    # nt is the number of time-steps or seasons (in the context of crop rotation)
    # normalize ensures the sum of the variables in each dictionary entry is 1
    # The meanings of some of the class variables below differ slightly based on whether they are used in the
    # context of the social welfare or lookback formulation.

    # In the social welfare context:
        # zeta is irrelevant 
        # tau_t is the number of evolution cycles between the randomly initialized population and the final population
        # pt is the number of solutions returned from the total population at the end of computation

    # In the lookback context:
        # zeta is the percentage of the population that is replaced by random or mutated solutions after entries for a time-step are computed
        # tau_t is the number of evolution cycles a population goes through to compute entries of a single time-step   
        # pt is the number of entries propogated forward at each time-step and also the total number of solutions returned at the end

    # Note: the term population refers to the list of solutions in the social welfare context but to the list of entries for a time-step
    # in the lookback context. We will distingiush between them using the terms social population and lookback population.
    
    def __init__(self, objective_list, constraints, num_vars, min_values, max_values, previous_solution, population_size=100, mutation_percent=.3, 
                 dynamic_type='a', zeta = .4, nt = 10, tau_t = 5, pt = 5, normalize = True):
        self.min_values = min_values
        self.max_values = max_values
        self.objective_list = objective_list
        self.objective_num = len(objective_list)
        self.num_vars = num_vars
        self.population_size = population_size
        self.generation_num = 0
        self.mutation_percent = mutation_percent
        self.constraints = constraints
        self.dynamic_type = dynamic_type
        self.zeta = zeta
        self.nt = nt
        self.tau_t = tau_t
        self.pt = pt
        self.normalize = normalize
        self.prev_sol = previous_solution

        self.solutions = [] #list of solution objects

        for _ in range(self.pt):
            self.solutions.append(Solution())
        self.solutions = np.array(self.solutions,dtype=Solution)
                     
    # checks if the lookback population fulfills all constraints 
    def fulfills_constraints(self, population, t):
        constraint_values = np.full((len(population),), True)
        for constraint in self.constraints:
            fulfills = np.apply_along_axis(constraint, 1, population, t)
            constraint_values = np.logical_and(constraint_values, fulfills)
        return constraint_values


    # recalculate means replace zeta of the population with random or mutated values
    def initialize_solutions(self, recalculate=False, t=0.0, previous_solution=None, social = False):
        if social:
            self.solutions = [] #list of solution objects
            # solution size increases from pt to population_size
            for _ in range(self.population_size):
                self.solutions.append(Solution())
            self.solutions = np.array(self.solutions,dtype=Solution)

            # initialize the social population with random valid variables 
            for step in range(self.nt):
                t = round(step / self.nt, 5)
                self.population = np.empty((self.population_size, self.num_vars))
                fulfills_constraints = np.full((self.population_size,), False)
                #while the constraints haven't been fulfilled yet
                while (np.any(np.logical_not(fulfills_constraints))):
                    for i in range(self.num_vars):
                        #initialize solutions to different values in the given ranges
                        solution_values = np.random.uniform(self.min_values[i], self.max_values[i], 
                                                                    (len(np.where(np.logical_not(fulfills_constraints))[0]),))
                        #replace the entries that don't fulfill constraints with new entries 
                        self.population[np.where(np.logical_not(fulfills_constraints)),i] = solution_values
                    if self.normalize:    
                        self.population = self.population/np.expand_dims(self.population.sum(axis=1), axis=1)    
                    #checks whether constraints are fulfilled
                    fulfills_constraints = self.fulfills_constraints(self.population, t)
                
                for i in range(self.population_size):
                    self.solutions[i].solution_dict[t] = self.population[i,:]
            return

        # populating self.soliutions with copies of previous solution
        if type(previous_solution) == list:
            previous_solution = {0 : previous_solution}
        if not previous_solution is None:
            for i in range(self.pt):
                self.solutions[i].solution_dict = copy.deepcopy(previous_solution)
        

        if recalculate:
            replacement_size = max(1, int(self.population_size*self.zeta))
            replacement_arr = np.random.choice(np.arange(self.population_size), (replacement_size,))
            if self.dynamic_type == 'a':
                fulfills_constraints = np.full((replacement_size,), False)
                new_solutions = np.empty((replacement_size, self.num_vars))
                while (np.any(np.logical_not(fulfills_constraints))):
                    for i in range(self.num_vars):
                        #initialize solutions to different values in the given ranges
                        solution_values = np.random.uniform(self.min_values[i], self.max_values[i], 
                                                            (len(np.where(np.logical_not(fulfills_constraints))[0]),))
                        #replace the entries that don't fulfill constraints with new entries 
                        new_solutions[np.where(np.logical_not(fulfills_constraints)),i] = solution_values
                    
                    if self.normalize:
                        new_solutions = new_solutions/new_solutions.sum(axis=1, keepdims = True)

                    #checks whether constraints are fulfilled
                    fulfills_constraints = self.fulfills_constraints(new_solutions, t)
                        
            else:
                new_solutions = self.population[np.random.choice(np.arange(self.population_size), (replacement_size,))]
                for i in range(replacement_size):
                    new_solutions[i] = self.mutation(new_solutions[i], t)
                if self.normalize:
                    new_solutions = new_solutions/new_solutions.sum(axis=1, keepdims = True)
            self.population[replacement_arr] = new_solutions
            return

        # initialize the lookback population with random valid entries
        self.population = np.empty((self.population_size, self.num_vars))
        fulfills_constraints = np.full((self.population_size,), False)
        #while the constraints haven't been fulfilled yet
        while (np.any(np.logical_not(fulfills_constraints))):
            for i in range(self.num_vars):
                #initialize solutions to different values in the given ranges
                solution_values = np.random.uniform(self.min_values[i], self.max_values[i], 
                                                            (len(np.where(np.logical_not(fulfills_constraints))[0]),))
                #replace the entries that don't fulfill constraints with new entries 
                self.population[np.where(np.logical_not(fulfills_constraints)),i] = solution_values
            if self.normalize:    
                self.population = self.population/np.expand_dims(self.population.sum(axis=1), axis=1)    
            #checks whether constraints are fulfilled
            fulfills_constraints = self.fulfills_constraints(self.population, t)
        return
        
    # evaluates the objective values of the lookback population at time t using the previous time's 
    # entry in propagated_sol as input
    def evaluate_fitness(self, t, propagated_sol, population):
        objective_values = np.empty((len(population), self.objective_num))

        #sets each row in the objective_value array to the objective values of the entries in the population
        for i in range(len(self.objective_list)):
            for j in range(len(population)):
                if t== 0:
                    # previous time-step for the first time-step is the last time-step because of the looped formulation\
                    objective_values[j,i] = self.objective_list[i](population[j], propagated_sol.solution_dict[round((1/self.nt) * (self.nt - 1), 5)])
                else:
                    step = round(t * self.nt)
                    previous_t = round((step - 1) / self.nt, 5)
                    objective_values[j,i] = self.objective_list[i](population[j], propagated_sol.solution_dict[previous_t])
        return objective_values

    # evaluates the objective values of time-step t's entries in a list of solutions using the previous time's
    # entries in the same solutions as input
    def sols_evaluate_fitness(self, t, solutions):
        objective_values = np.empty((len(solutions), self.objective_num))

        for i in range(len(self.objective_list)):
            for j in range(len(solutions)):
                if t == 0:
                    objective_values[j,i] = self.objective_list[i](solutions[j].solution_dict[t],
                                                                    solutions[j].solution_dict[round((1/self.nt) * (self.nt - 1), 5)])
                else:
                    step = round(t * self.nt)
                    previous_t = round((step - 1) / self.nt, 5)
                    objective_values[j,i] = self.objective_list[i](solutions[j].solution_dict[t],
                                                                    solutions[j].solution_dict[previous_t])
        return objective_values
    
    # evaluates the fitness of the solutions in the social population by evaluating the fitness of each 
    # entry in a solution and summing up the values
    def sols_evaluate_fitness_social(self, solutions):
        objective_values = np.zeros((len(solutions), self.objective_num))
        
        for step in range(self.nt):
                t = round(step / self.nt, 5)
                fitness = self.sols_evaluate_fitness(t, solutions)
                objective_values += fitness
                
        return objective_values

    # returns an array of front assignments corresponding to the indices of entries in the given lookback population
    def non_dominated_sorting(self, prop_sol, population, t):
        values = self.evaluate_fitness(t, prop_sol, population)
        
        front_assignments = np.zeros((len(population),))
        #ensuring all necessary fronts are calculated
        front_assignments -= 1
        #an nxn matrix that counts how many values each solution dominates
        #column represents what rows are dominated
        dominance_list = np.zeros((len(population), len(population)))
        #for each objective value, check if it dominates other values
        for i in range(len(population)):
            # all values must be less or equal and there must exist a strictly lesser value for an entry to dominate another
            dominance_boolean = (np.all(values[i] <= values, axis = 1) & 
                np.any(values[i] < values, axis = 1))
            dominance_list[:,i] += dominance_boolean.astype(int)
        front_count = 0
        #until all solutions have assigned fronts
        while (np.any(front_assignments < 0)):
            #sums row-wise, where the non-dominated should have a sum of 0
            dominance_sum = np.sum(dominance_list, axis=1)
            #if dominance sum is 0 and the front hasn't been assigned yet
            solutions_to_add = np.logical_and(dominance_sum == 0, front_assignments == -1)
            front_assignments[solutions_to_add] = front_count
            #removing the non-dominated solution columns by changing those columns to 0s
            trues = np.full((len(population),), True)
            dominance_list[np.ix_(trues, solutions_to_add)] = 0
            front_count+=1
        return front_assignments

    # returns an array of front assignments corresponding to the indices of solutions in the given solutions list
    def sols_non_dominated_sorting(self, solutions, t, social=False):
        if social:
            #evaluates the overall fitness of every entry in a solution
            values = self.sols_evaluate_fitness_social(solutions)
        else:
            #evaluates the fitness of the entries at time-step t
            values = self.sols_evaluate_fitness(t, solutions)

        front_assignments = np.zeros((len(solutions),))
        #ensuring all necessary fronts are calculated
        front_assignments -= 1
        #an nxn matrix that counts how many values each solution dominates
        #column represents what rows are dominated
        dominance_list = np.zeros((len(solutions), len(solutions)))
        #for each objective value, check if it dominates other values
        for i in range(len(solutions)):
            # all values must be less or equal and there must exist a strictly lesser value for a solution to dominate another
            dominance_boolean = (np.all(values[i] <= values, axis = 1) & 
                np.any(values[i] < values, axis = 1))
            dominance_list[:,i] += dominance_boolean.astype(int)
        front_count = 0
        #until all solutions have assigned fronts
        while (np.any(front_assignments < 0)):
            #sums row-wise, where the non-dominated should have a sum of 0
            dominance_sum = np.sum(dominance_list, axis=1)
            #if dominance sum is 0 and the front hasn't been assigned yet
            solutions_to_add = np.logical_and(dominance_sum == 0, front_assignments == -1)
            front_assignments[solutions_to_add] = front_count
            #removing the non-dominated solution columns by changing those columns to 0s
            trues = np.full((len(solutions),), True)
            dominance_list[np.ix_(trues, solutions_to_add)] = 0
            front_count+=1
        return front_assignments
    
    # returns an array of crowding distances corresponding to the indices of entries in the given lookback population     
    def calculate_crowding_distance(self, prop_sol, population, t):
        values = self.evaluate_fitness(t, prop_sol, population)
        crowding_distance = np.zeros((len(population),))

        for i in range(self.objective_num):
            #sort by ith objective values
            sorted_rows = np.argsort(values[:,i])

            if (values[[sorted_rows[0]],i] == values[[sorted_rows[-1]],i]):
                crowding_distance[sorted_rows] += 0
            else:
                #boundary solutions have an infinite distance (least crowded)
                crowding_distance[[sorted_rows[0], sorted_rows[-1]]] = np.inf
                #non-boundary solutions have crowding value based on equation given in paper
                crowding_distance[sorted_rows[1:-1]] += ((values[sorted_rows[2:],i]-values[sorted_rows[:-2],i])/
                    (values[[sorted_rows[-1]],i]-values[[sorted_rows[0]],i]))
        return crowding_distance

    # returns an array of crowding distances corresponding to the indices of solutions in the given solutions list
    def sols_calculate_crowding_distance(self, solutions, t, social=False):
        if social:
            #evaluates the overall fitness of every entry in a solution
            values = self.sols_evaluate_fitness_social(solutions)
        else:
            #evaluates the fitness of the entries at time-step t
            values = self.sols_evaluate_fitness(t, solutions)
        
        crowding_distance = np.zeros((len(solutions),))
        for i in range(self.objective_num):
            #sort by ith objective values
            sorted_rows = np.argsort(values[:,i])
           
            if (values[[sorted_rows[0]],i] == values[[sorted_rows[-1]],i]):
                crowding_distance[sorted_rows] += 0
            else:
                #boundary solutions have an infinite distance (least crowded)
                crowding_distance[[sorted_rows[0], sorted_rows[-1]]] = np.inf
                #non-boundary solutions have crowding value based on equation given in paper
                crowding_distance[sorted_rows[1:-1]] += ((values[sorted_rows[2:],i]-values[sorted_rows[:-2],i])/
                    (values[[sorted_rows[-1]],i]-values[[sorted_rows[0]],i]))
        return crowding_distance

    # mutates a solution entry while fulfillig the constraints of its time-step
    def mutation(self, child, t):
        # construct an array of numbers between 0 and 1 of size self.num_vars
        mutate = np.random.random((self.num_vars,))

        for i in range(self.num_vars):
            if mutate[i] < self.mutation_percent:
                value = np.random.uniform(self.min_values[i], self.max_values[i])
                child[i] = value
                if self.normalize:
                    child = child/child.sum(axis=0, keepdims=True) 
                while not self.fulfills_constraints([child], t)[0]:
                    value = np.random.uniform(self.min_values[i], self.max_values[i])
                    child[i] = value  
                    if self.normalize:
                        child = child/child.sum(axis=0, keepdims=True)          
        return child

    # mutates all entries of the given solution
    def mutation_social(self, solution):
        for step in range(self.nt):
            t = round(step * 1/self.nt, 5)
            child = copy.deepcopy(solution.solution_dict[t])
            solution.solution_dict[t] = self.mutation(child, t)
        return solution

    # produces the child of two parent entries through crossover
    def crossover(self, parent_1, parent_2):
        #select a random crossover point
        cross_over_point =  np.random.randint(0, self.num_vars)
        child = np.zeros((self.num_vars,))
        #choose variable values up until crossover point from parent 1
        child[:cross_over_point] = parent_1[:cross_over_point]
        #choose variable values after crossover point from parent 2
        child[cross_over_point:] = parent_2[cross_over_point:]

        if self.normalize:
            child = child/child.sum(axis=0, keepdims=True)
        return child
    
    # produces a child solution from two parent solutions by crossingover their entries
    def crossover_social(self, parent_1, parent_2):
        child_sol = Solution()
        for step in range(self.nt):
            t = round(step * 1/self.nt, 5)   
            child_sol.solution_dict[t] = self.crossover(parent_1.solution_dict[t], parent_2.solution_dict[t])
        return child_sol

    # selects parents from the lookback population by comparing two random entries from the population at a time    
    def binary_tournament(self, prop_sol, population, t):
        #generate 2 arrays of parents for binary tournament of length 2*population size
        binary_1 = np.random.randint(0,self.population_size, (2*self.population_size,))
        binary_2 = np.random.randint(0,self.population_size, (2*self.population_size,))

        #array for remaining parents from binary tournament
        parents = np.zeros((2*self.population_size, self.num_vars))

        fronts = self.non_dominated_sorting(prop_sol, population, t)
        crowding = self.calculate_crowding_distance(prop_sol, population, t)
        #where front of 1st population is better than the 2nd
        binary_1_smaller = fronts[binary_1] < fronts[binary_2]
        #where front of 2nd population is better than the 1st
        binary_2_smaller = fronts[binary_2] < fronts[binary_1]
        #fronts are the same, so 1st population has geq crowding distance
        binary_1_crowding = (fronts[binary_1] == fronts[binary_2]) & (crowding[binary_1] >= crowding[binary_2])
        #fronts are the same, so 2nd population has better crowding distance
        binary_2_crowding = (fronts[binary_1] == fronts[binary_2]) & (crowding[binary_2] > crowding[binary_1])
        #combining all the above masks into 1 array
        parents[np.where(binary_1_smaller),:] = population[binary_1[np.where(binary_1_smaller)],:]
        parents[np.where(binary_2_smaller),:] = population[binary_2[np.where(binary_2_smaller)],:]
        parents[np.where(binary_1_crowding),:] = population[binary_1[np.where(binary_1_crowding)],:]
        parents[np.where(binary_2_crowding),:] = population[binary_2[np.where(binary_2_crowding)],:]

        #setting odd rows as parent 1 and even rows as parent 2
        parents_1 = parents[::2,:]
        parents_2 = parents[1::2,:]

        return parents_1, parents_2

    # selects parents from the social population by comparing two random solutions from the population at a time    
    def binary_tournament_social(self, solutions):
        #generate 2 arrays of parents for binary tournament of length 2*population size
        binary_1 = np.random.randint(0,self.population_size, (2*self.population_size,))
        binary_2 = np.random.randint(0,self.population_size, (2*self.population_size,))

        #array for remaining parents from binary tournament
        parents = np.ndarray((2*self.population_size,), Solution)

        fronts = self.sols_non_dominated_sorting(solutions, -1, True)
        crowding = self.sols_calculate_crowding_distance(solutions, -1, True)
        #where front of 1st solution is better than the 2nd
        binary_1_smaller = fronts[binary_1] < fronts[binary_2]
        #where front of 2nd solution is better than the 1st
        binary_2_smaller = fronts[binary_2] < fronts[binary_1]
        #fronts are the same, so 1st solution has geq crowding distance
        binary_1_crowding = (fronts[binary_1] == fronts[binary_2]) & (crowding[binary_1] >= crowding[binary_2])
        #fronts are the same, so 2nd solution has better crowding distance
        binary_2_crowding = (fronts[binary_1] == fronts[binary_2]) & (crowding[binary_2] > crowding[binary_1])
        #combining all the above masks into 1 array
        parents[np.where(binary_1_smaller)] = solutions[binary_1[np.where(binary_1_smaller)]]
        parents[np.where(binary_2_smaller)] = solutions[binary_2[np.where(binary_2_smaller)]]
        parents[np.where(binary_1_crowding)] = solutions[binary_1[np.where(binary_1_crowding)]]
        parents[np.where(binary_2_crowding)] = solutions[binary_2[np.where(binary_2_crowding)]]

        #setting odd rows as parent 1 and even rows as parent 2
        parents_1 = parents[::2]
        parents_2 = parents[1::2]

        return parents_1, parents_2

    # selects parents from the lookback population and applies crossover and mutation to produce children
    def generate_children(self, prop_sol, population, t):
        #binary tournament phase:
        parents_1, parents_2 = self.binary_tournament(prop_sol, population, t)
        children = np.empty((len(self.population), self.num_vars))

        for i in range(len(parents_1)):
            child = self.mutation(self.crossover(parents_1[i,:], parents_2[i,:]), t)
            # if child already exists in population, replace it 
            while (np.any(np.all(population == child, axis=1))):
                child = self.mutation(self.crossover(parents_1[i,:], parents_2[i,:]), t)
            children[i,:] = child
        return children

    # selects parents from the social population and applies crossover and mutation to produce children
    def generate_children_social(self, solutions):
        #binary tournament phase:
        parents_1, parents_2 = self.binary_tournament_social(solutions)
        children = np.empty((self.population_size,), Solution)

        for i in range(len(parents_1)):
            child = self.mutation_social(self.crossover_social(parents_1[i], parents_2[i]))
            children[i] = child
        return children

    # combined_pop is the combined lookback population of parents and children
    # this function selects the self.population_size fittest entries of the combined_pop
    def generate_new_population(self, prop_sol, combined_pop, t):
        fronts = self.non_dominated_sorting(prop_sol, combined_pop, t)
        crowding_values = self.calculate_crowding_distance(prop_sol, combined_pop, t)
        sort_order = np.lexsort((-crowding_values, fronts))
        combined_pop = combined_pop[sort_order]
        return combined_pop[:self.population_size]

    # combined_sols is the combined social population of parents and children
    # this function selects the self.population_size fittest solutions of the combined_sols
    def generate_new_population_social(self, combined_sols):
        fronts = self.sols_non_dominated_sorting(combined_sols, -1, True)
        crowding_values = self.sols_calculate_crowding_distance(combined_sols, -1, True)
        sort_order = np.lexsort((-crowding_values, fronts))
        combined_sols = combined_sols[sort_order]
        return combined_sols[:self.population_size]

    def select_propogate_values(self, t, solutions, population, last_iteration = False):
        objective_values = self.evaluate_fitness(t, population=population, solutions=solutions)
        fronts = self.non_dominated_sorting(objective_values, population=population)
        crowding_values = self.calculate_crowding_distance(objective_values, population=population)
        sort_order = np.lexsort((-crowding_values, fronts))
        print('sorted for t=',t)
        for i in range(len(sort_order)):
            print(solutions[sort_order][i].solution_dict)

        for i in range(len(solutions)):
            foo = copy.copy(solutions[i])
            solutions[i] = Solution()
            solutions[i].solution_dict = foo.solution_dict.copy()
        
        if last_iteration:
            return solutions[sort_order][:self.population_size]

        return solutions[sort_order][:self.pt]
    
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

    def original_iteration(self, t):
        for i in range(self.tau_t):
            print('generation',i)
            self.generation_step(t)
            # time.sleep(.3)
            
        propogate_solutions = self.select_propogate_values(t=t, solutions=self.solutions, population=self.population)

        return propogate_solutions
    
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
        for step in range(self.nt):
            t = round(1/self.nt * step,5)
            for i in range(self.population_size):
                self.population[i] = self.solutions[i].solution_dict[t]
                # self.solutions[i].solution_dict.pop(self.solutions[i].solution_dict[round(-1/self.nt,5)], None)
            obj_vals = self.evaluate_fitness(t=t)
            values.append(obj_vals)
        return values, self.solutions
