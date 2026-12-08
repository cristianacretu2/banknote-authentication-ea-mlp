##########################################################################
#                                                                        #
#  Copyright:   (c) 2024, Florin Leon                                    #
#  E-mail:      florin.leon@academic.tuiasi.ro                           #
#  Website:     http://florinleon.byethost24.com/lab_ia.html             #
#  Description: Evolutionary Algorithms                                  #
#               (Artificial Intelligence lab 8)                          #
#                                                                        #
#  This code and information is provided "as is" without warranty of     #
#  any kind, either expressed or implied, including but not limited      #
#  to the implied warranties of merchantability or fitness for a         #
#  particular purpose. You are free to use this source code in your      #
#  applications as long as the original copyright notice is included.    #
#                                                                        #
##########################################################################


import random
import math
from retea_neuronala import calculeazaRetea
from dataset import pregatireDate, calculeazaMedii, calculeazaDeviatiiStd, standardizareDate

# Interface for optimization problems
class IOptimizationProblem:
    def compute_fitness(self, chromosome):
        raise NotImplementedError("This method needs to be implemented by a subclass")

    def make_chromosome(self):
        raise NotImplementedError("This method needs to be implemented by a subclass")

class Chromosome:
    def __init__(self, no_genes, min_values, max_values):
        self.no_genes = no_genes
        self.genes = [0.0] * no_genes
        self.min_values = list(min_values)
        self.max_values = list(max_values)
        self.fitness = 0.0
        self._initialize_genes()

    def _initialize_genes(self):
        for i in range(self.no_genes):
            self.genes[i] = self.min_values[i] + random.random() * (self.max_values[i] - self.min_values[i])

    def __copy__(self):
        new_copy = Chromosome(self.no_genes, self.min_values, self.max_values)
        new_copy.genes = list(self.genes)
        new_copy.fitness = self.fitness
        return new_copy

    def copy_from(self, other):
        self.no_genes = other.no_genes
        self.genes = list(other.genes)
        self.min_values = list(other.min_values)
        self.max_values = list(other.max_values)
        self.fitness = other.fitness


class ReteaNeuronala(IOptimizationProblem):
    def __init__(self, X_antrenare, y_antrenare):
        self.X_antrenare = X_antrenare
        self.y_antrenare = y_antrenare

    def make_chromosome(self):
        return Chromosome(81, [-1.0]*81, [1.0]*81) #genereaza 81 de val aleatorii in [-1,1]
    
    def decodeaza_chromosome(self, chromosome):
        gene = chromosome.genes
        ponderi = [
            [gene[i:i+4] for i in range(0, 32, 4)],
            [gene[i:i+8] for i in range(32, 64, 8)],
            [gene[64:68]]
        ]

        bias = [
            gene[68:76],
            gene[76:80],
            gene[80:81]
        ]

        return ponderi, bias

    def compute_fitness(self, chromosome):
        ponderi, bias = self.decodeaza_chromosome(chromosome)

        corecte = 0
        for i in range(len(self.X_antrenare)):
            rezultat = calculeazaRetea(self.X_antrenare[i], ponderi, bias)
            if rezultat > 0.5:
                predictie = 1
            else:
                predictie = 0
            if predictie == self.y_antrenare[i]:
                corecte += 1
            
        acuratete = corecte / len(self.X_antrenare)
        chromosome.fitness = acuratete

        return acuratete


class Selection:
    @staticmethod
    def tournament(population):
        parinte1 = random.choice(population)
        parinte2 = random.choice(population)

        if parinte1.fitness > parinte2.fitness:
            return parinte1
        else:
            return parinte2

    @staticmethod
    def get_best(population):
        best = population[0]
        for individ in population:
            if individ.fitness > best.fitness:
                best = individ
        return best


class Crossover:
    @staticmethod
    def arithmetic(mother, father, rate):
        child = mother.__copy__()

        if random.random() < rate:
            alpha = random.random()
            for i in range(child.no_genes):
                child.genes[i] = (alpha*mother.genes[i] + (1-alpha)*father.genes[i])

        return child

class Mutation:
    @staticmethod
    def reset(child, rate):
        for i in range(child.no_genes):
            if random.random() < rate:
                child.genes[i] = (child.min_values[i] + random.random() * (child.max_values[i] - child.min_values[i]))


class EvolutionaryAlgorithm:
    def solve(self, problem, population_size, max_generations, crossover_rate, mutation_rate):
        population = []

        for i in range(population_size):
            chromosome = problem.make_chromosome()
            problem.compute_fitness(chromosome)
            population.append(chromosome)
        
        best = Selection.get_best(population).__copy__()

        for generatie in range(max_generations):
            new_population = []
            new_population.append(best.__copy__())

            while len(new_population) < population_size:
                mother = Selection.tournament(population)
                father = Selection.tournament(population)

                child = Crossover.arithmetic(mother,father,crossover_rate)

                Mutation.reset(child, mutation_rate)

                problem.compute_fitness(child)
                new_population.append(child)

            population = new_population
            currentBest = Selection.get_best(population)
            if currentBest.fitness > best.fitness:
                best = currentBest.__copy__()
            print("Generatia:", generatie + 1, " --- Best Fitness:", best.fitness)
        
        return best

if __name__ == "__main__":
    # pregatirea datelor
    X_antrenare, X_test, y_antrenare, y_test = pregatireDate()

    medii = calculeazaMedii(X_antrenare)
    deviatii = calculeazaDeviatiiStd(X_antrenare, medii)
    X_antrenare = standardizareDate(X_antrenare, medii, deviatii)
    X_test = standardizareDate(X_test, medii, deviatii) # se folosesc mediile si deviatiile de la antrenare

    # antrenarea retelei cu algoritmul evolutiv
    problema = ReteaNeuronala(X_antrenare, y_antrenare)

    ea = EvolutionaryAlgorithm()
    best = ea.solve(problema, population_size=50, max_generations=100, crossover_rate=0.9, mutation_rate=0.05)

    print("Acuratete finala pe antrenare:", best.fitness)