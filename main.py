from dataset import pregatireDate, calculeazaMedii, calculeazaDeviatiiStd, standardizareDate
from algoritm_evolutiv import ReteaNeuronala, EvolutionaryAlgorithm
from retea_neuronala import calculeazaRetea
import json

X_antrenare, X_test, y_antrenare, y_test = pregatireDate()

medii = calculeazaMedii(X_antrenare)
deviatii = calculeazaDeviatiiStd(X_antrenare, medii)

X_antrenare = standardizareDate(X_antrenare, medii, deviatii)
X_test = standardizareDate(X_test, medii, deviatii)

problema = ReteaNeuronala(X_antrenare, y_antrenare)

ea = EvolutionaryAlgorithm()

best = ea.solve(
    problema,
    population_size=50,
    max_generations=100,
    crossover_rate=0.9,
    mutation_rate=0.1
)

model = {
    "arhitectura": [4, 8, 4, 1],
    "genes": best.genes,
    "medii": medii,
    "deviatii": deviatii,
    "prag": 0.5
}

with open("model.json", "w") as fisier:
    json.dump(model, fisier, indent=4)

ponderi, bias = problema.decodeaza_chromosome(best)

corecte = 0
for i in range(len(X_test)):
    rezultat = calculeazaRetea(X_test[i], ponderi, bias)

    if rezultat > 0.5:
        predictie = 1
    else:
        predictie = 0

    if predictie == y_test[i]:
        corecte += 1

acuratete_test = corecte/len(X_test)
print(f"Nr de predictii corecte: {corecte} din {len(X_test)} => Acuratete Predictie: {acuratete_test*100}%")