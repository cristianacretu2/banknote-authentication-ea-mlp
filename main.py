from dataset import pregatireDate, calculeazaMedii, calculeazaDeviatiiStd, standardizareDate
from algoritm_evolutiv import ReteaNeuronala, EvolutionaryAlgorithm
from retea_neuronala import calculeazaRetea
import json
import sys
from datetime import datetime
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt


# parametri algoritm evolutiv
DIMENSIUNE_POPULATIE = 50
NUMAR_GENERATII = 100
RATA_INCRUCISARE = 0.9
RATA_MUTATIE = 0.1


def afiseazaRezultate(titlu, X, y, ponderi, bias, nr_exemple=20):
    
    print()
    print("=" * 60)
    print(titlu)
    print("=" * 60)
    print(f"{'Nr':>5} | {'Iesire retea':>12} | {'Predictie':>9} | {'Real':>4} | Rezultat")
    print("-" * 60)

    corecte = 0
    matrice = [[0, 0], [0, 0]] # matrice[real][predictie]
    greseli_neafisate = []

    for i in range(len(X)):
        rezultat = calculeazaRetea(X[i], ponderi, bias)

        if rezultat > 0.5:
            predictie = 1
        else:
            predictie = 0

        if predictie == y[i]:
            corecte += 1
            stare = "corect"
        else:
            stare = "GRESIT"

        matrice[y[i]][predictie] += 1

        linie = f"{i + 1:>5} | {rezultat:>12.4f} | {predictie:>9} | {y[i]:>4} | {stare}"
        if i < nr_exemple:
            print(linie) 
        elif stare == "GRESIT":
            greseli_neafisate.append(linie) 

    if len(greseli_neafisate) > 0:
        print(f" dupa primele {nr_exemple} exemple se afiseaza doar cele gresite ")
        for linie in greseli_neafisate:
            print(linie)

    gresite = len(X) - corecte
    acuratete = corecte / len(X)

    print("-" * 60)
    print(f"Predictii corecte: {corecte} din {len(X)}")
    print(f"Predictii gresite: {gresite} din {len(X)}")
    print(f"Acuratete: {acuratete * 100:.2f}%")
    print()
    print("Matricea de confuzie:")
    print(f"{'':>12} | {'Prezis 0':>8} | {'Prezis 1':>8}")
    print(f"{'Real 0':>12} | {matrice[0][0]:>8} | {matrice[0][1]:>8}")
    print(f"{'Real 1':>12} | {matrice[1][0]:>8} | {matrice[1][1]:>8}")

    return acuratete


def deseneazaGrafic(istoric_best, istoric_medie, nume_fisier):
    # graficul evolutiei fitness ului de la o generatie la alta
    generatii = list(range(1, len(istoric_best) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(generatii, istoric_best, label="Cel mai bun fitness")
    plt.plot(generatii, istoric_medie, label="Fitness mediu al populatiei")
    plt.title(f"Evolutia fitness-ului (populatie {DIMENSIUNE_POPULATIE}, "
              f"incrucisare {RATA_INCRUCISARE}, mutatie {RATA_MUTATIE})")
    plt.xlabel("Generatia")
    plt.ylabel("Fitness (acuratete pe antrenare)")
    plt.grid(True)
    plt.legend()
    plt.savefig(nume_fisier)
    plt.close()


print("Inceput antrenare")


terminal = sys.stdout
fisier_rezultate = open("rezultate.txt", "w", encoding="utf-8")
sys.stdout = fisier_rezultate
print("Rulare din:", datetime.now().strftime("%d.%m.%Y %H:%M:%S"))
print()
print("Parametrii algoritmului evolutiv:")
print("Dimensiune populatie:", DIMENSIUNE_POPULATIE)
print("Numar generatii:", NUMAR_GENERATII)
print("Rata incrucisare:", RATA_INCRUCISARE)
print("Rata mutatie:", RATA_MUTATIE)
print()

X_antrenare, X_test, y_antrenare, y_test = pregatireDate()

medii = calculeazaMedii(X_antrenare)
deviatii = calculeazaDeviatiiStd(X_antrenare, medii)

X_antrenare = standardizareDate(X_antrenare, medii, deviatii)
X_test = standardizareDate(X_test, medii, deviatii)

problema = ReteaNeuronala(X_antrenare, y_antrenare)

ea = EvolutionaryAlgorithm()

best = ea.solve(
    problema,
    population_size=DIMENSIUNE_POPULATIE,
    max_generations=NUMAR_GENERATII,
    crossover_rate=RATA_INCRUCISARE,
    mutation_rate=RATA_MUTATIE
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


afiseazaRezultate("REZULTATE PE MULTIMEA DE ANTRENARE", X_antrenare, y_antrenare, ponderi, bias)


afiseazaRezultate("REZULTATE PE MULTIMEA DE TEST", X_test, y_test, ponderi, bias)


deseneazaGrafic(ea.istoric_best, ea.istoric_medie, "grafic_fitness.png")
print()


sys.stdout = terminal
fisier_rezultate.close()

