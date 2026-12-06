import math
import random

def ReLu(x):
    return max(0,x)

def sigmoid(x):
    return 1/(1+math.exp(-x))

def calculeazaNeuron(intrari, ponderi, bias, functieActivare):
    suma = 0
    for i in range(len(intrari)):
        suma += intrari[i]*ponderi[i]
    suma += bias
    rezultat = functieActivare(suma)

    return rezultat

def calculeazaStrat(intrari, ponderi, biasuri, functieActivare):
    rezultate = []
    for i in range(len(ponderi)):
        rezultat = calculeazaNeuron(intrari,ponderi[i],biasuri[i],functieActivare)
        rezultate.append(rezultat)
    
    return rezultate

def calculeazaRetea(intrari, ponderi, biasuri):
    strat1 = calculeazaStrat(intrari,ponderi[0],biasuri[0],ReLu)

    strat2 = calculeazaStrat(strat1,ponderi[1],biasuri[1],ReLu)

    stratIesire = calculeazaStrat(strat2,ponderi[2],biasuri[2],sigmoid)

    return stratIesire[0]

def generare_ponderi_biasuri():
    ponderi = [
        [[random.uniform(-1, 1) for i in range(4)] for j in range(8)],
        [[random.uniform(-1, 1) for i in range(8)] for j in range(4)],
        [[random.uniform(-1, 1) for i in range(4)]]
    ]

    biasuri = [
        [random.uniform(-1, 1) for i in range(8)],
        [random.uniform(-1, 1) for i in range(4)],
        [random.uniform(-1, 1)]
    ]

    return ponderi, biasuri