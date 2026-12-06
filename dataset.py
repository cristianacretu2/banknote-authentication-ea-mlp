
import csv
import math
import random

def citireDate():
    X = []
    y = []

    with open("data/data_banknote_authentication.txt", "r") as fisier:
        reader = csv.reader(fisier)

        for linie in reader:
            X.append([
                float(linie[0]),
                float(linie[1]),
                float(linie[2]),
                float(linie[3])
            ])

            y.append(int(linie[4]))

    return X, y


def pregatireDate():
    X, y = citireDate()

    date = list(zip(X, y)) #combina fiecare element din X cu elementul corespunzator din y, pt a le amesteca
    random.seed(1) #ne va permitem sa obtinem mereu aceasi ordine a datelor 
    random.shuffle(date) #amesteca datele pt ca modelul sa nu invete o anumita ordine

    X = []
    y = []
    for element in date:
        X.append(element[0])
        y.append(element[1]) #separam din nou datele

    limita = int(len(X) * 0.8) #utilizeza primele 80% elem pt invatare si 20% pt testare

    #datele de antrenare
    X_antrenare = X[:limita]
    y_antrenare = y[:limita]

    #datele de test
    X_test = X[limita:]
    y_test = y[limita:]

    return X_antrenare, X_test, y_antrenare, y_test

def calculeazaMedii(X): #calculeaza media fiecarei caracteristici, din cele 4
    medii = []
    for caract in range(4):
        suma = 0
        for i in X:
            suma+=i[caract]
        
        media = suma/len(X)
        medii.append(media)
    return medii

def calculeazaDeviatiiStd(X, medii):
    deviatii = []
    for caract in range(4):
        suma = 0
        for i in X:
            suma+=(i[caract]-medii[caract]) ** 2
        varianta = suma/len(X)
        deviatia = math.sqrt(varianta)
        deviatii.append(deviatia)
    return deviatii

def standardizareDate(X, medii, deviatii):
    X_standardizat = []
    for i in X:
        val_noi = []
        for caract in range(4):
            val = (i[caract]-medii[caract])/deviatii[caract]
            val_noi.append(val)
        X_standardizat.append(val_noi)
    return X_standardizat


if __name__ == "__main__":
    X_antrenare, X_test, y_antrenare, y_test = pregatireDate()

    print("Date antrenare:", len(X_antrenare))
    print("Date test:", len(X_test))

    print("X[0] nestandardizat:", X_antrenare[0])

    medii = calculeazaMedii(X_antrenare)
    print("Medii:", medii)

    deviatii = calculeazaDeviatiiStd(X_antrenare, medii)
    print("Deviatii standard:", deviatii)

    X_antrenare = standardizareDate(X_antrenare, medii, deviatii)
    X_test = standardizareDate(X_test, medii, deviatii)
    print("X[0] standardizat:", X_antrenare[0])