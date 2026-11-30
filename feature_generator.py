import csv
from collections import Counter

#Add Common Tagalog Adjacent Consonants Here
commonTagalogBigrams = ["ts", "ng"]
vowels = "aeiou"
consonants = "bcdfghjklmnpqrstvwxyz"

def nGramGenerator(word):
    result = {}
    for n in range(1, 6):
        #pads the string for boundary n-grams
        padded = "_" * (n - 1) + word + "_" * (n - 1)
        #list comprehension to get n length ngrams (safe because padded, so it doesn't go over the edge of the string)
        result[n] = [padded[i:i + n] for i in range(len(padded) - n + 1)]
    return result

# Counts adjacent consonants via bigrams, excludes common tagalog pairs.
def countAdjacentConsonants(bigrams):
    count = 0
    for bigram in bigrams:
        if bigram in commonTagalogBigrams:
            continue

        if bigram[0] in consonants and bigram[1] in consonants:
            count += 1

    return count

def processFinalDataset():
    with open('final_dataset.csv','r', encoding="utf-8", newline='') as source:
        with open('featured_dataset.csv', 'w', encoding="utf-8", newline='') as output:
            reader = csv.reader(source)
            writer = csv.writer(output)

            # Skips header row
            next(reader)

            #For testing, break out of reading rows after 10 words
            count = 0

            for row in reader:
                #row[0] = sentence_id, row[1] = word_id, row[2] = word, row[3-5] = group 1-3 label
                word = row[2]
                labels = [row[3], row[4], row[5]]
                labelsCount = Counter(labels)
                finalLabel = "OTH"
                if (labelsCount["FIL"] >= 2):
                    finalLabel = "Fil"
                elif (labelsCount["ENG"] >= 2):
                    finalLabel = ["ENG"]

                #Process Features
                nGramDict = nGramGenerator(word)
                adjacentConsonants = countAdjacentConsonants(word[2])


                count += 1
                if (count >= 10):
                    break
                #output format: word, features..., label (FIL, ENG, OTH)