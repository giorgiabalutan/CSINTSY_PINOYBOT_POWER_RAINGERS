import csv
from collections import Counter

def processFinalDataset():
    with open('final_dataset.csv','r', encoding="utf-8", newline='') as source:
        with open('featured_dataset.csv', 'w', encoding="utf-8", newline='') as output:
            reader = csv.reader(source)
            writer = csv.writer(output)

            # Skips header row
            next(reader)

            for row in reader:
                #row[0] = sentence_id, row[1] = word_id, row[2] = word, row[3-5] = group 1-3 label
                word = row[1]
                labels = [row[3], row[4], row[5]]
                labelsCount = Counter(labels)
                finalLabel = "OTH"
                if (labelsCount["FIL"] >= 2):
                    finalLabel = "Fil"
                elif (labelsCount["ENG"] >= 2):
                    finalLabel = ["ENG"]

                #Process Features



                #output format: word, features..., label (FIL, ENG, OTH)