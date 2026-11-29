import csv

with open('final_dataset.csv','r', encoding="utf-8", newline='') as source:
    reader = csv.reader(source)

    # Skips header row
    next(reader)

    for row in reader:
        #row[0] = sentence_id, row[1] = word_id, row[2] = word, row[3-5] = group 1-3 label
        pass