import csv
from collections import Counter

# python3 feature_generator.py

# Add Common Tagalog Bigrams here.
commonTagalogBigrams = ["ng", "ts", "ks"]
VOWELS = "aeiou"
CONSONANTS = "bcdfghjklmnpqrstvwxyz"

UNLAPI = ["ika","ipag","ma","mag","maka","maki","mang","na","nag","naka","nakapag",
          "naki","nang","pa","pag","paki","pang","pinag","taga"]
GITLAPI = ["in","um"]
HULAPI = ["an","han","hin","in"] 
def panlapiCount(word):
    trimmed = word.lower().replace("-","")

    unlapi = sum(1 for prefix in UNLAPI if trimmed.startswith(prefix))

    gitlapi = 0
    for infix in GITLAPI:
        if trimmed[1:1+len(infix)] == infix and trimmed[0] not in VOWELS:
            gitlapi += 1
        elif trimmed.startswith(infix) and trimmed[0] in VOWELS:
            gitlapi += 1

    hulapi = sum(1 for suffix in HULAPI if trimmed.endswith(suffix))

    return [unlapi,gitlapi,hulapi]

def nGramGenerator(word):
    result = {}
    for n in range(1, 6):
        #pads the string for boundary n-grams
        padded = "_" * (n - 1) + word + "_" * (n - 1)
        #list comprehension to get n length ngrams (safe because padded, so it doesn't go over the edge of the string)
        result[n] = [padded[i:i + n] for i in range(len(padded) - n + 1)]
    return result

def vowel_consonant_ngrams(word):
    VCPattern = "".join("V" if char in VOWELS else "C" for char in word.lower())
    return(nGramGenerator(VCPattern))

def checkOneChar(OneNGramArray):
    if len(OneNGramArray) == 1:
        return True
    return False

def letterFrequency(unigram):
    counts = Counter(char.lower() for char in unigram)

    return [counts[letter] for letter in "abcdefghijklmnopqrstuvwxyz"]


#Edit when finished:
# Current features here are:
# One char, Capitalized, Vowel_Consonant Ratio
# Counts adjacent consonants via bigrams, excludes common tagalog pairs.
# Panlapi hit count
def countAdjacentConsonants(bigrams):
    count = 0
    for bigram in bigrams:
        if bigram in commonTagalogBigrams:
            continue

        if bigram[0] in CONSONANTS and bigram[1] in CONSONANTS:
            count += 1

    return count

def processFinalDataset():
    with open('final_dataset.csv','r', encoding="utf-8", newline='') as source:
        with open('featured_dataset.csv', 'w', encoding="utf-8", newline='') as output:
            reader = csv.reader(source)
            writer = csv.writer(output)
            letterHeaders = [ch for ch in "abcdefghijklmnopqrstuvwxyz"]
            panlapi_hit_countHeaders = ["unlapi_cnt","gitlapi_cnt","hulapi_cnt"]
            header = [
                "word",
                "adjacent_consonants",
                "is_one_char",
                "is_cap",
                "vc_ratio",
                *panlapi_hit_countHeaders,
                *letterHeaders,
                "prev_eng",
                "prev_fil",
                "prev_oth",
                "label",
            ]
            writer.writerow(header)
            # Skips header row
            next(reader)

            #For testing, break out of reading rows after 10 words
            # count = 0
            
            table = []

            PrevSentenceID = -1
            PrevEng = 0
            PrevFil = 0
            PrevOth = 0
            for row in reader:
                #row[0] = sentence_id, row[1] = word_id, row[2] = word, row[3-5] = group 1-3 label
                word = row[2]
                labels = [row[3], row[4], row[5]]
                labelsCount = Counter(labels)
                finalLabel = "OTH"
                if (labelsCount["FIL"] >= 2):
                    finalLabel = "FIL"
                elif (labelsCount["ENG"] >= 2):
                    finalLabel = "ENG"

                #Process Features
                nGramDict = nGramGenerator(word)
                letterCounts = letterFrequency(nGramDict[1])
                adjacentConsonants = countAdjacentConsonants(nGramDict[2])

                
                #If one character only
                isOneChar = checkOneChar(nGramDict[1])
                
                #If capitalized
                isCap = nGramDict[1][0].isupper()
                
                #Process vowel_consonant ratio
                VCGramDict = vowel_consonant_ngrams(word)
                vowelCount = 0
                consonantCount = 0
                for c in VCGramDict[1]:
                    if c == "V":
                        vowelCount += 1
                    else:
                        consonantCount += 1

                if consonantCount > 0:
                    vcRatio = round(vowelCount / consonantCount, 2)
                else: vcRatio = 1

                #Palapi hit count
                panlapiHitCount = panlapiCount(word)

                # count += 1
                # if (count >= 50):
                #     break
                
                if PrevSentenceID != row[0]:
                    PrevEng = 0
                    PrevFil = 0
                    PrevOth = 0
                
                #output format: word, features..., label (FIL, ENG, OTH)
                # added * to separate letterCounts into indiv columns instead of having all in one cell
                completeRow = [word, adjacentConsonants, isOneChar, isCap, vcRatio, *panlapiHitCount, *letterCounts, PrevEng, PrevFil, PrevOth, finalLabel]
                writer.writerow(completeRow)

                #Previous Context Tracker:
                if finalLabel == "ENG":
                    PrevEng += 1
                elif finalLabel == "FIL":
                    PrevFil += 1
                else:
                    PrevOth += 1
                
                PrevSentenceID = row[0]
                
def processWordList(tokens):
    rows = []
    for t in tokens:
        #Process Features
        nGramDict = nGramGenerator(t)
        letterCounts = letterFrequency(nGramDict[1])
        adjacentConsonants = countAdjacentConsonants(nGramDict[2])
        
        #If one character only
        isOneChar = checkOneChar(nGramDict[1])
        
        #If capitalized
        isCap = nGramDict[1][0].isupper()
                
        #Process vowel_consonant ratio
        VCGramDict = vowel_consonant_ngrams(1)
        vowelCount = 0
        consonantCount = 0
        for c in VCGramDict[1]:
            if c == "V":
                vowelCount += 1
            else:
                consonantCount += 1

        if consonantCount > 0:
            vcRatio = round(vowelCount / consonantCount, 2)
        else: vcRatio = 1

        #Palapi hit count
        panlapiHitCount = panlapiCount(t)
        rows.append([adjacentConsonants,isOneChar,isCap,vcRatio,*panlapiHitCount,*letterCounts])
    return rows

processFinalDataset()