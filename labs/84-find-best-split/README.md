# The Decision Tree ID3 algorithm from scratch Part 2

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Try every value of a column

Open lab.ipynb and run the first cell: entropy, information_gain and partition_classes are ready in helpers.py. Write find_best_split, which loops over the unique values of one column, cuts with partition_classes, measures the information gain and keeps the best value. Then try it on the table of flats.

### 2. A column of words

Use the same function on the district column, which holds words, and then compare all three columns to see which one has the best gain.

### 3. Your turn: real measurements

Load the first 120 tumour samples from scikit-learn, find the best split of each of three measurements, store the value and gain of each in a dictionary and name the measurement that separates the two classes best.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
