# Plot the Important Features

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The importance table

Open lab.ipynb and run the first cell, which trains a tree on the wine data. Put the feature names and clf.feature_importances_ in a table, sort it from the most to the least important, then check that the importances add up to one and count the measurements the tree never used.

### 2. The best few

List the three most important measurements, draw the best five with a seaborn barplot and work out how much of the total importance the best three hold.

### 3. Your turn: a smaller model

Train new trees using only the three best measurements, and then only the single best one, and compare their test accuracy with the tree that used all thirteen.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
