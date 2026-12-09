# Implementing Random Forests from scratch Part 1

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 25 to 35 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The bootstrap of rows and features

Open lab.ipynb and run the first cell. Write the bootstrapping function: row numbers drawn with replacement and a random subset of the feature numbers without repeats. Run the check cell under it.

### 2. Grow the forest and remember the out-of-bag rows

Write fit_forest: for every tree call bootstrapping, train a decision tree on its rows and features, and store the trees, rows, features and out-of-bag rows in a dictionary of four lists.

### 3. Your turn: vote and out-of-bag score

Write predict_forest, the majority vote of all trees with their own features, and oob_score, the accuracy on the rows each tree did not see. Then measure the forest on the test scans.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
