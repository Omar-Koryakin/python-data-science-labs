# The Decision Tree ID3 algorithm from scratch Part 3

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Find the best column

Open lab.ipynb and run the first cell: your earlier functions are ready in helpers.py. Write find_best_feature, which loops over every column, asks find_best_split for its best cut and keeps the column with the highest information gain, then try it on a small table of students.

### 2. Two kinds of wine

Load the wines of class 0 and class 1 from scikit-learn with four measurements, call your function and find which measurement and which value separate the two kinds of wine best. Give the name of that measurement.

### 3. Your turn: the second best

Remove the best column with np.delete, call your function on what is left and name the column it picks next. Then work out how much better the best column is than the second best.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
