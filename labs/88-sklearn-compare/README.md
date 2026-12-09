# Compare with Sklearn implementation

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Turn the words into columns

Open lab.ipynb and run the first cell. Use pd.get_dummies on the training and the test table, count the columns of each and use set subtraction on the column names to find which columns exist in only one of them.

### 2. Make the tables match, then train

Drop the columns that are missing on the other side from each table, check that both now have the same columns, then train scikit-learn's DecisionTreeClassifier with the entropy criterion and a maximum depth of 3 and measure its accuracy.

### 3. Your turn: five depths

Train trees with a maximum depth of 2, 3, 4, 5 and 6, store the accuracies in a dictionary, name the best depth and compare it with the accuracy of always guessing the most common label.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
