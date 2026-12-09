# Compare with sklearn implementation

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Turn the text columns into numbers

Open lab.ipynb and run the first cell. Use get_dummies on the training and the test table, find the column that only the training table has, and give the test table the same columns with reindex.

### 2. The forest in three lines

Create a RandomForestClassifier with 100 trees, fit it on the encoded training customers, and measure its accuracy on the encoded test customers.

### 3. Your turn: forest against one tree

Train one decision tree on the same data and compare its test accuracy with the forest. Then use the feature importances of the forest to find the column that matters most.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
