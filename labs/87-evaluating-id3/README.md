# Evaluating our ID3 implementation

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 25 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The evaluation function

Open lab.ipynb and run the first cell: your MyDecisionTree class is ready in helpers.py. Write decision_tree_evaluation, which predicts every row, builds a list of True and False with a list comprehension and returns the share of True values. Test it on a tiny tree.

### 2. Prepare the training and test data

Load the training sample, drop fnlwgt, split off the label and encode it with LabelEncoder. Then do the same for the test file, which also needs its first row dropped and its age column turned into numbers.

### 3. Your turn: how deep?

Grow four trees with max_depth 1, 2, 3 and 4, measure each on the test data and store the accuracies in a dictionary. Then find the accuracy of always guessing the most common label and list the depths that beat it.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
