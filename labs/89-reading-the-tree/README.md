# Visualizing the tree

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The tree as a graph in text form

Open lab.ipynb and run the first cell. Collect the feature names, train a decision tree with the entropy criterion and a maximum depth of 2, then call export_graphviz with out_file=None to get the graph as text and find its root node.

### 2. Read the rules

Use export_text to print the same tree as indented rules. Read the first question, the number in it, count the leaves and ask the tree about the first test sample.

### 3. Your turn: a deeper tree

Grow a deeper tree with the gini criterion and a maximum depth of 3, read its rules, name its first question and count its leaves, then measure its accuracy on the test samples.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
