# Implementing Random Forests from scratch Part 2

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Fit and score one forest

Open lab.ipynb and run the first cell. Create the forest from the forest.py file with 10 trees, fit it on the training scans, measure its test accuracy and read its out-of-bag score. Run the check cells.

### 2. More trees

Repeat the experiment with 1, 5 and 25 trees and collect the test accuracy and the out-of-bag score of each forest in dictionaries. Compare how the numbers change with the number of trees.

### 3. Your turn: how many features per tree?

Keep 25 trees and change max_features to 0.3, 0.6 and 1.0. Measure the test accuracy of each forest and find the best value.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
