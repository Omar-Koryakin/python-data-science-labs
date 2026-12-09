# Out-of-Bag Error (OOB Error)

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The rows a tree never saw

Open lab.ipynb and run the first cell. Twelve trees are already trained on bootstrapped samples. Find the out-of-bag rows of each tree, measure what share of the rows that is, and test the first tree on its own out-of-bag rows.

### 2. The out-of-bag accuracy of the whole ensemble

Collect for every training row the votes of only those trees that did not see it, take the majority vote of each row, and compute the out-of-bag accuracy of the ensemble.

### 3. Your turn: is the out-of-bag score honest?

Let all twelve trees vote on the real test set and compare the test accuracy with your out-of-bag accuracy. The lesson says no separate validation set is needed: see how close the two numbers are.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
