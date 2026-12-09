# AdaBoost Part 2

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Alpha and the new sample weights, by hand

Open lab.ipynb and run the first cell. Write the alpha formula as a function, work out the error of a stump on ten samples, and update the sample weights: up for the wrong samples, down for the right ones.

### 2. One stump against 50 boosted stumps

Train a single decision stump with max_depth equal to 1 on the breast scans, then boost 50 stumps with AdaBoostClassifier. Compare their test accuracy.

### 3. Your turn: watch the boosting grow

Use staged_score to see the test accuracy after 1, 10 and 50 stumps. Then take the error of the first stump from the fitted model and turn it into an alpha with your own function.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
