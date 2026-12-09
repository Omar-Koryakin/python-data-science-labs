# Pruning

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 25 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The full tree and its pruning path

Open lab.ipynb and run the first cell. Grow a tree with no limits and look at its accuracy on the training and test data and its number of leaves. Then ask it for its cost complexity pruning path and keep the alphas, leaving out the last one.

### 2. One tree for each alpha

Grow a tree for every alpha with the ccp_alpha setting, collect the number of leaves and the training and test accuracy of each, plot the two accuracy lines and find the smallest tree.

### 3. Your turn: the simplest good tree

Find the best test accuracy, choose the largest alpha that reaches it, and work out how many leaves pruning removed and how much the test accuracy improved over the full tree.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
