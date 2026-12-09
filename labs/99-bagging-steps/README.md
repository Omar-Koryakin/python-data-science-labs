# What is Bagging?

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Bootstrapped sets and one tree each

Open lab.ipynb and run the first cell. Make 15 bootstrapped training sets as lists of row numbers drawn with replacement, then train one decision tree on each set and test the first tree.

### 2. Combine the trees

Let every tree predict the test points, put the predictions in one table, and take the average of each column to get the vote of the ensemble. Measure the accuracy of that vote.

### 3. Your turn: is a crowd better than one tree?

Work out the average accuracy of the 15 single trees and the accuracy of a vote of only 5 trees. Compare them with the full ensemble and see why many different trees give a steadier answer.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
