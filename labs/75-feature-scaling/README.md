# Feature scaling in KNN

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Look at the ranges

Open lab.ipynb and run the first cell. Work out the range of every wine measurement (largest minus smallest), find the measurement with the biggest range and see how many times bigger it is than the smallest one.

### 2. Before and after standardising

Train a KNN on the raw wine numbers and measure the test accuracy. Then standardise every measurement with the training mean and standard deviation, train the same KNN again and compare the two accuracies.

### 3. Your turn: min-max scaling

Scale a second way: subtract the training minimum and divide by the training range. Train a KNN with 7 neighbours, give the test accuracy, and find the largest value in the scaled test set to see why it can go above 1.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
