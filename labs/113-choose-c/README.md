# C hyper-parameter

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. One value of C

Open lab.ipynb and run the first cell. Use cross_val_score with five folds to measure the validation accuracy of an rbf SVM with C equal to 1 on the noisy half moons.

### 2. All the values of C

Repeat the measurement for C equal to 0.01, 0.1, 1, 10 and 100, keep the averages in a dictionary and pick the C with the best validation accuracy.

### 3. Your turn: the test set and the support vectors

Fit the model with your best C on the whole training set and measure it on the test points. Then count the support vectors for a very small and a very big C.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
