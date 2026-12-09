# EDA on Iris Dataset

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Load the wines and read the summary

Open lab.ipynb and run the first cell. Build a pandas table from the wine data and its target, look at its shape, read the summary from describe() and count the wines of each class with a mapping dictionary. Run each check cell after your answer.

### 2. X, y and the train and test split

Split the table into X and y with iloc, then use train_test_split with test_size 0.2, shuffle on and random_state 7. Turn the four pieces into numpy arrays and check the sizes and the first training row.

### 3. Your turn: normalise the wines

Create a Normalizer, fit it on the training data only and use it to transform both the training set and the test set. Then find which column has the biggest average after normalising. Run the check cells to see whether you match.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
