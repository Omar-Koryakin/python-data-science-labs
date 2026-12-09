# PCA Data Preprocessing

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Your PCA and the intrinsic dimensionality

Open lab.ipynb and run the first cell. Write my_pca, which centres the data and runs the SVD, then intrinsic_dimension, which counts the components needed to keep a wanted share of the variance. Run the check cells.

### 2. The independent features and the reduced data

Write independent_features, which counts the eigenvalues that are not zero, find out how many of the 15 wine columns are really independent, then write reduce to project the data on the first k components. Run the check cells.

### 3. Your turn: does the reduced data still predict the wine?

Reduce the wine table to keep 90 percent of the variance. Train a KNN classifier on the full table and another on the reduced table, and measure the accuracy of both on the same test wines. Run the check cells.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
