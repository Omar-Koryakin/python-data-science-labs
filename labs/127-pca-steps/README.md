# PCA Algorithm Steps (Mathematics)

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Centre the data and build the covariance matrix

Open lab.ipynb and run the first cell. For a small table of eight plants, compute the mean of each feature, subtract it from every row to centre the data, and build the covariance matrix with A.T @ A. Run the check cell under each step.

### 2. Eigenvalues and eigenvectors

Use np.linalg.eigh to find the eigenvalues and eigenvectors of your covariance matrix. Sort them from the largest eigenvalue to the smallest, then work out how much of the variance each component keeps. Run the check cells.

### 3. Your turn: the same steps on the iris flowers

Repeat all the steps on the 150 iris flowers without a template. Find how many components keep at least 95 percent of the variance, then project the flowers onto those components. Run the check cells to see if you match.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
