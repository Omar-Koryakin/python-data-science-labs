# SVM - Kernel Types

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The similarity to a landmark

Open lab.ipynb and run the first cell. Compute the rbf similarity of a point to a landmark for three values of gamma, then for points at growing distance, and see how fast the similarity falls.

### 2. The kernel as a function

Write the rbf kernel as a function that fills a table of similarities between two sets of points, and check it against scikit-learn. Then compute a polynomial kernel with the scikit-learn function.

### 3. Your turn: four kernels and the gamma of rbf

Compare the linear, polynomial, rbf and sigmoid kernels on noisy half moons. Then raise the gamma of the rbf kernel from 0.1 to 100 and compare the training and the test accuracy.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
