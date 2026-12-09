# SVM intuition

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The support vectors decide

Open lab.ipynb and run the first cell. Fit a linear SVM on two groups of points, count its support vectors, and check that a model trained on the support vectors alone finds the same line.

### 2. When a line is not enough

Fit a linear SVM on a ring of points around a centre and see that it fails. Then add the new feature z equal to x squared plus y squared and fit a linear SVM on three columns.

### 3. Your turn: why did it work?

Compare the average z of the two classes to see why a flat cut works, then let an rbf kernel do the same job without adding any column yourself.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
