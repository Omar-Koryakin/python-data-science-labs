# Kernel Trick

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The kernel in one step

Open lab.ipynb and run the first cell. Compute the polynomial kernel of two points as the lesson did: the dot product, plus one, to the power p. Do it for the degrees 1, 2 and 3.

### 2. The long way round

Write the function that moves a point into the bigger feature space, take the dot product of two moved points, and see that it equals the kernel value computed in one cheap step.

### 3. Your turn: how big does the long way get?

Count how many features the long way needs for a polynomial of degree 5 on a 16 by 16 image, and check the counting formula on a small case with PolynomialFeatures.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
