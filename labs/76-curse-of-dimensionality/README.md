# Curse of dimensionality

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The length of the box

Open lab.ipynb and run the first cell. Put 2, 10, 100 and 1000 dimensions into the formula L equals (k over n) to the power one over d for a data set of 2000 samples, and read the share of the space you would have to search.

### 2. How many samples do you need?

Turn the formula around to find how many samples you need so that the box uses only half of every side, for 2, 10 and 20 dimensions. Notice how fast the number grows each time you add dimensions.

### 3. Your turn: see it on random points

Make random points in 2, 10, 100 and 1000 dimensions and measure the distance from one query point to all of them. Compute nearest divided by farthest and see the ratio move towards 1 as the dimensions grow.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
