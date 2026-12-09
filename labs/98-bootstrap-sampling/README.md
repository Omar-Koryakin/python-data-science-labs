# What is Bootstrap Sampling?

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. One bootstrap sample

Open lab.ipynb and run the first cell. Draw one bootstrap sample from twelve heights, with replacement and with the same size as the original, then count how many different heights it holds and how many were left out.

### 2. Many samples and their means

Repeat the draw 1,000 times, keep the mean of every bootstrap sample, and look at the average and the spread of those means. Run the check cells to compare with the right numbers.

### 3. Your turn: how much is left out?

Draw a bootstrap sample of 1,000 row numbers and find the share of rows that were never drawn. Then use the percentiles of your 1,000 bootstrap means to see the middle 95 percent of them.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
