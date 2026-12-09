# Random Forests Hyper-Parameters

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The out-of-bag score and warm start

Open lab.ipynb and run the first cell. Fit a forest with oob_score switched on and read its out-of-bag score. Then use warm_start to grow a forest from 10 to 30 trees without starting again.

### 2. Tune the forest with a grid

Use GridSearchCV with three cross-validation folds to try the number of trees, the depth and max_features together, and find the best settings and the best score.

### 3. Your turn: a smaller sample per tree

Set max_samples to 0.5 so each tree draws fewer rows and read the out-of-bag score. Then test the best forest from your search on the test wines.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
