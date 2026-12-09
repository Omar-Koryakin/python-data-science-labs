# What is Ensemble Learning?

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The formula on paper

Open lab.ipynb and run the first cell. Five forecasters are right 60, 65, 70, 70 and 75 percent of the days. Work out each error, then use the formula from the lesson: one minus the product of the errors.

### 2. Test the formula with simulated days

Simulate 10,000 days with a random generator, count the days when at least one forecaster is right, and compare with the formula. Then count the days when the majority vote of the five is right.

### 3. Your turn: forecasters who copy each other

Let two forecasters copy a third one, measure the majority vote again and compare it with the third forecaster alone. See why the lesson says the models must not be independent copies of each other.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
