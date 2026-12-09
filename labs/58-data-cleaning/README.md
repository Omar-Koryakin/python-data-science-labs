# Data Cleaning

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Duplicates and useless columns

Run the first cell to load a messy table of rented flats. Remove the rows that appear twice with drop_duplicates, then drop the columns that cannot help a model. Run the check cell under each answer.

### 2. Same word, different spelling

The heating column names the same kind of heating in several ways, like Gas and gas. Clean the text with str.strip and str.lower, then merge the last variant with replace. Run the check cell under each answer.

### 3. Your turn: the missing rents

Count the missing rents, fill the gaps with the median, and compare what dropping the missing rows and filling them does to the mean. You get less help here.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
