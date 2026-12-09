# EDA on Adult Dataset

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Load the file and name the columns

Open lab.ipynb and run the first cell. The sample file has no header row, so load it with pd.read_csv using header=None and the list of names, once with names= and once by assigning data.columns. Run the check cell under each one.

### 2. Look at the data and check the balance

Use describe and info to count the numeric and the text columns. Then count the people in each income group with value_counts, draw a countplot, and work out the share of the big earners and the accuracy of a model that always guesses the most common label.

### 3. Your turn: clean the test file

Load data/adult_test_sample.csv, which has a note in its first line, ages stored as text and labels that end with a dot. Fix all three, then work out the share of people earning more than 50K and how many people have a question mark as workclass.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
