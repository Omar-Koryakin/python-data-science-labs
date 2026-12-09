# ID3 - Putting Everything Together

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 25 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The majority label and the question text

Open lab.ipynb and run the first cell: all your earlier functions are ready in helpers.py. Write majority_label, which returns the most common label when a node stops growing, and make_question, which writes the question of a node as text.

### 2. Fit: the recursive part

Fill in the fit method of MyDecisionTree: stop when all labels are equal or the depth is reached, otherwise find the best column and value, cut with partition_classes and call fit again on the two parts. Store each node as a dictionary and read the tree you grew.

### 3. Your turn: predict

Write predict, which walks down the dictionary one question at a time until it reaches an answer. Then measure how many of the applicants your tree labels correctly and ask it about a new applicant.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
