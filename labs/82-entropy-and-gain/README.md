# What is Entropy and Information Gain

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Entropy of a list of labels

Open lab.ipynb and run the first cell. Write the function entropy, which counts the labels with np.unique, turns the counts into probabilities and returns minus the sum of p times log2 of p. Then use it on a fair coin, a loaded coin and a two headed coin.

### 2. Information gain of a question

Write the function information_gain, which takes the labels before a split and a list with the labels of each group after it, and returns the entropy before minus the weighted entropy after. Try it on a small example and run the check cell.

### 3. Your turn: which question first

A small table has twelve shoppers, three yes or no questions and the answer bought. Work out the information gain of each question, put the three gains in a dictionary and name the question a decision tree would ask first.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
