# The Decision Tree ID3 algorithm from scratch Part 1

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Cut the fruit on a number

Open lab.ipynb and run the first cell. Write partition_classes for numbers: loop over the chosen column, send every row whose value is less than or equal to the split value to the left lists and the others to the right lists, and return x_left, x_right, y_left and y_right. Then cut the fruit table on weight.

### 2. Cut the fruit on a word

A colour cannot be less than or equal to something, so for a word the test is equality. Use isinstance to tell the two cases apart and write the function again so it works for both, then cut the fruit on the colour red and read the labels on each side.

### 3. Your turn: cut twice

Cut the fruit on weight 140, then take the left group and cut it again on the colour red. Give the labels of the two new groups, and the share of the light red fruit that was sold on the first day.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
