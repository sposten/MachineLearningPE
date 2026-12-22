# The "Pro Enough" Guide to Machine Learning Fundamentals

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! Machine learning has a reputation problem in both directions. Half the internet says it's magic, the other half says it's three lines of Python. Both are a little bit right. Fitting a model really does take three lines. Knowing whether to believe it takes the rest of this guide.

This is for students, engineers and curious spreadsheet people who can read some Python and want to understand what's going on: how a computer learns a rule from examples, how to tell a good rule from a lucky one, and how to put one to work without embarrassing yourself. You don't need a PhD or a graphics card. You need to be **Pro Enough**: able to frame a problem, build an honest baseline, train a sensible model, measure it in terms somebody cares about, and smell when the result is too good to be true. That last skill is the one people get paid for.

**Part 1** covers what machine learning is, when to skip it, and the habits that keep you honest: splits, leakage and baselines. **Part 2** builds the classic models, several of them from scratch. **Part 3** is the everyday toolbelt: features, metrics, calibration, tuning, clustering and friends. **Part 4** is one running project: a small water utility, **Cedar Hollow Water**, wants to know which of its 240 pumps need a visit this month. You'll build the model, get a suspiciously wonderful score, find out why, fix it, and ship something that holds up. **Part 5** builds a neural network in plain NumPy, repeats it in PyTorch, and walks up to the door of modern AI. **Part 6** is the real world: explaining models, fairness and law, deployment, and a playbook for the model that was great in the notebook and useless in real life. The appendices are a cheat sheet, a glossary, a reading list, and answers to the exercises.

This guide is the step *before* *The "Pro Enough" Guide to Building LLMs*. If you want to build a chatbot from the inside, start here, then go there.

**What you should know first:** basic Python (*The "Pro Enough" Guide to Python* covers it) and high-school algebra. Slopes, averages and a little probability help. When we lean on calculus, linear algebra or statistics, I'll recap in a sentence and point to the sibling guide.

**What was tested:** every Python listing here was run on an Apple silicon Mac in December 2026, and the output shown is what it printed. The pump data is invented, on purpose, so we can check the model against the truth. LightGBM, cloud services and NVIDIA hardware are described but weren't run.

*Last updated: December 2026. The ideas here age slowly. Library versions, default settings and AI law don't, so double-check those three against the official sources.*

---

## Part 1: Foundations: Learning From Examples, Honestly

<style>p:has(> img:only-child) { break-after: avoid; } .mermaid-figure:has(+ p > em:first-child) { break-after: avoid; }</style>

### 1. What Machine Learning Is (And the 90-Second History Lesson)

In ordinary programming you write the rule and the computer applies it: *if vibration is over 7, raise an alarm*. In **machine learning** (ML) you supply examples with known answers, and the computer finds the rule: *here are 10,000 readings and which pumps broke; you work out what matters*.

That's the whole trade. You stop writing rules and start collecting examples. It's a great trade when the rule is hard to write down (what does a handwritten 7 look like, in code?) and you have plenty of examples. It's a bad trade when the rule is easy to write or the examples are few.

A trained **model** is just a function with adjustable numbers inside, called **parameters**. **Training** means adjusting those numbers until the function's answers on known examples are close to the truth. **Inference** means using it on something new. The goal is never to do well on the examples you already have. It's to do well on the next one, which is called **generalization**, and it's the theme of this entire guide.

#### The Family Tree

```mermaid
flowchart TD
    ML["Machine learning"] --> S["Supervised:<br/>examples with answers"]
    ML --> U["Unsupervised:<br/>examples, no answers"]
    ML --> R["Reinforcement:<br/>try things, get rewards"]
    S --> C["Classification:<br/>which category?"]
    S --> G["Regression:<br/>what number?"]
    U --> K["Clustering,<br/>dimension reduction,<br/>anomaly detection"]
```

*Figure 1. The three broad families. Most paid ML work is the left branch.*

- **Supervised learning** has **labels**, the known answers. If the answer is a category (spam or not, digit 0 to 9) it's **classification**. If it's a number (price, temperature, days until failure) it's **regression**.
- **Unsupervised learning** has no labels. You're looking for structure: groups, outliers, a simpler way to view the data.
- **Reinforcement learning** learns by acting and getting a score. Section 37 has a small one.

There's also **self-supervised learning**, where the data supplies its own labels: hide the next word, predict it, repeat. That trick, at enormous scale, is how large language models are pretrained.

And the words people mix up: **artificial intelligence** is the broad ambition, machine learning is the approach that currently works best for a lot of it, and **deep learning** is machine learning with many-layered neural networks.

#### The 90-Second Origin Story

1. **1805: the first "training run."** Adrien-Marie Legendre published least squares, a method for fitting a line to messy observations. It's still in this guide, in Section 8.
2. **1950s: machines that learn.** Arthur Samuel at IBM wrote a checkers program that improved with play and put "machine learning" in the title of a 1959 paper. Frank Rosenblatt's **perceptron** (1958) learned simple categories from examples.
3. **1969: cold water.** Marvin Minsky and Seymour Papert's book *Perceptrons* showed what a single layer can't do. Interest in neural networks cooled for years.
4. **1986: many layers.** David Rumelhart, Geoffrey Hinton and Ronald Williams popularized **backpropagation**, a practical way to train networks with hidden layers. Others had worked out versions of it earlier.
5. **1990s and 2000s: the statistical era.** Support vector machines, random forests (Leo Breiman, 2001) and gradient boosting (Jerome Friedman, 2001) became the tools that solved real business problems. They still do.
6. **2012: deep learning lands.** A network called AlexNet won the ImageNet image-recognition contest by a wide margin, helped by lots of labeled pictures and gaming graphics cards.
7. **2017 to now: attention.** The transformer architecture arrived in 2017, and language models built on it took over the headlines. Under the hood they use the same loop you'll write by hand in Section 32.

Notice how much of the progress was more data and faster hardware meeting old ideas. That's good news for you. The fundamentals keep their value.

> **Try It Yourself (3 mins):** For each task, say whether it's classification, regression, clustering or reinforcement learning: (a) predicting tomorrow's high temperature; (b) sorting support tickets into billing, technical and other, using 5,000 already-sorted tickets; (c) finding natural groups among customers nobody has labeled; (d) teaching a simulated robot to walk by rewarding distance traveled.

### 2. When Not to Use Machine Learning (Or: A Spreadsheet Might Win)

The most valuable thing a good ML engineer says is often "you don't need me for this." ML systems are expensive in a sneaky way. The model is a small file, but it drags along data pipelines, monitoring, retraining, and somebody who can explain it on a bad day.

**Skip ML, at least for now, when:**

- **You can write the rule.** Sales tax isn't a prediction problem.
- **You need the reason, not the guess.** "Does the new firmware cause fewer crashes?" is a statistics and experiment question. *The "Pro Enough" Guide to Statistics & Probability* is the right book.
- **You have a handful of examples.** With 40 rows, a careful chart beats a clever model.
- **Nobody would act differently.** If the prediction doesn't change a decision, it's trivia.
- **A mistake is unacceptable and can't be caught.** Models are wrong some percentage of the time, forever. If there's no safety net under a wrong answer, don't build on one.
- **The past won't resemble the future.** Models copy patterns from history. A brand-new product has none.

**ML earns its keep when** the pattern is real but hard to write down, examples are plentiful, the decision repeats often, and being right more often is worth money even though you'll sometimes be wrong.

#### The Spreadsheet Test

Before any modeling, try to solve the problem with one sorted column. Which customers might leave? Sort by days since last login. Which pumps need a visit? Sort by vibration. One column, one sort, five minutes.

You'll be surprised how hard that is to beat. In Part 4 the sorted column gets real respect: a single reading, sorted from high to low, finds five times as many failures as visiting pumps at random. If the sorted list is good enough, congratulations, you're finished, and *The "Pro Enough" Guide to Spreadsheets* has everything else you need. If it isn't, you now have the number your model must beat.

> [!TIP]
> **Say the decision out loud first.** "Every month we pick about 30 pumps to visit" is a project. "We want to use AI on our pump data" is a budget line looking for a purpose.

> **Try It Yourself (4 mins):** For each, choose *rule*, *spreadsheet sort*, *experiment* or *machine learning*, and say why: (a) flag invoices that don't add up; (b) decide whether a new checkout button increases sales; (c) read handwritten ZIP codes; (d) pick 10 of 60 classrooms to repaint this summer.

### 3. Set Up Your Lab and Train Something in Ten Lines

You need Python and a handful of libraries, all free and open source.

| Library | What it's for | Version used here |
| :--- | :--- | :--- |
| **NumPy** | Arrays and math | 2.5.5 |
| **pandas** | Tables | 3.1.2 |
| **scikit-learn** | Classic models, metrics, pipelines | 1.10.0 |
| **XGBoost** | Fast gradient boosting | 3.5.0 |
| **PyTorch** | Neural networks | 2.16.0 |
| **matplotlib** | Charts | any recent |

The easy way to get them is **uv**, the Python tool manager from the Python guide:

```bash
mkdir ml-lab && cd ml-lab
uv init --python 3.13
uv add numpy pandas scikit-learn xgboost torch matplotlib jupyterlab
uv run jupyter lab        # or: uv run python my_script.py
```

A **notebook** (Jupyter) is great for exploring because you can see each step. It's also a great place to fool yourself, since cells can run out of order. Restart and run everything from the top before you believe a result.

> [!NOTE]
> **Older tutorials will show `LogisticRegression(C=...)`.** As of scikit-learn 1.10, `C` is deprecated in favor of `alpha`, where `alpha = 1 / C`. Bigger `alpha` means more restraint, the same direction as every other scikit-learn model. The old name still works with a warning and is scheduled to go away in 1.14. On an older version, use `C=1/alpha`.

#### Your First Model

scikit-learn ships with a small dataset of handwritten digits, each an 8-by-8 grid of gray levels. (It comes from the UCI Machine Learning Repository, created by E. Alpaydin and C. Kaynak and licensed CC BY 4.0.) Let's read some handwriting:

```python
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)          # 1,797 tiny images, 64 numbers each
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)

model = RandomForestClassifier(random_state=0)
model.fit(X_train, y_train)                  # learn from the examples
print(X_train.shape, X_test.shape)
print("test accuracy:", round(model.score(X_test, y_test), 3))
print("first five guesses:", model.predict(X_test[:5]), "truth:", y_test[:5])
```

```text
(1347, 64) (450, 64)
test accuracy: 0.98
first five guesses: [2 0 4 9 4] truth: [2 0 4 9 4]
```

You just wrote a program that reads digits, and at no point did you describe what a digit looks like. Take a second to enjoy that.

Now look at the shape of the code, because almost everything in scikit-learn follows it:

- `X` is a table: one row per example, one column per **feature** (an input the model may use). Capital X, by convention.
- `y` is the list of answers, called the **target** or labels.
- `fit(X_train, y_train)` learns. `predict(X_new)` answers. `score(X_test, y_test)` grades.
- The test rows were kept away from `fit`. That's the most important line in the program, and Section 5 explains why.

`random_state=0` fixes the random choices so you get the same result each time. It makes work repeatable. It doesn't make it right.

> **Try It Yourself (5 mins):** Run the listing. Then change `test_size` to `0.9`, so the model learns from only 10% of the images, and compare. After that, set it back and grade the model on `X_train`. Why is that last number useless?

### 4. The Workflow: Frame the Problem and Pick the Metric First

Most failed ML projects were lost before anyone trained anything. They answered a question nobody asked, or celebrated a number nobody needed.

```mermaid
flowchart LR
    F["Frame the<br/>decision"] --> M["Pick the<br/>metric"]
    M --> D["Get data,<br/>split it"]
    D --> B["Baseline"]
    B --> T["Train and<br/>tune"]
    T --> E["One final<br/>test"]
    E --> S["Ship and<br/>watch"]
    S -. "world changes" .-> D
    T -. "learned something" .-> D
```

*Figure 2. The loop. The boxes on the left take the least time and decide the most.*

#### Five Questions That Make a Project

Write the answers down. If you can't, that's your first finding.

1. **What decision will this change, and who makes it?** "Jordan's crew picks which pumps to inspect."
2. **What exactly is one row, and what exactly is the label?** "One pump in one month. The label is 1 if it fails in the 30 days after the month ends." Vague labels make vague models.
3. **When is the prediction made, and what's known at that moment?** This one question prevents most leakage (Section 6).
4. **What does each kind of mistake cost?** A missed failure and a wasted visit are both "errors." They are not the same size.
5. **What happens today without a model?** That's the baseline.

#### The Metric Comes Before the Model

Pick the score you'll judge by *before* you see any results. Afterward, you'll be tempted to pick whichever number flatters you, and you won't even notice you're doing it.

A good metric tracks the decision. If a crew can visit only 20 pumps, the useful number is how many real failures are in the top 20. If a dispatcher uses the probability itself, you need honest probabilities (Section 19). If you can put dollars on both mistakes, use dollars. It's hard to argue with, and everyone in the meeting understands it.

You'll usually keep two: one **decision metric** in the customer's language, and one smooth **model metric**, such as log loss, that's sensitive enough to compare close models.

#### Beware the Proxy

Often you can't measure what you care about, so you use something nearby. A widely discussed 2019 study in *Science* (Obermeyer and colleagues) examined software used to choose patients for extra care. It predicted health *cost* as a stand-in for health *need*. Less money had historically been spent on Black patients with the same level of illness, so the software rated them as lower-need than equally sick White patients. The model did its assigned job well. The assignment was wrong.

Ask of every label: *if the model predicted this perfectly, would we be happy?*

> **Try It Yourself (5 mins):** A library wants to "use ML to reduce late returns." Answer the five questions with a plausible version of the project. Then name one proxy label that would be easy to get and subtly wrong.

### 5. Data, Consent and Splits: Train, Validation, Test

#### Where Rows Come From

A model can't be better than its examples, so interview your data the way you'd interview a witness. Who recorded this, when and why? What's missing, and is it missing for a reason? Did the way it was recorded change in the middle? Whose data is it, and did they agree to this use?

That last question isn't decoration. "It was on the internet" isn't consent, and data gathered for one purpose may not be allowed for another. Section 39 has the outline. The short version is to collect less, keep it for less time, and ask before you're asked.

#### The Three Piles

You wouldn't grade students on the exact questions from the answer key you handed out. Same here. Split your data into three piles:

- **Training set:** the model learns from this.
- **Validation set:** *you* learn from this. Compare models, tune settings, try ideas.
- **Test set:** opened **once**, at the end, for the number you report.

Why both of the last two? Because every time you look at a score and change something, a little of that data's luck leaks into your choices. Try 100 ideas against the validation set and the winner is partly the luckiest. The test set has never been peeked at, so its opinion is still worth something. If you check it, tweak, and check again, it's become a second validation set, and you no longer have a test.

Common splits are 60/20/20 or 70/15/15. What matters more is having enough of the rare thing: a test set with six failures in it can't tell you much.

#### Split the Way You'll Be Used

A random split is right only when rows are independent of each other. Often they aren't.

- **Groups:** if one person, pump or patient has many rows, keep all of them on the same side. Otherwise the model can recognize the individual instead of learning the pattern.
- **Time:** if you'll predict the future, train on the past and test on later data.
- **Rare classes:** use a **stratified** split, which keeps the class proportions equal in each pile.

```python
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

rng = np.random.default_rng(0)
person = np.repeat(np.arange(8), 5)           # 8 people, 5 recordings each
idx = np.arange(40)

tr, te = train_test_split(idx, test_size=0.25, random_state=0)
print("random split: people on both sides:",
      sorted(set(person[tr].tolist()) & set(person[te].tolist())))

tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=0)
              .split(idx, groups=person))
print("group split:  people on both sides:",
      sorted(set(person[tr].tolist()) & set(person[te].tolist())))
```

```text
random split: people on both sides: [0, 2, 3, 4, 5]
group split:  people on both sides: []
```

In the random split, five of the eight people have recordings on both sides. A voice model tested that way could score brilliantly by memorizing voices. Which split is right depends on the job. If you'll serve *new* people, group by person. If you'll keep serving the *same* 240 pumps next year, as in Part 4, the pumps may repeat but time must not run backward.

> [!IMPORTANT]
> **The split is a rehearsal of deployment.** Ask "what will be new when this is used for real?" and make exactly that thing new in the test set.

> **Try It Yourself (4 mins):** Choose *random*, *grouped* or *time-based*: (a) predicting next month's electricity demand; (b) detecting disease from X-rays where patients have several images each and the tool will see new patients; (c) classifying 10,000 unrelated product photos.

### 6. Leakage: The Number One Bug in Machine Learning

**Leakage** is when information that won't be available at prediction time sneaks into training or testing. The model looks brilliant in the lab and falls over at work. It's common, it's silent, and it happens to experts: in a 2023 paper in *Patterns*, Sayash Kapoor and Arvind Narayanan collected surveys from 17 scientific fields and counted at least 294 papers affected by it.

It comes in a few flavors:

- **Target leakage:** a feature that's a consequence of the answer. Predicting which patients have pneumonia, with "was prescribed antibiotics" as an input. Predicting which pumps will fail, with "repair hours this quarter."
- **Preprocessing leakage:** you computed something (an average, a scale, a feature selection) over all the data, including the test rows, before splitting.
- **Duplicate or group leakage:** the same or nearly the same example on both sides.
- **Time leakage:** training on Thursday to predict Tuesday.

#### See It Happen

Here is pure noise: 100 rows, 5,000 random columns, coin-flip labels. Nothing can be learned. Watch what happens if we pick the 20 "best" columns before testing:

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(1)
X = rng.normal(size=(100, 5000))              # pure noise
y = rng.integers(0, 2, 100)                   # coin flips: nothing to learn

best = SelectKBest(f_classif, k=20).fit(X, y).transform(X)     # looked at ALL labels
wrong = cross_val_score(LogisticRegression(), best, y, cv=5)

pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
right = cross_val_score(pipe, X, y, cv=5)     # selection redone inside each fold
print(f"select first, then cross-validate: {wrong.mean():.2f}")
print(f"select inside the pipeline:        {right.mean():.2f}")
```

```text
select first, then cross-validate: 0.91
select inside the pipeline:        0.47
```

A model that's 91% accurate on *coin flips*. The code has no error message and no obvious mistake. With 5,000 random columns, some line up with the labels by luck, and we chose them while looking at every label, including the ones we later tested on. Put the selection step inside a **pipeline**, so it's redone using only the training part of each split, and the score drops to what it should be: a coin flip.

#### How to Catch It

1. **Be suspicious of joy.** A score far above what people in the field expect is a bug report until proven otherwise.
2. **Ask the timestamp question of every column:** "At the moment of prediction, would this cell already hold this value?" Databases get updated later, so today's copy of last March isn't what you would have seen last March.
3. **Look at the most important features.** If one towers over the rest, find out how it's recorded. Go and talk to the person who types it in.
4. **Split first, then compute.** Use pipelines (Section 16) so it happens automatically.
5. **Run a live trial:** log predictions now, grade them later. Nothing leaks from a future that hasn't happened.

You'll catch a realistic one in Section 27. It's sneakier than this one, and holding out later months won't reveal it.

> **Try It Yourself (4 mins):** You're predicting, on the day an order is placed, whether it will be returned. Which columns leak? (a) item price, (b) refund amount, (c) customer's number of past returns, (d) days between delivery and last support ticket, (e) average return rate of the product, computed over the whole dataset.

### 7. Baselines: The Dumbest Thing That Could Work

A score means nothing alone. Is 95% accuracy good? Watch:

```python
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

rng = np.random.default_rng(0)
y = (rng.random(2000) < 0.04).astype(int)     # 4% of machines fail
X = np.zeros((2000, 1))                       # no information at all
lazy = DummyClassifier(strategy="most_frequent").fit(X, y)
pred = lazy.predict(X)
print("accuracy:", accuracy_score(y, pred), " failures caught:", recall_score(y, pred))
```

```text
accuracy: 0.955  failures caught: 0.0
```

This "model" always says *no failure*. It learned nothing, catches nothing, and is over 95% accurate, because failures are rare. Without that comparison, someone would put the 95% on a slide.

So before anything clever, build baselines in this order:

1. **The constant guess.** Always predict the most common class, or the average number. scikit-learn's `DummyClassifier` and `DummyRegressor` do it.
2. **The persistence guess.** For anything over time: tomorrow equals today, or this July equals last July. It's shockingly strong.
3. **The current practice.** Whatever people do now, even if it's "Jordan has a feeling."
4. **One sorted column.** The spreadsheet test from Section 2.
5. **A simple model.** Linear or logistic regression with sensible features.

Each rung tells you what the next one is worth. If the fancy model beats logistic regression by a hair, you'd be paying for complexity with explainability, speed and sleep. Sometimes that's worth it. Decide on purpose.

> [!TIP]
> **Baselines find bugs too.** If your neural network loses to the constant guess, the network isn't "still learning." Something's broken.

> **Try It Yourself (5 mins):** A city wants to predict daily bike rentals. Name a constant baseline, a persistence baseline and a one-column baseline. Then: if 2% of transactions are fraud, what accuracy does "never fraud" get, and what recall?

## Part 2: The Classic Models, Several From Scratch

You could use scikit-learn forever without knowing what's inside. But building the simple models by hand once, in a dozen lines each, pays off for years. When something misbehaves, you'll have a picture in your head instead of a black box.

### 8. Linear Regression: Drawing the Best Line

Linear regression predicts a number as a weighted sum: each feature times a **weight** (also called a **coefficient**), plus an **intercept** (or **bias**):

$$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + b$$

The hat on $\hat{y}$ means "predicted." The gap between truth and prediction, $y - \hat{y}$, is the **residual**. *Best* line means the one with the smallest average squared residual, the **mean squared error** (MSE):

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

Why squared? It makes big misses count much more than small ones, treats high and low the same, and gives smooth math with one exact answer. (The Statistics guide's §27–28 cover the other side of regression: confidence intervals and what the coefficients mean. Here we care about predicting.)

#### One Feature, by Hand

With one feature the answer fits on a napkin. The slope is how much $x$ and $y$ move together, divided by how much $x$ moves; the intercept makes the line pass through the averages. Five jobs, their size in hours, and their cost:

```python
import numpy as np

hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0])       # x: job size
cost  = np.array([3.1, 4.9, 7.2, 8.8, 11.0])      # y: what it cost
w = ((hours - hours.mean()) * (cost - cost.mean())).sum() / ((hours - hours.mean())**2).sum()
b = cost.mean() - w * hours.mean()
resid = cost - (w * hours + b)
print(f"w = {w:.2f}, b = {b:.2f}, MSE = {(resid**2).mean():.4f}")
```

```text
w = 1.97, b = 1.09, MSE = 0.0182
```

Check it with a pencil. The mean of $x$ is 3 and of $y$ is 7.0. The top sum is $(-2)(-3.9) + (-1)(-2.1) + 0 + (1)(1.8) + (2)(4.0) = 19.7$, the bottom is $4+1+0+1+4 = 10$, and $19.7/10 = 1.97$. The intercept is $7.0 - 1.97 \times 3 = 1.09$. You've trained a model by hand.

#### Many Features

With more columns, a linear algebra routine solves the same problem. We'll invent home prices (in thousands) with a rule we know, so we can check whether the model finds it:

```python
rng = np.random.default_rng(0)
n = 200
X = np.column_stack([rng.uniform(50, 250, n),      # floor area, square meters
                     rng.uniform(0, 60, n)])       # building age, years
y = 40 + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 20, n)    # the true rule + noise

A = np.column_stack([np.ones(n), X])               # a column of ones for the intercept
theta, *_ = np.linalg.lstsq(A, y, rcond=None)
print("lstsq:  ", theta.round(3))

from sklearn.linear_model import LinearRegression
lr = LinearRegression().fit(X, y)
print("sklearn:", np.r_[lr.intercept_, lr.coef_].round(3))
```

```text
lstsq:   [38.975  1.496 -0.727]
sklearn: [38.975  1.496 -0.727]
```

The true numbers were 40, 1.5 and −0.8. The model says about 39, 1.50 and −0.73. It's close but not exact, because the data has noise and there are only 200 rows. That gap is worth remembering when somebody quotes you a coefficient to four decimal places.

#### Where Lines Go Wrong

- **Curves.** A line fits a curve badly, and the residuals show it. Plot residuals against predictions. If you see a shape, the model missed something.
- **Outliers.** Squaring gives one wild point enormous pull. Investigate it before deleting it.
- **Extrapolation.** The line continues forever; reality doesn't. A model trained on homes of 50 to 250 square meters has no idea about a castle.
- **Tangled features.** If two columns say nearly the same thing, the model can trade one off against the other, and the individual weights become meaningless even when the predictions are fine.

> **Try It Yourself (6 mins):** By hand, fit a line to the points (1, 2), (2, 3), (3, 7). Find the slope, the intercept and the three residuals. What do the residuals add up to? Then check with `np.polyfit([1, 2, 3], [2, 3, 7], 1)`.

### 9. Gradient Descent: Learning by Walking Downhill

Linear regression has an exact formula. Almost nothing else in this guide does. So we need a general way to find good parameters, and the one that runs the modern world is wonderfully simple: check which way is downhill, take a step, repeat.

The **loss** is a single number for how wrong the model is. The **gradient** is the list of slopes: how much the loss changes if you nudge each parameter up a hair. Step the opposite way:

$$w \leftarrow w - \eta \, \frac{\partial L}{\partial w}$$

The Greek letter $\eta$ (eta) is the **learning rate**, or step size. For mean squared error the slopes come out neatly (the Calculus guide covers how):

$$\frac{\partial L}{\partial w} = \frac{2}{n}\sum (\hat{y}_i - y_i)\,x_i \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum (\hat{y}_i - y_i)$$

In words: average the error, weighted by the input that contributed to it.

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([3.1, 4.9, 7.2, 8.8, 11.0])

def grad(w, b):
    err = w * x + b - y
    return 2 * (err * x).mean(), 2 * err.mean()

def descend(lr, steps):
    w = b = 0.0
    for _ in range(steps):
        gw, gb = grad(w, b)
        w, b = w - lr * gw, b - lr * gb
    return w, b

for lr in (0.001, 0.05, 0.09):
    w, b = descend(lr, 500)
    print(f"lr={lr}: w={w:.3g}, b={b:.3g}")
```

```text
lr=0.001: w=2.09, b=0.663
lr=0.05: w=1.97, b=1.09
lr=0.09: w=-6.04e+26, b=-1.67e+26
```

Three learning rates, three personalities. At 0.05 it lands on the exact answer from Section 8. At 0.001 it's still walking after 500 steps. At 0.09, each step overshoots so far that the next one overshoots more, and the weights explode to a number with 26 zeros.

![Three contour plots of the same error surface. With a small learning rate the path crawls and stops short, with a medium rate it reaches the minimum, and with a large rate it zigzags away.](figures/gradient-descent.svg)

*Figure 3. The same hill, three step sizes. Rings are lines of equal error; the star is the best answer.*

#### Trust, but Nudge

How do you know your gradient formula is right? Compute the slope the slow way: push a parameter up a tiny bit, then down, and see how the loss changes.

```python
eps, w, b = 1e-5, 0.7, -0.3
loss = lambda w, b: ((w * x + b - y) ** 2).mean()
numeric = (loss(w + eps, b) - loss(w - eps, b)) / (2 * eps)
print("by formula:", round(grad(w, b)[0], 6), " by nudging:", round(numeric, 6))
```

```text
by formula: -36.28  by nudging: -36.28
```

This is a **gradient check**. It takes three lines and catches nearly every calculus mistake. We'll use it again on a real neural network in Section 32.

#### Scale Your Features

In the home-price data, area runs to 250 and age to 60, while the intercept's "column" is always 1. The error surface becomes a long, thin canyon, and gradient descent bounces between the walls while barely moving along the floor. **Standardizing** each column (subtract its mean, divide by its standard deviation) turns the canyon into a bowl:

```python
rng = np.random.default_rng(0)
X = np.column_stack([rng.uniform(50, 250, 200), rng.uniform(0, 60, 200)])
t = 40 + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 20, 200)

def fit(F, lr, steps):
    A = np.column_stack([np.ones(len(F)), F])
    theta = np.zeros(A.shape[1])
    for _ in range(steps):
        theta -= lr * 2 / len(A) * A.T @ (A @ theta - t)
    return ((A @ theta - t) ** 2).mean()

best = fit((X - X.mean(0)) / X.std(0), 0.1, 200)
print(f"scaled,   200 steps:   MSE {best:.1f}")
print(f"unscaled, 200 steps:   MSE {fit(X, 3e-5, 200):.1f}   (3e-5 is about the largest stable rate)")
print(f"unscaled, 20000 steps: MSE {fit(X, 3e-5, 20000):.1f}")
```

```text
scaled,   200 steps:   MSE 391.4
unscaled, 200 steps:   MSE 521.5   (3e-5 is about the largest stable rate)
unscaled, 20000 steps: MSE 497.5
```

After scaling, 200 steps reach the bottom. Without it, 20,000 steps aren't enough. Same data, same model, same algorithm. When someone says a model "won't train," unscaled inputs are one of the first things to check.

#### Mini-Batches

Computing the gradient over every row is wasteful when you have a million. **Stochastic gradient descent** (SGD) uses a small random handful, a **mini-batch**, often 32 to 256 rows, for each step. The direction is a little noisy and much cheaper. One pass through all the data is an **epoch**. *The "Pro Enough" Guide to Building LLMs* (§6 and §8) covers fancier optimizers such as AdamW.

> **Try It Yourself (6 mins):** Start at $w = 0, b = 0$ with the five-job data. Compute one gradient step by hand with a learning rate of 0.05: what are the new $w$ and $b$? (Useful sums: $\sum y = 35$, $\sum xy = 124.7$.)

### 10. Logistic Regression: From Lines to Probabilities

For a yes-or-no question we want a probability between 0 and 1, and a line happily gives you −3 or 12. The fix is to squash it. The **sigmoid** function takes any number and returns something between 0 and 1:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

A score of 0 becomes 0.5. A score of 2 becomes about 0.88, and −2 about 0.12. **Logistic regression** is a weighted sum pushed through a sigmoid. Despite its name, it's a classifier.

The score $z$ is the **log-odds** (or **logit**). Add 1 to it and the odds are multiplied by $e \approx 2.72$. That makes the weights readable: a weight $w$ on a feature means each extra unit multiplies the odds by $e^w$.

#### The Right Loss: Log Loss

For probabilities, the natural penalty is **log loss** (also called **binary cross-entropy**). If the thing happened, you pay $-\log p$. If it didn't, you pay $-\log(1-p)$:

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

p = np.array([0.9, 0.6, 0.2])                 # three predictions
y = np.array([1, 0, 1])                       # what happened
print("loss per row:", (-(y * np.log(p) + (1 - y) * np.log(1 - p))).round(3))
```

```text
loss per row: [0.105 0.916 1.609]
```

Say 90% and be right: a small charge. Say 20% when it happens: a big one. Say 0% when it happens, and the charge is infinite. Log loss despises confident wrongness, which is a good trait in a judge.

#### From Scratch in a Dozen Lines

Here's the lovely part. The gradient of log loss works out to exactly the same form as before: prediction minus truth, times the input.

```python
class LogReg:
    def __init__(self, lr=0.5, steps=3000, alpha=1.0):
        self.lr, self.steps, self.alpha = lr, steps, alpha

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.steps):
            err = sigmoid(X @ self.w + self.b) - y          # prediction minus truth
            self.w -= self.lr * (X.T @ err + self.alpha * self.w) / n
            self.b -= self.lr * err.mean()                  # intercept isn't penalized
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)
```

The `alpha` term gently pulls weights toward zero (that's regularization, coming up next). Now compare with the professionals:

```python
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 2))
y = (rng.random(500) < sigmoid(1.5 * X[:, 0] - 1.0 * X[:, 1] - 0.5)).astype(int)

mine = LogReg().fit(X, y)
theirs = LogisticRegression(alpha=1.0).fit(X, y)
print("mine:   ", mine.w.round(3), round(mine.b, 3))
print("sklearn:", theirs.coef_[0].round(3), theirs.intercept_[0].round(3))
print("odds ratio for x0:", np.exp(mine.w[0]).round(2))
```

```text
mine:    [ 1.198 -1.078] -0.481
sklearn: [ 1.198 -1.079] -0.481
odds ratio for x0: 3.31
```

Same answer to about three decimals. scikit-learn uses a faster optimizer than plain gradient descent, but it's solving the same problem. The data was generated with weights 1.5 and −1.0, so both are in the right neighborhood; the pull toward zero and the luck of 500 noisy rows explain the rest.

Read the last line: each one-unit increase in $x_0$ multiplies the odds by about 3.3.

#### The Boundary

Call it "yes" when $p > 0.5$ and the dividing line is where $z = 0$, which is a straight line (or a flat plane with more features). That's the model's limit and its charm: no wiggly boundaries, so no wiggly nonsense. Also, 0.5 is only a default. Section 18 shows how to choose the cutoff on purpose.

For more than two classes, the same idea uses **softmax**, which turns a list of scores into probabilities that add up to 1. It's coming in Section 32.

> [!TIP]
> **Make logistic regression your default first model for yes-or-no problems.** It's fast, hard to break and usually well calibrated, and you can explain it to a regulator. In Part 4 it goes up against two fancier models and doesn't lose.

> **Try It Yourself (5 mins):** A model has $b = -3$ and one weight of 0.8 on "years since service." (a) What's the predicted probability at 0, 2 and 5 years? (b) By what factor do the odds grow each year? (c) At how many years does it cross 50%?

### 11. Overfitting, Bias, Variance and Regularization

This section is the heart of the subject. A model can fail in two opposite ways:

- **Underfitting:** too simple to capture the pattern. It does badly on training data *and* on new data. Also called high **bias**: it's wrong in the same way every time.
- **Overfitting:** so flexible that it memorizes the noise. Great on training data, bad on new data. Also called high **variance**: train it on a different sample and you'd get a very different model.

One student skims the textbook and gives the same vague answer to everything. Another memorizes last year's exam word for word and panics when a question changes. You want the one in the middle.

We'll fit polynomials of growing degree to 20 noisy points from a smooth curve. Each has noise of 0.25, so no model can honestly beat an error of about 0.25 on new data.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(3)
truth = lambda x: np.sin(1.5 * np.pi * x)
x_tr, x_te = rng.uniform(0, 1, 20), rng.uniform(0, 1, 500)
y_tr = truth(x_tr) + rng.normal(0, 0.25, 20)
y_te = truth(x_te) + rng.normal(0, 0.25, 500)

def rmse(degree, model):
    m = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), model)
    m.fit(x_tr[:, None], y_tr)
    err = lambda x, y: np.sqrt(((m.predict(x[:, None]) - y) ** 2).mean())
    return err(x_tr, y_tr), err(x_te, y_te)

for d in (1, 3, 6, 12):
    print(f"degree {d:2d}: train {rmse(d, LinearRegression())[0]:.3f}  test {rmse(d, LinearRegression())[1]:.3f}")
```

```text
degree  1: train 0.363  test 0.501
degree  3: train 0.136  test 0.270
degree  6: train 0.116  test 0.490
degree 12: train 0.110  test 0.910
```

![Three fits to the same twenty points: a straight line misses the bend, a cubic follows the true curve, and a degree-12 polynomial swings wildly at the right edge.](figures/overfitting.svg)

*Figure 4. Dots are the training data, the dashed line is the truth, and the solid line is the model.*

Training error only ever goes down as the model gets more flexible. The error on new data goes down, then up. The gap between them is your overfitting gauge.

![Line chart of error against polynomial degree. Training error falls steadily while error on new data bottoms out at degrees 3 to 5 and then climbs.](figures/train-vs-test.svg)

*Figure 5. The most important picture in machine learning. Training error below the noise floor means the model is memorizing.*

#### What to Do About It

| Symptom | Diagnosis | Try |
| :--- | :--- | :--- |
| Training and validation both bad | Underfitting | Better features, a more flexible model, less regularization, a bug hunt |
| Training good, validation bad | Overfitting | More data, a simpler model, more regularization, fewer features |
| Both good, real life bad | Leakage or drift | Sections 6 and 40 |
| Both good, real life good | Suspicious happiness | Enjoy it, and keep monitoring |

#### Regularization: A Leash for Your Model

Rather than picking a simpler model, keep the flexible one and charge it for large weights. **Regularization** adds a penalty to the loss:

$$\text{loss} = \text{error on the data} + \alpha \times \text{size of the weights}$$

- **Ridge** (L2) uses the sum of *squared* weights. It shrinks everything smoothly.
- **Lasso** (L1) uses the sum of *absolute* weights. It pushes some all the way to zero, which amounts to choosing features.
- **Elastic net** mixes both.

The dial is `alpha`. At zero there's no leash. Turn it far enough and the model can't move at all:

```python
for alpha in (1e-6, 1e-3, 0.1, 10, 1000):
    tr, te = rmse(12, Ridge(alpha=alpha))
    print(f"degree 12, alpha {alpha:g}: train {tr:.3f}  test {te:.3f}")
```

```text
degree 12, alpha 1e-06: train 0.116  test 0.368
degree 12, alpha 0.001: train 0.134  test 0.277
degree 12, alpha 0.1: train 0.163  test 0.291
degree 12, alpha 10: train 0.279  test 0.382
degree 12, alpha 1000: train 0.528  test 0.639
```

The same wild degree-12 polynomial becomes well behaved with a small penalty, scoring 0.277 against the cubic's 0.270. Too much penalty and it underfits again. And here's what makes lasso special: ten columns, only two of which matter.

```python
from sklearn.linear_model import Lasso
X = rng.normal(size=(120, 10))
y = 3 * X[:, 0] - 2 * X[:, 3] + rng.normal(0, 1, 120)       # 8 of 10 columns are junk
print("ridge:", Ridge(alpha=10).fit(X, y).coef_.round(2))
print("lasso:", Lasso(alpha=0.2).fit(X, y).coef_.round(2))
```

```text
ridge: [ 2.73 -0.05 -0.08 -1.88  0.06 -0.11  0.05  0.01  0.03  0.09]
lasso: [ 2.73 -0.   -0.   -1.86  0.   -0.    0.    0.    0.    0.  ]
```

Ridge keeps a little of everything. Lasso drops all eight junk columns. It also shrinks the real ones (the true values were 3 and −2), which is the price of the leash.

Scale your features before regularizing. Otherwise a column measured in millimeters is charged differently from the same column in meters.

> **Try It Yourself (5 mins):** Diagnose each (training accuracy / validation accuracy): (a) 0.99 / 0.71; (b) 0.62 / 0.61 where a simple rule gets 0.75; (c) 0.90 / 0.89. For each, name one thing you'd try next.

### 12. Cross-Validation: Don't Trust One Split

One split gives one score, and that score depends on which rows landed where. How much? Take a real dataset bundled with scikit-learn (measurements from breast tumor samples, 569 rows) and simply change the random seed:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression())

single = []
for seed in range(20):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    single.append(model.fit(a, c).score(b, d))
print(f"20 different single splits: lowest {min(single):.3f}, highest {max(single):.3f}")

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0)
s = cross_val_score(model, X, y, cv=cv)
print(f"5-fold x 4 repeats: mean {s.mean():.3f}, spread (std) {s.std():.3f}")
```

```text
20 different single splits: lowest 0.956, highest 1.000
5-fold x 4 repeats: mean 0.975, spread (std) 0.016
```

The same model on the same data scores anywhere from 95.6% to a perfect 100%. If your colleague's idea scores 97.4% and yours scores 96.5% on one split, you've learned nothing yet.

**K-fold cross-validation** (CV) fixes most of this. Cut the training data into $k$ equal parts, usually 5 or 10. Train on all but one, score on the one you left out, rotate until every part has had a turn, and average. Every row gets used for both jobs, never at the same time. You pay with $k$ times the training.

Report the average *and* the spread. The spread isn't a true confidence interval, since the folds share training data, but it's an honest reminder not to celebrate the third decimal.

#### Pick the Right Folds

| Situation | Use |
| :--- | :--- |
| Independent rows, regression | `KFold(shuffle=True)` |
| Independent rows, classification | `StratifiedKFold`: same class mix in each fold |
| Several rows per person or device | `GroupKFold`: a group never straddles a fold |
| Data over time | `TimeSeriesSplit`, or your own walk-forward dates |

For time, the training window always ends before the test window starts. A `gap` leaves out rows whose labels wouldn't be known yet:

```python
from sklearn.model_selection import TimeSeriesSplit
for tr, te in TimeSeriesSplit(n_splits=3, gap=1).split(np.arange(13)):
    print("train", tr, "-> test", te)
```

```text
train [0 1 2] -> test [4 5 6]
train [0 1 2 3 4 5] -> test [7 8 9]
train [0 1 2 3 4 5 6 7 8] -> test [10 11 12]
```

This is **walk-forward validation**, and it's what we'll use for the pumps.

> [!CAUTION]
> **Cross-validation doesn't replace the test set.** If you use it to choose among 50 models, the winner's CV score is a bit too good, because you picked the luckiest. Keep a final test set that no choice has touched.

> **Try It Yourself (4 mins):** You have 1,000 rows and 5-fold CV. (a) How many rows does each model train on? (b) How many models get trained if you try 12 settings? (c) Your data has 100 patients with 10 rows each and will be used on new patients. Which splitter?

### 13. Neighbors, Naive Bayes and Support Vectors

Three classics worth knowing. You'll meet them in papers, interviews and the occasional production system.

#### k-Nearest Neighbors: Ask the Locals

To classify something new, find the $k$ most similar training examples and let them vote. There's no training at all. The data *is* the model.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

def knn_predict(Xtr, ytr, Xnew, k=5):
    d2 = ((Xnew[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)     # every distance
    nearest = np.argsort(d2, axis=1)[:, :k]                          # k closest rows
    return np.array([np.bincount(votes).argmax() for votes in ytr[nearest]])

for k in (1, 5, 50, 500):
    print(f"k={k:3d}: accuracy {(knn_predict(Xtr, ytr, Xte, k) == yte).mean():.3f}")
```

```text
k=  1: accuracy 0.982
k=  5: accuracy 0.980
k= 50: accuracy 0.949
k=500: accuracy 0.747
```

That's 98% on handwriting in five lines, by comparing pixels. The number $k$ is the flexibility dial: small $k$ follows every quirk, and huge $k$ asks the entire town and gets mush.

It has two weaknesses. Predicting is slow on big data, because you must search everything (libraries help with clever indexes and approximate search). And distance goes strange with many features. In hundreds of dimensions, everything is roughly equally far from everything else, a problem called the **curse of dimensionality**. Scale your features here too, or the column with the biggest numbers makes every decision.

The idea is very much alive, though. "Find the nearest vectors" is how semantic search works, once a neural network has made good vectors (Section 35).

#### Naive Bayes: Count and Multiply

**Naive Bayes** applies Bayes' theorem with a bold shortcut: pretend all the features are independent of each other, given the class. For an email, it asks how often each word appears in spam versus not-spam and multiplies the evidence together.

The assumption is nearly always false. The word "free" and the word "prize" travel together. The classifier often works anyway, because it only needs to rank the classes correctly. Its *probabilities* suffer, however, since it counts correlated evidence twice and becomes wildly overconfident. Section 19 catches it doing exactly that. It's very fast, needs little data, and remains a respectable text baseline.

#### Support Vector Machines: The Widest Street

Many lines may separate two classes. A **support vector machine** (SVM) picks the one with the widest empty street on either side, called the **margin**. Only the points at the curb matter; those are the **support vectors**.

Its famous move is the **kernel trick**: measure similarity as if the data had been lifted into a much higher-dimensional space, without doing the lifting. A straight street up there is a curved one back here. The usual choice is the **RBF kernel**, which measures closeness.

```python
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

for name, m in [("naive Bayes", GaussianNB()),
                ("SVM, linear", make_pipeline(StandardScaler(), SVC(kernel="linear"))),
                ("SVM, RBF   ", make_pipeline(StandardScaler(), SVC()))]:
    print(name, round(m.fit(Xtr, ytr).score(Xte, yte), 3))
```

```text
naive Bayes 0.836
SVM, linear 0.978
SVM, RBF    0.982
```

On this small image problem the SVM ties for best. SVMs shine on small and medium datasets with well-scaled numeric features. Training gets slow with many tens of thousands of rows, and they don't naturally produce probabilities.

> **Try It Yourself (4 mins):** (a) Why use an odd $k$ for two-class k-NN? (b) One feature is income in dollars and another is age in years. What happens to k-NN if you don't scale? (c) A spam filter has never seen the word "zephyr" in spam. Why is multiplying by a probability of zero a disaster, and what's a simple fix?

### 14. Decision Trees and Random Forests

A **decision tree** is a flowchart the computer writes itself: *Vibration over 2.65? If yes, is it over 12 years old?* Each question splits the data in two, and each **leaf** at the bottom gives an answer.

How does it choose the question? It tries every feature and every cut, and keeps the one that leaves the two sides purest. A common purity score is **Gini impurity**: for two classes, $2p(1-p)$, which is 0 when a group is all one class and 0.5 when it's a coin flip.

```python
import numpy as np

def gini(y):
    p = y.mean()
    return 2 * p * (1 - p)

def best_split(x, y):
    best = (None, gini(y))
    for cut in (np.unique(x)[1:] + np.unique(x)[:-1]) / 2:      # midpoints between values
        left, right = y[x <= cut], y[x > cut]
        score = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if score < best[1]:
            best = (cut, score)
    return best

vibration = np.array([1.8, 2.0, 2.4, 2.9, 3.1, 3.8, 4.4, 5.0])
failed    = np.array([0,   0,   0,   1,   0,   1,   1,   1])
cut, score = best_split(vibration, failed)
print(f"before: {gini(failed):.3f}   split at {cut:.2f} -> {score:.3f}")
```

```text
before: 0.500   split at 2.65 -> 0.200
```

Check the winner by hand. A cut at 2.65 puts three healthy pumps on the left (impurity 0) and five on the right, four of them failed: $2 \times 0.8 \times 0.2 = 0.32$. Weighted average: $(3 \times 0 + 5 \times 0.32)/8 = 0.2$. Then repeat inside each side until you hit a stopping rule. That's the entire algorithm.

#### What Trees Are Great (and Terrible) At

Trees don't care about scale, handle curves and interactions ("old *and* started often") for free, and small ones can be printed and argued with. But a tree left to grow will memorize. It's also jumpy: change a few rows and you may get a different tree.

#### The Forest: A Committee of Noisy Experts

If one tree is jumpy, average hundreds. A **random forest** trains each tree on a random resample of the rows (**bagging**) and lets each split consider only a random subset of features. Every tree makes different mistakes, and the mistakes mostly cancel.

```python
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(1000, noise=0.3, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
for name, m in [("tree, no limit ", DecisionTreeClassifier(random_state=0)),
                ("tree, depth 4  ", DecisionTreeClassifier(max_depth=4, random_state=0)),
                ("forest, 300    ", RandomForestClassifier(300, min_samples_leaf=5, oob_score=True, random_state=0))]:
    m.fit(Xtr, ytr)
    print(name, f"train {m.score(Xtr, ytr):.3f}  test {m.score(Xte, yte):.3f}")
print(f"forest's own out-of-bag estimate: {m.oob_score_:.3f}")
```

```text
tree, no limit  train 1.000  test 0.872
tree, depth 4   train 0.918  test 0.872
forest, 300     train 0.940  test 0.904
forest's own out-of-bag estimate: 0.914
```

The unlimited tree scores a perfect 1.000 in training and 0.872 on new data. The forest does better on new data. And look at its bonus: each tree skipped some rows, so those rows can grade it. This **out-of-bag** score is a free estimate of performance, and here 0.914 was close to the real 0.904.

![Two maps of the same data. A single tree draws thin slivers and boxes around individual points; the averaged forest draws one smoother boundary.](figures/tree-vs-forest.svg)

*Figure 6. Circles and triangles are the two classes; the dark line is each model's boundary. The single tree draws private little boxes around noise.*

Forests are the "just works" model. Give them a few hundred trees and a `min_samples_leaf` above 1, and they're hard to embarrass. They can't extrapolate, though: a forest predicts averages of what it's seen, so it never predicts a price above the highest one in training.

As of scikit-learn 1.10, trees and forests can also take category columns directly through the `categorical_features` parameter, with no encoding needed.

> **Try It Yourself (5 mins):** A node has 10 pumps, 4 failed. A question splits it into a group of 6 with 1 failure and a group of 4 with 3 failures. Compute the Gini impurity before and after. Is it a useful question?

### 15. Gradient Boosting: The Tabular Champion

A forest builds trees independently and averages them. **Boosting** builds them in sequence, with each one fixing what's left over from the ones before:

1. Start with a dumb guess, such as the average.
2. Compute the residuals.
3. Fit a *small* tree to the residuals.
4. Add a fraction of it (the learning rate) to the prediction.
5. Go back to step 2, a few hundred times.

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 300))[:, None]
y = np.sin(x[:, 0]) + 0.3 * x[:, 0] + rng.normal(0, 0.2, 300)

pred, lr = np.full(300, y.mean()), 0.1            # start with the dumbest guess
for step in range(1, 201):
    tree = DecisionTreeRegressor(max_depth=2).fit(x, y - pred)     # fit what's left over
    pred += lr * tree.predict(x)                                   # take a small step
    if step in (1, 10, 50, 200):
        print(f"{step:3d} trees: training RMSE {np.sqrt(((y - pred) ** 2).mean()):.3f}")
```

```text
  1 trees: training RMSE 0.423
 10 trees: training RMSE 0.296
 50 trees: training RMSE 0.180
200 trees: training RMSE 0.147
```

It's gradient descent again, except each step adds a tree instead of nudging a weight. For squared error the downhill direction *is* the residual, which is where the name **gradient boosting** comes from.

Now a fair fight on 4,000 rows of curvy synthetic data, where the noise puts a floor of about 1.0 under everyone's error:

```python
from sklearn.datasets import make_friedman1
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

X, y = make_friedman1(4000, n_features=10, noise=1.0, random_state=0)     # curvy, synthetic
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
models = {
    "linear regression": LinearRegression(),
    "random forest": RandomForestRegressor(300, random_state=0, n_jobs=4),
    "sklearn HistGB": HistGradientBoostingRegressor(random_state=0),
    "XGBoost": XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=3,
                            early_stopping_rounds=50, n_jobs=4, random_state=0),
}
Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=0)
for name, m in models.items():
    if name == "XGBoost":
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)      # stops when Xv stops improving
    else:
        m.fit(Xtr, ytr)
    print(f"{name:18s} test RMSE {np.sqrt(((m.predict(Xte) - yte) ** 2).mean()):.3f}")
print("trees XGBoost kept:", models["XGBoost"].best_iteration + 1)
```

```text
linear regression  test RMSE 2.657
random forest      test RMSE 1.708
sklearn HistGB     test RMSE 1.224
XGBoost            test RMSE 1.184
trees XGBoost kept: 547
```

Boosting wins clearly here, and the straight line is far behind because the truth is curved. With no tuning at all, note. This matches a broader pattern: a 2022 NeurIPS benchmark by Grinsztajn, Oyallon and Varoquaux compared methods over 45 tabular datasets and found tree-based models still ahead of deep learning at around 10,000 rows.

#### Which Library?

| Library | Why you'd pick it |
| :--- | :--- |
| **scikit-learn `HistGradientBoosting…`** | Already installed, handles missing values and categories, fast. Start here. |
| **XGBoost** | Mature and feature-rich, GPU support, used everywhere |
| **LightGBM** | Very fast on large data (4.7.0 is current as I write; not run for this guide, because its Mac package needs a separate OpenMP library) |
| **CatBoost** | Especially good with lots of category columns |

They're cousins, and the differences are usually smaller than the difference one good feature makes.

#### Settings That Matter

- **Learning rate and number of trees** go together. Halve one, roughly double the other. Rates of 0.03 to 0.1 are typical.
- **Early stopping** picks the number of trees: watch a validation set and stop when it stops improving. That's what the XGBoost entry did, keeping 547 of up to 2,000 trees.
- **Tree size** (`max_leaf_nodes`, `max_depth`): small trees, 4 to 31 leaves, are normal.
- **Minimum rows per leaf:** raise it when the data is noisy or the event is rare.

Unlike a forest, boosting *will* overfit if you keep adding trees. Stop early.

There's a newer contender: **tabular foundation models** such as TabPFN, neural networks pretrained on huge numbers of synthetic tables. They can be impressive on small datasets. Check the license before you build on one, since recent TabPFN weights are restricted to non-commercial use.

> **Try It Yourself (6 mins):** Boost by hand. Targets are 10, 20, 60 at $x = 1, 2, 3$. Start from the mean. Fit a one-split tree at $x > 2.5$ to the residuals (each leaf predicts its average), and add half of it. What are the three new predictions, and did the squared error go down?
