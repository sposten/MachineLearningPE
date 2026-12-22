# The "Pro Enough" Guide to Machine Learning Fundamentals

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! Machine learning has a reputation problem in both directions. Half the internet says it's magic, the other half says it's three lines of Python. Both are a little bit right. Fitting a model really does take three lines. Knowing whether to believe it takes the rest of this guide.

This is for students, engineers and curious spreadsheet people who can read some Python and want to understand what's going on: how a computer learns a rule from examples, how to tell a good rule from a lucky one, and how to put one to work without embarrassing yourself. You don't need a PhD or a graphics card. You need to be **Pro Enough**: able to frame a problem, build an honest baseline, train a sensible model, measure it in terms somebody cares about, and smell when the result is too good to be true. That last skill is the one people get paid for.

**Part 1** covers what machine learning is, when to skip it, and the habits that keep you honest: splits, leakage and baselines. **Part 2** builds the classic models, several of them from scratch. **Part 3** is the everyday toolbelt: features, metrics, calibration, tuning, clustering and friends. **Part 4** is one running project: a small water utility, **Cedar Hollow Water**, wants to know which of its 240 pumps need a visit this month. You'll build the model, get a suspiciously wonderful score, find out why, fix it, and ship something that holds up. **Part 5** builds a neural network in plain NumPy, repeats it in PyTorch, and walks up to the door of modern AI. **Part 6** is the real world: explaining models, fairness and law, deployment, and a playbook for the model that was great in the notebook and useless in real life. The appendices are a cheat sheet, a glossary, a reading list, and answers to the exercises.

This guide is the step *before* *The "Pro Enough" Guide to Building LLMs*. If you want to build a chatbot from the inside, start here, then go there.

**What you should know first:** basic Python (*The "Pro Enough" Guide to Python* covers it) and high-school algebra. Slopes, averages and a little probability help. When we lean on calculus, linear algebra or statistics, I'll recap in a sentence and point to the sibling guide.

**What was tested:** every Python listing here was run on an Apple silicon Mac in December 2026, and the output shown is what it printed. The pump data is invented, on purpose, so we can check the model against the truth. LightGBM, CatBoost, Optuna, MLflow, SHAP, ONNX, skops, cloud services and NVIDIA hardware are mentioned but weren't run, and neither were the `uv` setup commands in Section 3.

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

Within a section, each listing carries on from the one before it, like cells in a notebook. Every listing is also a file in the `code/listings/` folder of this guide's repository, and `python code/run_listings.py s08` runs the ones for Section 8.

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
# 3e-5 is about the largest rate that stays stable without scaling
print(f"unscaled, 200 steps:   MSE {fit(X, 3e-5, 200):.1f}")
print(f"unscaled, 20000 steps: MSE {fit(X, 3e-5, 20000):.1f}")
```

```text
scaled,   200 steps:   MSE 391.4
unscaled, 200 steps:   MSE 521.5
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
    tr, te = rmse(d, LinearRegression())
    print(f"degree {d:2d}: train {tr:.3f}  test {te:.3f}")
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
                ("forest, 300    ", RandomForestClassifier(
                    300, min_samples_leaf=5, oob_score=True, random_state=0))]:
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

## Part 3: The Everyday Toolbelt

Models get the glory. This part is where the results come from: feeding the model well, measuring it honestly, and knowing which tool to grab when there are no labels at all.

### 16. Features and Pipelines: Feeding the Model Well

A model only sees the columns you give it. **Feature engineering** is turning raw records into columns that make the pattern easy to find, and on table-shaped data it usually beats switching algorithms. Most of it is domain knowledge. A mechanic will tell you that *months since last service* matters. No algorithm will invent that from a list of dates.

#### The Usual Repairs

**Missing values.** First ask *why* they're missing, because the gap itself may be a clue. If the hard-to-reach pumps lose readings most often, "missing" says something about the pump. The basic recipe is to fill with the median and add a yes/no column saying it was missing. Boosted trees can handle gaps directly.

**Categories.** Models need numbers. **One-hot encoding** makes one yes/no column per category. Don't just number them (Arden = 1, Brightwell = 2) for a linear model, or you've claimed that Brightwell is twice Arden. For categories with real order (small, medium, large), numbering is right. For thousands of categories (ZIP codes), look at **target encoding**, and use the library version, since a homemade one leaks labels.

**Scale.** Standardize for linear models, k-NN, SVMs, clustering, PCA and neural networks. Trees don't need it.

**Skew.** Money and counts often have a long tail. Taking the log can make a stubborn relationship straight.

**Time.** A month number says December (12) and January (1) are far apart. A sine and cosine pair puts them next to each other on a circle:

```python
import numpy as np
month = np.array([1, 6, 12])
print(np.column_stack([np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)]).round(2))
```

```text
[[ 0.5   0.87]
 [ 0.   -1.  ]
 [-0.    1.  ]]
```

January is on the first row, June on the second and December on the third. December and January are neighbors, and June is on the far side.

**Combinations and history.** Ratios (cost per unit), differences (today minus last week) and rolling averages often carry more signal than raw values. Compute them only from the past.

#### Pipelines: Do It Once, Correctly, Everywhere

Every repair above *learns* something, such as a median or a list of categories. It must learn from training rows only and then be applied identically to test rows and to next year's data. Doing that by hand is how leaks and midnight bugs happen. A **pipeline** bundles the steps and the model into one object:

```python
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.DataFrame({
    "vibration": [2.1, np.nan, 4.8, 3.0, 5.2, 2.4],
    "age":       [3, 11, 18, 7, 22, 2],
    "maker":     ["Arden", "Corvane", "Corvane", "Arden", "Brightwell", "Arden"],
    "failed":    [0, 0, 1, 0, 1, 0]})

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                          StandardScaler()), ["vibration", "age"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["maker"])])
pipe = Pipeline([("prep", prep), ("model", LogisticRegression())])
pipe.fit(df.drop(columns="failed"), df["failed"])

print(list(pipe[:-1].get_feature_names_out()))
new = pd.DataFrame({"vibration": [np.nan], "age": [15], "maker": ["NeverSeen"]})
print("new pump:", pipe.predict_proba(new)[0, 1].round(3))
```

```text
['num__vibration', 'num__age', 'num__missingindicator_vibration', 'cat__maker_Arden', 'cat__maker_Brightwell', 'cat__maker_Corvane']
new pump: 0.168
```

Look at what that object handled without complaint: a pump with no vibration reading, from a maker it had never seen. The unknown maker simply gets zeros in every maker column. (The model is a toy trained on six rows; the plumbing is the point.) One `fit` call trains every step, cross-validation redoes the whole chain inside each fold, and one saved file carries it all to production.

> [!TIP]
> **If it has a `fit`, it belongs in the pipeline.** That one habit prevents most preprocessing leakage.

> **Try It Yourself (5 mins):** For each column, pick a treatment for a logistic regression: (a) shirt size S/M/L/XL; (b) country, 30 values; (c) annual revenue from \$10,000 to \$2 billion; (d) hour of day; (e) a sensor reading that's blank 15% of the time.

### 17. Classification Metrics, by Hand

A yes/no model can be right two ways and wrong two ways. Count them all and you have a **confusion matrix**. Say 1,000 machines, 40 of which really fail, and the model flags 90:

| | Model said "fail" | Model said "fine" |
| :--- | :--- | :--- |
| **Really failed** | 30 (true positives, TP) | 10 (false negatives, FN: misses) |
| **Really fine** | 60 (false positives, FP: false alarms) | 900 (true negatives, TN) |

Every common metric is a ratio of those four numbers:

- **Accuracy** $= (TP + TN)/\text{all} = 930/1000 = 93\%$. The share that's right. Notice that "never fails" would get 96%, so accuracy says this useful model is *worse than nothing*.
- **Precision** $= TP/(TP + FP) = 30/90 = 33\%$. When it raises an alarm, how often is it right?
- **Recall** (also **sensitivity**, or true positive rate) $= TP/(TP + FN) = 30/40 = 75\%$. Of the real failures, how many did it catch?
- **Specificity** $= TN/(TN + FP) = 900/960 = 93.75\%$. Of the healthy machines, how many did it leave alone?
- **F1** $= 2PR/(P + R) = 46\%$. The harmonic mean of precision and recall. It's high only when both are.

```python
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

y    = np.array([1]*40 + [0]*960)                          # 40 real failures in 1,000
pred = np.array([1]*30 + [0]*10 + [1]*60 + [0]*900)        # 30 caught, 10 missed, 60 false alarms
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
prec, rec = tp / (tp + fp), tp / (tp + fn)
print("TN FP FN TP:", tn, fp, fn, tp)
print(f"accuracy {(tp+tn)/1000:.3f}  precision {prec:.3f}  recall {rec:.3f}  "
      f"F1 {2*prec*rec/(prec+rec):.3f}  specificity {tn/(tn+fp):.4f}")
```

```text
TN FP FN TP: 900 60 10 30
accuracy 0.930  precision 0.333  recall 0.750  F1 0.462  specificity 0.9375
```

#### Which One Do I Want?

Think about which mistake hurts.

- **Misses hurt more** (disease screening, safety): watch recall.
- **False alarms hurt more** (freezing someone's bank card, deleting an email as spam): watch precision.
- **Fixed capacity** (a crew can visit 20): use **precision at k** or how many you caught in the top k.
- **You know the dollar costs:** use them, as Part 4 does.

Precision and recall pull against each other. Flag everything and recall is 100% with terrible precision. Flag only the surest case and precision looks fabulous while you miss nearly everything. So never report one without the other.

F1 is popular because it's one number, but it quietly assumes that precision and recall matter equally. That's rarely what anyone actually believes.

With more than two classes, make a bigger confusion matrix and *look at it*. "It mixes up 4s and 9s" is a finding. "F1 is 0.91" is a shrug. If you must average, **macro** treats every class equally and **micro** treats every row equally.

> **Try It Yourself (5 mins):** Of 500 emails, 100 are spam. A filter flags 90, and 80 of those are really spam. Find accuracy, precision, recall and F1. Which mistakes would your users complain about?

### 18. Curves, Thresholds, Costs and Rare Events

Most classifiers give a score, and *you* choose the cutoff, or **threshold**. Move it and all the numbers in the last section change. Curves show every cutoff at once.

#### ROC and AUC

The **ROC curve** plots recall against the false positive rate as the threshold slides. The area under it, **AUC**, has a lovely plain meaning: pick one random positive and one random negative, and AUC is the chance the model scores the positive higher. A coin flip gets 0.5, and perfect gets 1.0. You can literally count the pairs:

```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

y     = np.array([1,    0,    1,    0,    0,    1,    0,    0])
score = np.array([0.90, 0.80, 0.70, 0.55, 0.40, 0.35, 0.20, 0.10])
pairs = [(p > n) + 0.5 * (p == n) for p in score[y == 1] for n in score[y == 0]]
print("AUC by counting pairs:", round(np.mean(pairs), 3),
      " sklearn:", round(roc_auc_score(y, score), 3))
print("average precision:", round(average_precision_score(y, score), 3))
```

```text
AUC by counting pairs: 0.733  sklearn: 0.733
average precision: 0.722
```

There are 3 positives and 5 negatives, so 15 pairs, and the model orders 11 correctly. $11/15 = 0.733$.

#### Precision-Recall, for Rare Things

AUC ignores how rare the positives are. Sometimes that's handy, and sometimes it hides the pain. Here's the same model quality at three different base rates:

```python
rng = np.random.default_rng(0)
for rate in (0.5, 0.05, 0.005):
    y = (rng.random(200_000) < rate).astype(int)
    s = rng.normal(1.5 * y, 1)                             # same separation every time
    print(f"positives {rate:5.1%}: ROC AUC {roc_auc_score(y, s):.3f}   "
          f"average precision {average_precision_score(y, s):.3f}")
```

```text
positives 50.0%: ROC AUC 0.855   average precision 0.854
positives  5.0%: ROC AUC 0.854   average precision 0.335
positives  0.5%: ROC AUC 0.863   average precision 0.067
```

AUC stays about the same. **Average precision**, the area under the **precision-recall curve**, collapses, because when only one case in 200 is positive, even a decent model's alarms are mostly false.

![Two charts. The ROC curves for 50%, 5% and 0.5% positive rates lie on top of each other, while the precision-recall curves are far apart, with the rarest lowest.](figures/roc-and-pr.svg)

*Figure 7. The same skill at three levels of rarity. ROC can't tell them apart; precision-recall can.*

Use both. Compare average precision with the base rate, which is what random guessing gets. An average precision of 0.22 sounds dreadful until you learn that the base rate is 0.05.

#### Choosing the Threshold

If your probabilities are honest, you don't need to hunt for a threshold. Arithmetic gives it to you. Suppose a false alarm costs $C_{FA}$ and a miss costs $C_{M}$, compared with getting it right. Raise the flag when the expected cost of ignoring is bigger than the expected cost of acting:

$$p \, C_M > (1-p)\, C_{FA} \quad\Longrightarrow\quad p^{*} = \frac{C_{FA}}{C_{FA} + C_M}$$

```python
def best_threshold(false_alarm_cost, miss_cost):
    """Flag when p * miss_cost > (1 - p) * false_alarm_cost."""
    return false_alarm_cost / (false_alarm_cost + miss_cost)
print(best_threshold(1, 1), round(best_threshold(100, 1900), 3))
```

```text
0.5 0.05
```

Equal costs give the familiar 0.5. If a false alarm costs \$100 and a miss costs \$1,900, flag anything above 5%. That feels wrong the first time, since you'll act on things that probably won't happen. You already do this. You carry an umbrella at 30%.

#### Class Imbalance Isn't a Disease

People see 4% positives and reach for remedies: throw away negatives, duplicate positives, or invent synthetic ones (a method called **SMOTE**). Be careful. All of these change the base rate the model sees, so its probabilities come out inflated. In Section 19 we'll measure it.

In most cases, keep the data as it is, choose a metric that suits rare events, and move the threshold. The real problem is usually too few positives in *absolute* number. Thirty failures are thirty failures, however you copy them. Discarding some negatives to save training time is fine, provided you recalibrate afterward.

> **Try It Yourself (5 mins):** (a) Scores are 0.9, 0.7, 0.6, 0.4, 0.2 with truth 1, 0, 1, 0, 0. Compute AUC by counting pairs. (b) A missed fraud costs \$400 and a false alarm costs \$25 in staff time. What's the break-even probability?

### 19. Calibration: Does 70% Mean 70%?

If a forecaster says "70% chance of rain" on a hundred different days, it should rain on about seventy of them. That's **calibration**. A model can rank perfectly (high AUC) and still have silly probabilities. If you use the number itself, for costs, staffing or a message to a human, you need calibration too.

Here's naive Bayes, whose bad habit was promised in Section 13. Many of the features are redundant copies, so it counts the same evidence over and over:

```python
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = make_classification(20000, n_features=12, n_informative=3, n_redundant=7,
                           weights=[0.8], random_state=2)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
nb = GaussianNB().fit(Xtr, ytr)
fixed = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(Xtr, ytr)
probs = {"naive Bayes": nb.predict_proba(Xte)[:, 1],
         "naive Bayes, calibrated": fixed.predict_proba(Xte)[:, 1],
         "always say base rate": np.full(len(yte), ytr.mean())}
for name, p in probs.items():
    print(f"{name:24s} AUC {roc_auc_score(yte, p):.3f}  "
          f"Brier {brier_score_loss(yte, p):.3f}  log loss {log_loss(yte, p):.3f}")
```

```text
naive Bayes              AUC 0.908  Brier 0.128  log loss 0.849
naive Bayes, calibrated  AUC 0.907  Brier 0.093  log loss 0.299
always say base rate     AUC 0.500  Brier 0.161  log loss 0.503
```

```python
said = probs["naive Bayes"]
band = said > 0.95
print(f"when it said >95%: average claim {said[band].mean():.3f}, "
      f"actually happened {yte[band].mean():.3f}")
```

```text
when it said >95%: average claim 0.995, actually happened 0.651
```

When it claimed over 95%, averaging 99.5%, it was right 65% of the time. We've all met this person. Yet its AUC is a healthy 0.908. The *order* is good and the *numbers* are bad.

The **Brier score** is the mean squared error of the probabilities, and log loss is the penalty from Section 10. Both are lower-is-better, and both reward ranking *and* honesty. By log loss, raw naive Bayes (0.849) is worse than always quoting the base rate (0.503).

![Reliability diagram. The raw naive Bayes line falls far below the diagonal at high probabilities; after calibration the line follows the diagonal.](figures/calibration.svg)

*Figure 8. A reliability diagram. On the dotted diagonal, the model means what it says. Below it, the model is overconfident.*

#### The Fix

**Calibrating** means learning a small correction from the model's scores to honest probabilities, using held-out data. `CalibratedClassifierCV` does it with cross-validation. The `sigmoid` method (also called Platt scaling) fits an S-curve and works with little data. The `isotonic` method fits any rising staircase and wants a thousand or more examples. AUC barely moves, since the order hardly changes.

Logistic regression is usually close to calibrated already. Boosted trees are often decent, while forests tend to shy away from 0 and 1. Don't guess. Draw the diagram.

#### What Reweighting Does to Probabilities

```python
base = LogisticRegression().fit(Xtr, ytr)
heavy = LogisticRegression(class_weight="balanced").fit(Xtr, ytr)
for name, m in [("plain", base), ("class_weight=balanced", heavy)]:
    p = m.predict_proba(Xte)[:, 1]
    print(f"{name:22s} AUC {roc_auc_score(yte, p):.3f}  "
          f"average claim {p.mean():.3f}  true rate {yte.mean():.3f}")
```

```text
plain                  AUC 0.916  average claim 0.201  true rate 0.202
class_weight=balanced  AUC 0.916  average claim 0.336  true rate 0.202
```

`class_weight="balanced"` leaves the ranking untouched here but makes the model claim 34% on average when the truth is 20%. If you feed that to the cost formula above, you'll send trucks everywhere.

> **Try It Yourself (4 mins):** A model gave ten customers a 0.3 chance of leaving, and six left. It gave ten others 0.8, and eight left. (a) Where is it miscalibrated, and in which direction? (b) Compute the Brier score for those 20 customers.

### 20. Regression Metrics: How Far Off, and Which Way?

For numeric predictions, the question is how far off you were. Five homes, in tens of thousands of dollars, with one that got away:

```python
import numpy as np
y    = np.array([10., 12., 15., 20., 40.])
pred = np.array([11., 11., 16., 18., 30.])
err = pred - y
print("MAE ", np.abs(err).mean())
print("RMSE", np.sqrt((err**2).mean()).round(3))
print("MAPE", f"{(np.abs(err) / y).mean():.1%}")
print("R2  ", (1 - (err**2).sum() / ((y - y.mean())**2).sum()).round(3))
print("bias", err.mean())
```

```text
MAE  3.0
RMSE 4.626
MAPE 12.0%
R2   0.818
bias -2.2
```

- **MAE** (mean absolute error) is the average miss, 3.0. It's in the same units as the thing you predict, and anybody can understand it.
- **RMSE** (root mean squared error) is 4.6. Squaring lets the one miss of 10 dominate. Use it when big misses are disproportionately bad. If RMSE is far above MAE, you have a few large errors to investigate.
- **MAPE** (mean absolute percentage error) is 12%. It's popular in business, but it blows up near zero and quietly favors models that guess low.
- **$R^2$** is the share of variation explained, compared with always guessing the mean. 1 is perfect, 0 is no better than the mean, and negative is worse, which is allowed and embarrassing.
- **Bias** (mean error) is −2.2: on average, this model guesses low. Two models with the same MAE can have very different bias. If you're ordering stock, that's the difference between empty shelves and full warehouses.

The metric quietly decides what the model predicts. Minimizing squared error gives you the *mean*. Minimizing absolute error gives you the *median*. With skewed data those are different numbers. And if running short costs more than running over, you can predict a high percentile on purpose, using **quantile regression**.

Whatever you choose, plot predicted against actual and look at the points. A single number can't tell you that all the big errors are on one street.

> **Try It Yourself (4 mins):** Actual: 100, 200, 300. Predicted: 110, 190, 330. Compute MAE, RMSE, MAPE and bias. If the first actual had been 1 and its prediction 11, which metric goes haywire?

### 21. Tuning Without Fooling Yourself

**Hyperparameters** are the settings you choose before training: the tree size, the learning rate, `alpha`. The parameters are what training finds. **Tuning** means searching for good settings, and the trick is to do it without quietly training on your validation data.

#### Search Methods

- **By hand**, one dial at a time. It's underrated for learning what each dial does.
- **Grid search** tries every combination. Four settings with five values each is 625 runs, so it gets silly fast.
- **Random search** tries random combinations. It's usually the better deal, because often only one or two dials matter, and random search tries more distinct values of each.
- **Smarter search** (Optuna, or scikit-learn's successive halving) spends its effort where results look promising. Worth it when each run is expensive.

Search things like learning rates and penalties on a log scale: 0.01, 0.03, 0.1, 0.3.

```python
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=0),
    {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(4, 32),
     "min_samples_leaf": randint(5, 60), "l2_regularization": loguniform(1e-3, 10)},
    n_iter=25, scoring="neg_log_loss", random_state=0,
    cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(Xtr, ytr)
print({k: round(float(v), 3) for k, v in search.best_params_.items()})
print("best CV log loss:", round(-search.best_score_, 3),
      " held-out log loss:", round(-search.score(Xte, yte), 3))
```

```text
{'l2_regularization': 0.01, 'learning_rate': 0.071, 'max_leaf_nodes': 7.0, 'min_samples_leaf': 28.0}
best CV log loss: 0.091  held-out log loss: 0.144
```

The best cross-validated log loss was 0.091, but on held-out data it was 0.144. Some of that gap is just the luck of a 143-row test set. Some is the **winner's curse**: the best of 25 tries is partly the luckiest. Here's that effect with nothing else mixed in:

```python
rng = np.random.default_rng(0)
truth = rng.integers(0, 2, 200)
scores = [(rng.integers(0, 2, 200) == truth).mean() for _ in range(500)]   # coin-flip "models"
print(f"best of 500 random guessers: {max(scores):.3f}")
```

```text
best of 500 random guessers: 0.615
```

Five hundred coin-flippers, and the best "model" is 61.5% accurate. On new data it would be 50%. Somebody somewhere is writing a press release about it.

#### Good Habits

1. **Set a budget** before you start. "25 runs, then stop."
2. **Tune the metric you actually care about**, or log loss if you need probabilities.
3. **Prefer a plateau to a peak.** If neighboring settings score nearly as well, the choice is sturdy. If they don't, you've found luck.
4. **Within noise, choose the simpler model.**
5. **Write down every run**, including the failures. A text file is fine. **Experiment trackers** such as MLflow do it for you.
6. **When tuning stops helping, go back to the data.** It almost always has more to give.

> **Try It Yourself (4 mins):** (a) How many model fits does a grid of 4 × 3 × 5 settings need with 5-fold CV? (b) Configuration A scores 0.842 ± 0.015 with 3 features and B scores 0.846 ± 0.016 with 60. Which do you ship, and why?

### 22. Clustering: Finding Groups Nobody Labeled

**Clustering** sorts unlabeled things into groups of similar items. It's useful for exploring customers, spotting kinds of failure, or organizing a big pile of documents.

#### k-Means in Eight Lines

Pick $k$ starting centers. Then repeat two steps: each point joins its nearest center, and each center moves to the middle of its members.

```python
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

def kmeans(X, k, steps=20, seed=0):
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]
    for _ in range(steps):
        label = ((X[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)    # join nearest
        centers = np.array([X[label == j].mean(axis=0) for j in range(k)])  # recenter
    return label, centers

X, true = make_blobs(300, centers=[[0, 0], [5, 1], [2, 5]], random_state=0)
label, centers = kmeans(X, 3)
print("centers:", centers.round(1).tolist(),
      " match with truth:", round(adjusted_rand_score(true, label), 3))
```

```text
centers: [[4.8, 0.9], [-0.0, 0.2], [1.9, 5.0]]  match with truth: 0.941
```

It found the three groups we planted at (0, 0), (5, 1) and (2, 5). The match score is the **adjusted Rand index**: 1 is perfect agreement and about 0 is random.

But who said three? Usually you must choose $k$. Two helpers are **inertia**, the total squared distance to the centers (look for the "elbow" where improvement slows), and the **silhouette score**, which compares how close each point is to its own group versus the next one:

```python
for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    print(k, "inertia", round(m.inertia_), " silhouette", round(silhouette_score(X, m.labels_), 3))
```

```text
2 inertia 1783  silhouette 0.442
3 inertia 584  silhouette 0.616
4 inertia 493  silhouette 0.49
5 inertia 422  silhouette 0.43
6 inertia 348  silhouette 0.396
```

Both point to 3. Real data is rarely this polite.

#### When Blobs Aren't Blobs

k-means assumes round groups of similar size. **DBSCAN** instead grows groups through dense areas and leaves loners marked as noise. You don't pick $k$, but you do pick a neighborhood radius.

```python
M, t = make_moons(400, noise=0.06, random_state=0)
km = KMeans(2, n_init=10, random_state=0).fit_predict(M)
db = DBSCAN(eps=0.2).fit_predict(M)
print("moons, k-means:", round(adjusted_rand_score(t, km), 2),
      " DBSCAN:", round(adjusted_rand_score(t, db), 2))
```

```text
moons, k-means: 0.27  DBSCAN: 1.0
```

![Two interlocking crescents. k-means cuts straight across both; DBSCAN assigns each crescent its own group.](figures/clusters.svg)

*Figure 9. Same points, two ideas of what a "group" is. Neither is wrong in general. One is wrong here.*

**HDBSCAN** is a sturdier relative of DBSCAN that copes with groups of different density, and scikit-learn includes it. **Hierarchical clustering** builds a family tree of merges you can cut at any height.

> [!CAUTION]
> **Clustering always finds clusters.** Give k-means a shapeless cloud and ask for five groups, and you'll get five confident groups. Check that they're stable (rerun on half the data), that they differ on something you *didn't* cluster on, and that somebody can use them. Scale the features first, or the one with the biggest numbers decides everything.

> **Try It Yourself (5 mins):** Run k-means by hand on 1, 2, 3, 10, 11, 12 with starting centers 1 and 2. How many rounds until nothing changes, and where do the centers end up?

### 23. PCA, t-SNE and UMAP: Maps of High-Dimensional Data

You can't look at 64 columns, but you can look at two. **Dimension reduction** squeezes many columns into a few while trying to keep what matters.

#### PCA: The Best Flat Shadow

**Principal component analysis** (PCA) finds the directions in which the data varies most and projects onto them. It's a shadow puppet: turn the object until the shadow shows the most shape. (The Linear Algebra guide's §27 derives it; one call to the **singular value decomposition** does the work.)

```python
import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
Xc = X - X.mean(axis=0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
share = S**2 / (S**2).sum()
print("first five components explain:", share[:5].round(3))
print("components for 90% of the variance:",
      int(np.searchsorted(share.cumsum(), 0.90)) + 1, "of 64")

from sklearn.decomposition import PCA
print("sklearn agrees:", np.allclose(PCA(5).fit(X).explained_variance_ratio_, share[:5]))
```

```text
first five components explain: [0.149 0.136 0.118 0.084 0.058]
components for 90% of the variance: 21 of 64
sklearn agrees: True
```

For the digits, 21 combined columns hold 90% of the variation of the original 64. Neighboring pixels repeat each other, so there's plenty to squeeze. PCA is good for compression, for removing redundancy before another model, and for a first look. It's linear and repeatable, and distances on the map mean something.

One caution: *varies most* isn't the same as *matters most*. The direction that predicts your target may be a quiet one that PCA throws away.

#### t-SNE and UMAP: Beautiful and Treacherous

**t-SNE** and **UMAP** draw a map in which close neighbors stay close, bending everything else as needed. They're superb at showing that groups exist.

![Three maps of handwritten digits, drawn with the digit itself as the marker. PCA shows an overlapping cloud, t-SNE and UMAP show separate islands for most digits.](figures/digit-maps.svg)

*Figure 10. The same digits, three maps, with each point drawn as its true label. None of the methods was told the labels.*

They're also easy to misread:

- **The gaps between islands and the sizes of islands mean little.** The methods stretch space on purpose.
- **Settings change the picture.** Try several values of the main dial (**perplexity** for t-SNE, `n_neighbors` for UMAP) and several seeds.
- **They can draw clumps in pure noise:**

```python
from sklearn.manifold import TSNE
noise = np.random.default_rng(0).normal(size=(300, 20))          # one shapeless blob
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for perp in (5, 30):
    Z = TSNE(perplexity=perp, random_state=0).fit_transform(noise)
    lab = KMeans(6, n_init=10, random_state=0).fit_predict(Z)
    print(f"perplexity {perp}: silhouette of 6 'clusters' "
          f"in the picture {silhouette_score(Z, lab):.2f}, "
          f"in the real data {silhouette_score(noise, lab):.2f}")
```

```text
perplexity 5: silhouette of 6 'clusters' in the picture 0.35, in the real data -0.00
perplexity 30: silhouette of 6 'clusters' in the picture 0.34, in the real data 0.01
```

That's one shapeless blob of random numbers. On the map, six "clusters" look moderately well separated (0.35). In the actual data there's nothing (about 0). So use these maps to come up with ideas, then check them in the original columns. Don't cluster the map and publish the result.

> **Try It Yourself (4 mins):** (a) Two islands on a t-SNE map are twice as far apart as two others. What can you conclude? (b) You have height in centimeters and height in inches as two columns. How many principal components carry the information? (c) Should PCA be fitted before or after splitting?

### 24. Three Quick Tours: Anomalies, Recommendations, Time Series

Each of these is a field of its own. Here's enough to start sensibly.

#### Anomaly Detection: Which One Is Weird?

If you have labeled examples of the bad thing, use classification. If you don't, look for what's unusual. An **isolation forest** makes random cuts and flags points that get separated quickly. Compare it with a humble **z-score**, the number of standard deviations from average:

```python
import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(0)
normal = rng.normal([50, 3], [4, 0.4], (500, 2))                 # temperature, vibration
odd = np.array([[50, 6.0], [75, 3.0], [58, 2.0]])
det = IsolationForest(contamination=0.01, random_state=0).fit(normal)
print("odd readings (-1 = anomaly):", det.predict(odd),
      " flagged among normal:", int((det.predict(normal) == -1).sum()))
z = np.abs((odd - normal.mean(axis=0)) / normal.std(axis=0))
print("largest z-score of each odd reading:", z.max(axis=1).round(1))
```

```text
odd readings (-1 = anomaly): [ 1  1 -1]  flagged among normal: 5
largest z-score of each odd reading: [7.8 6.4 2.6]
```

This is a nice surprise. The three odd readings are a vibration of 6.0 (7.8 standard deviations out), a temperature of 75 (6.4 out), and a mild but unusual *combination*. The isolation forest flagged only the combination and shrugged at the two wild ones! Each of those is extreme in one column and ordinary in the other, and random cuts don't always isolate that. The z-score catches the wild ones and misses the combination. So run the simple check first, then add the clever one, and test both on weirdness you planted yourself.

The hard part isn't the algorithm, though. "Unusual" isn't the same as "bad," and someone has to look at every alert.

#### Recommenders: People Like You Liked This

Picture a grid of users and items, mostly empty. **Matrix factorization** gives each user and each item a short list of numbers, learned so that multiplying them together matches the ratings we have. Then it fills in the blanks:

```python
users, items, k = 60, 40, 3
true = rng.normal(size=(users, k)) @ rng.normal(size=(items, k)).T
seen = rng.random((users, items)) < 0.35                          # we only see 35% of ratings
obs = true + rng.normal(0, 0.3, true.shape)
P, Q = rng.normal(0, 0.1, (users, k)), rng.normal(0, 0.1, (items, k))
for _ in range(20):                                # alternate: solve users, then items
    for u in range(users):
        A = Q[seen[u]]
        P[u] = np.linalg.solve(A.T @ A + 0.3 * np.eye(k), A.T @ obs[u, seen[u]])
    for i in range(items):
        A = P[seen[:, i]]
        Q[i] = np.linalg.solve(A.T @ A + 0.3 * np.eye(k), A.T @ obs[seen[:, i], i])
rmse = lambda e: np.sqrt((e**2).mean())
print(f"unseen ratings: RMSE {rmse((P @ Q.T - true)[~seen]):.2f}, "
      f"guessing the average {rmse((obs[seen].mean() - true)[~seen]):.2f}")
```

```text
unseen ratings: RMSE 0.25, guessing the average 1.84
```

Seeing only 35% of the grid, it predicts the rest far better than guessing the average. It's this good because we built the data from exactly three hidden tastes. Real people are messier.

Real recommenders wrestle with newcomers (the **cold start** problem: no history), with popularity crowding everything else out, and with feedback loops, since people can only click what you show them. Judge them with live experiments. And decide what you're optimizing: maximizing clicks and being good for people are different goals.

#### Time Series: Respect the Calendar

Forecasting has one iron rule, which is that time only runs forward. Never shuffle. And always begin with two naive forecasts, "same as last time" and "same as this time last year":

```python
t = np.arange(120)                                                # ten years of months
demand = 100 + 0.4 * t + 15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 4, 120)
train, test = demand[:108], demand[108:]
naive = np.repeat(train[-1], 12)
seasonal = train[-12:]                                            # same month last year
A = lambda t: np.column_stack([np.ones(len(t)), t, np.sin(2*np.pi*t/12), np.cos(2*np.pi*t/12)])
linear = A(t[108:]) @ np.linalg.lstsq(A(t[:108]), train, rcond=None)[0]
for name, f in [("last value", naive), ("same month last year", seasonal),
                ("trend + season", linear)]:
    print(f"{name:22s} MAE {np.abs(f - test).mean():.1f}")
```

```text
last value             MAE 16.5
same month last year   MAE 5.1
trend + season         MAE 3.9
```

Ten years of invented monthly demand with a trend and a season. "Same month last year" gets most of the way there, and a small regression with a trend and a yearly wave does better. Classic tools have names like exponential smoothing and ARIMA. Boosted trees with lagged values as features are strong when you have many related series. Whatever you use, forecast a *range*. A single number will be wrong, and people will remember.

> **Try It Yourself (5 mins):** (a) Your anomaly detector flags 1% of 50,000 daily events, and about 10 per day are truly bad. If it catches all 10, what share of alerts is real? (b) Sales for the last four quarters were 80, 100, 120, 150. Give the naive and seasonal-naive forecasts for next quarter.

## Part 4: Which Pumps Need a Visit? A Complete Project

Time to do the whole thing. Cedar Hollow Water is a fictional small utility with 240 pumps. When a pump fails without warning, it's an emergency: overtime, rented equipment, unhappy customers. Jordan runs the maintenance crew. Priya is the analyst who gets to answer Jordan's question: *which pumps should we look at this month?*

The data is synthetic, generated by `code/pumps/pumpdata.py`, and all the dollar figures are invented. That buys us something you never get at work. We know the true failure probability of every pump, so at the end we can see how close the model came to the best possible answer. We'll keep that hidden until then, and we'll make a mistake on the way that's worth making once.

### 25. Step 1: The Brief, the Costs and the Data

Priya starts with the five questions from Section 4, not with code.

| Question | Answer |
| :--- | :--- |
| What decision? | Which pumps Jordan's crew visits each month |
| One row, one label? | One pump in one month; label is 1 if it fails in the next 30 days |
| When, knowing what? | On the first morning of the new month, using readings through the month just ended |
| What do mistakes cost? | See below |
| What happens now? | About 20 visits a month, chosen by habit and hunch |

Jordan supplies the costs. A visit costs about \$900. If the crew finds trouble, a planned repair is about \$3,000. An emergency failure is about \$14,000. And visits aren't perfect: Jordan reckons they prevent the failure 8 times out of 10.

So when is a visit worth it? If the chance of failure is $p$, not visiting costs $14{,}000\,p$ on average. Visiting costs \$900, plus, when there's trouble, \$3,000 with 80% success or \$14,000 with 20%. Set the two equal and the break-even point is

$$p^{*} = \frac{900}{0.8 \times (14{,}000 - 3{,}000)} = 0.102$$

```python
from pumplib import P_STAR
print("worth a visit when the chance of failure is above", round(P_STAR, 3))
```

```text
worth a visit when the chance of failure is above 0.102
```

That little number, agreed on with the customer before any modeling, will do more work than any algorithm in this guide.

#### Look Before You Model

```python
from pumpdata import make_pumps
df, _ = make_pumps()                     # the second item is the hidden truth; hands off
hours = [c for c in df.columns if c.startswith("service_hours")]      # Section 27 looks at these
df = df.drop(columns=hours)
print(df.shape, "| pumps:", df.pump_id.nunique(),
      "| months:", df.month.min(), "to", df.month.max())
print(df.iloc[240 * 30 + 5].to_string())
```

```text
(11520, 13) | pumps: 240 | months: 2022-01 to 2025-12
pump_id                        P005
month                       2024-07
station                         S06
pump_type               submersible
supplier                      Arden
age_years                      14.1
run_hours                     436.0
starts_per_day                  5.5
vibration_mm_s                 4.37
motor_temp_c                   61.8
flow_ratio                    0.908
months_since_service              4
fails_next_30d                    0
```

Four years of monthly records with 13 columns. Now the basic questions: how rare is a failure, what's missing, and does anything jump out?

```python
print("failure rate:", round(df.fails_next_30d.mean(), 4),
      "| per month:", round(df.groupby("month").fails_next_30d.sum().mean(), 1))
print("missing vibration by type:")
print(df.vibration_mm_s.isna().groupby(df.pump_type).mean().round(3).to_string())
print("failure rate by supplier:")
print(df.groupby("supplier").fails_next_30d.agg(["mean", "size"]).round(3).to_string())
```

```text
failure rate: 0.045 | per month: 10.8
missing vibration by type:
pump_type
booster        0.030
centrifugal    0.031
submersible    0.220
failure rate by supplier:
             mean  size
supplier               
Arden       0.045  4896
Brightwell  0.042  4512
Corvane     0.050  2112
```

Three findings. Failures are rare: 4.5% of pump-months, about 11 a month. Submersible pumps lose their vibration reading 22% of the time, because the sensors sit at the bottom of a well. So the gaps aren't random, and we'll keep a "was missing" flag. And supplier differences are small.

#### Decide the Splits Now

The model will predict the future, so the splits go by date. June's label is decided by what happens in July, which is already validation territory, so a gap month sits between the piles.

```python
train = df[df.month <= "2024-05"]        # labels for May are only known at the end of June
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
test  = df[df.month >= "2025-01"]
for name, d in [("train", train), ("valid", valid), ("test", test)]:
    print(f"{name}: {len(d):5d} rows, {d.fails_next_30d.sum():3d} failures")
```

```text
train:  6960 rows, 278 failures
valid:  1200 rows,  69 failures
test:  2880 rows, 144 failures
```

The test set is 2025. Nobody looks at it until Section 30.

> [!NOTE]
> **Rows aren't the sample size that matters.** The training set has 6,960 rows but only 278 failures. Those 278 are what the model learns from, so keep it simple.

> **Try It Yourself (4 mins):** (a) Recompute the break-even probability if a visit costs \$1,500. (b) What if visits prevented every failure? (c) Why would it be a mistake to let June 2024 into the training set when validation starts in July?

### 26. Step 2: A Baseline Jordan Would Believe

Priya writes two small helpers first, because everything from here on is scored with them. One turns a list of visits into dollars; the other picks the top $k$ pumps each month. They live in `code/listings/pumplib.py`, next to the preprocessing from Section 16 (`prep`) and the lists of columns (`NUM` and `CAT`):

```python
VISIT, PLANNED, EMERGENCY = 900, 3000, 14000        # dollars
WORKS = 0.8                                         # share of failures a visit prevents

def cost(y, visit):
    """Dollars spent on these pump-months, on average, if we visit where visit is True."""
    y, visit = np.asarray(y, bool), np.asarray(visit, bool)
    visited_fail = WORKS * PLANNED + (1 - WORKS) * EMERGENCY
    return visit.sum() * VISIT + (y & visit).sum() * visited_fail + (y & ~visit).sum() * EMERGENCY


def top_per_month(months, score, k=20):
    """True for the k highest scores within each month."""
    months, score = np.asarray(months.astype(str)), np.asarray(score)
    pick = np.zeros(len(score), bool)
    for m in np.unique(months):
        rows = np.flatnonzero(months == m)
        pick[rows[np.argsort(-score[rows], kind="stable")[:k]]] = True
    return pick
```

Before any model, she tries the spreadsheet test: sort by one column, visit the top 20.

```python
from pumpdata import make_pumps
from pumplib import cost, top_per_month
import numpy as np

df, _ = make_pumps()
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
y = valid.fails_next_30d
rng = np.random.default_rng(0)
rules = {
    "visit nobody":               np.zeros(len(valid), bool),
    "20 at random":               top_per_month(valid.month, rng.random(len(valid))),
    "20 oldest":                  top_per_month(valid.month, valid.age_years),
    "20 longest since service":   top_per_month(valid.month, valid.months_since_service),
    "20 highest vibration":       top_per_month(valid.month, valid.vibration_mm_s.fillna(0)),
}
for name, visit in rules.items():
    print(f"{name:26s} caught {y[visit].sum():2d} of {y.sum()}   "
          f"cost per month ${cost(y, visit) / 5:,.0f}")
```

```text
visit nobody               caught  0 of 69   cost per month $193,200
20 at random               caught  5 of 69   cost per month $202,400
20 oldest                  caught  4 of 69   cost per month $204,160
20 longest since service   caught 19 of 69   cost per month $177,760
20 highest vibration       caught 25 of 69   cost per month $167,200
```

Read it slowly, because it's full of lessons.

- **Doing nothing costs \$193,200 a month** in emergencies. That's the real baseline.
- **Random visits make it worse.** At \$900 each, visiting pumps blindly costs more than it saves.
- **"The oldest pumps" is no better than random.** It's what everyone on the crew assumed. In this data, the pump's age matters far less than wear since its last service.
- **"Highest vibration" is good.** It finds 25 of 69 failures and saves \$26,000 a month compared with doing nothing.

Jordan can do that last one tomorrow with a spreadsheet, and *should*. That's the first deliverable: useful, free, and understood by everybody. The model now has a real opponent.

> **Try It Yourself (4 mins):** Check the first row by hand: 69 failures over five months at \$14,000 each. Then check "20 highest vibration": 25 caught, 44 missed, 100 visits. (A caught failure costs, on average, $0.8 \times 3{,}000 + 0.2 \times 14{,}000$.)

### 27. Step 3: A Model That's Too Good

The maintenance system's export has another promising column, `service_hours_qtr`: technician hours logged on the pump this quarter. More hours must mean a troublesome pump, right? Priya includes it, takes a quick random split, and fits gradient boosting.

```python
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
target = "fails_next_30d"
def auc(model, rows, cols):
    return roc_auc_score(rows[target], model.predict_proba(rows[cols])[:, 1])

history = df[df.month <= "2024-11"]
first = NUM[:-1] + ["service_hours_qtr"]           # everything the export gave us
A, B = train_test_split(history, test_size=0.25, random_state=0)
gb = make_pipeline(prep(first), HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=0))
gb.fit(A[first + CAT], A.fails_next_30d)
print("AUC:", round(auc(gb, B, first + CAT), 3))
```

```text
AUC: 0.91
```

AUC 0.91! For a noisy mechanical problem where the best single reading is only modestly useful, that's spectacular. One of Priya's colleagues suggests cake. Priya, who has read Section 6, gets suspicious and checks what the model is leaning on. **Permutation importance** shuffles one column at a time and measures how much the score drops:

```python
imp = permutation_importance(gb, B[first + CAT], B.fails_next_30d, scoring="roc_auc",
                             n_repeats=5, random_state=0)
for name, v in sorted(zip(first + CAT, imp.importances_mean), key=lambda t: -t[1])[:5]:
    print(f"{name:22s} {v:.3f}")
```

```text
service_hours_qtr      0.144
months_since_service   0.077
flow_ratio             0.030
motor_temp_c           0.008
vibration_mm_s         0.005
```

One column does about twice the work of the next, and it isn't a sensor. So she looks at a single pump that failed:

```python
pump = df[df.pump_id == df[(df.fails_next_30d == 1) & (df.month == "2023-04")].pump_id.iloc[0]]
print(pump[(pump.month >= "2023-03") & (pump.month <= "2023-07")][
    ["month", "fails_next_30d", "service_hours_qtr", "service_hours_trailing90"]
    ].to_string(index=False))
```

```text
  month  fails_next_30d  service_hours_qtr  service_hours_trailing90
2023-03               0                1.2                       1.2
2023-04               1               27.0                       0.5
2023-05               0               27.0                      27.2
2023-06               0               27.0                      27.0
2023-07               0                0.5                      27.1
```

There it is. In April, *before* the failure, the quarterly column already says 27 hours. The trailing 90-day column says 0.5. How could April know about 27 hours of repair work that happened in May?

Because the export was pulled *later*. "This quarter's hours" is a running total that keeps updating, and the export shows its **final** value on all three months' rows. The April row contains May's emergency repair. The label leaked into the features through a completely innocent report.

```python
pos = history.month.dt.month % 3                   # 1 = first month of a quarter, 0 = last
for p, label in [(1, "first month of quarter"), (2, "second month"), (0, "last month")]:
    h = history[pos == p]
    print(f"{label:24s} AUC of service_hours_qtr alone: "
          f"{roc_auc_score(h[target], h.service_hours_qtr):.3f}")
```

```text
first month of quarter   AUC of service_hours_qtr alone: 0.951
second month             AUC of service_hours_qtr alone: 0.959
last month               AUC of service_hours_qtr alone: 0.359
```

In the first two months of each quarter, that single column predicts failure with an AUC around 0.95. In the last month, when there's no "later this quarter" left, it's useless, even slightly backward.

![Bar chart of technician hours shown before a failure. The quarterly total shows about 20 hours in the first and second months of a quarter and 1.9 in the third; the trailing three-month column shows under 2 hours in every month.](figures/leaky-column.svg)

*Figure 11. Average hours on file for pumps about to fail. The striped bars already contain the repair that hasn't happened yet.*

#### The Part That Surprises People

Surely a proper split by date would have caught this? Let's see:

```python
fixed = NUM + CAT                                  # same model, trailing hours instead
gb2 = make_pipeline(prep(NUM), gb[-1]).fit(A[fixed], A.fails_next_30d)
print("without the leak, same random split:", round(auc(gb2, B, fixed), 3))
old, new = history[history.month <= "2024-05"], history[history.month >= "2024-07"]
for name, cols, num in [("leaky", first + CAT, first), ("clean", fixed, NUM)]:
    m = make_pipeline(prep(num), gb[-1]).fit(old[cols], old.fails_next_30d)
    print(f"{name}, tested on later months: {auc(m, new, cols):.3f}")
# What the crew's screen would really have shown on scoring day:
live = new.assign(service_hours_qtr=new.service_hours_qtr_live)
m = make_pipeline(prep(first), gb[-1]).fit(old[first + CAT], old.fails_next_30d)
q, y = m.predict_proba(live[first + CAT])[:, 1], new[target]
print(f"leaky, scored with live values: {auc(m, live, first + CAT):.3f}, "
      f"average risk claimed {q.mean():.3f}, really happened {y.mean():.3f}")
print("failures it would have flagged (risk over 0.102):", y[q > 0.102].sum(), "of", y.sum())
```

```text
without the leak, same random split: 0.83
leaky, tested on later months: 0.962
clean, tested on later months: 0.853
leaky, scored with live values: 0.851, average risk claimed 0.026, really happened 0.058
failures it would have flagged (risk over 0.102): 23 of 69
```

No! On later months the leaky model scores 0.962, even *higher*. The leak is in the data itself, so it's in every row of every split. **No cross-validation scheme can find a column that lies the same way everywhere.** Only asking "what would this cell have said on that morning?" can.

The last two lines show what production would look like. We score the leaky model using what the crew's screen would have shown on the day. Its ranking falls to 0.851, no better than the clean model. Worse, its probabilities are ruined. It claims an average risk of 2.6% when 5.8% fail, because it's waiting for repair hours that never appear in time. It would have flagged only 23 of 69 failures.

The fix is `service_hours_trailing90`: hours in the 90 days up to the end of the month, computed from dated work orders. Same idea, no time travel.

> [!WARNING]
> **Beware any column with "total," "status," "current" or "last updated" in its meaning.** Those get overwritten. Ask for the dated events underneath and compute the feature yourself, as of the prediction date.

> **Try It Yourself (5 mins):** For each column, say whether it's safe at prediction time: (a) `warranty_status` as shown in today's export; (b) count of work orders opened before the month ended; (c) `replaced_by_pump_id`; (d) average vibration of the same station over the past 3 months. How would you repair the unsafe ones?

### 28. Step 4: Honest Splits and Three Candidates

Clean features, proper dates. Priya compares three models using walk-forward validation inside the training years: train up to a date, skip a month, test on the next few, then slide forward. She decides in advance to judge by log loss, since the plan depends on honest probabilities, and to take the simplest model if it's close.

```python
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep, cost, top_per_month
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
months = np.array(sorted(df.month.unique()))
F, target = NUM + CAT, "fails_next_30d"
folds = [("2022-12", "2023-02", "2023-06"), ("2023-06", "2023-08", "2023-12"),
         ("2023-12", "2024-02", "2024-05")]            # train up to, test from, test to

def walk_forward(model, features=F):
    out = []
    for upto, start, end in folds:
        a, b = df[df.month <= upto], df[(df.month >= start) & (df.month <= end)]
        p = model.fit(a[features], a[target]).predict_proba(b[features])[:, 1]
        y = b[target]
        out.append([roc_auc_score(y, p), average_precision_score(y, p), log_loss(y, p)])
    return np.mean(out, axis=0)

models = {
    "logistic regression": make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000)),
    "random forest": make_pipeline(prep(), RandomForestClassifier(
        400, min_samples_leaf=20, n_jobs=4, random_state=0)),
    "gradient boosting": make_pipeline(prep(), HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=80, max_leaf_nodes=6, min_samples_leaf=60, random_state=0)),
}
print("                       AUC    AP     log loss")
for name, m in models.items():
    print(f"{name:20s} {walk_forward(m).round(3)}")
```

```text
                       AUC    AP     log loss
logistic regression  [0.847 0.224 0.144]
random forest        [0.84  0.223 0.146]
gradient boosting    [0.826 0.209 0.15 ]
```

It's basically a three-way tie, with logistic regression a nose ahead on every column. And 0.85 replaces the fantasy 0.91. (Average precision of 0.22 looks low, but the base rate is about 0.05, so it's several times better than guessing.)

Why didn't boosting win, after its triumph in Section 15? With fewer than 300 failures, there isn't enough evidence to learn fancy interactions reliably. And underneath, this problem *is* mostly additive: more wear, more risk. Flexible models earn their flexibility when there's lots of data and real curviness. Here there's little of either.

Next, the validation months, scored in dollars:

```python
train = df[df.month <= "2024-05"]
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
y = valid[target]
for name, m in models.items():
    p = m.fit(train[F], train[target]).predict_proba(valid[F])[:, 1]
    visit = top_per_month(valid.month, p)
    print(f"{name:20s} caught {y[visit].sum():2d} of {y.sum()}   "
          f"cost per month ${cost(y, visit) / 5:,.0f}")
```

```text
logistic regression  caught 27 of 69   cost per month $163,680
random forest        caught 29 of 69   cost per month $160,160
gradient boosting    caught 31 of 69   cost per month $156,640
```

Now boosting looks best, by four failures out of 69. Tempting! But the walk-forward test, with more failures in it, said the opposite, and four failures is well within luck. This is exactly the moment to follow the rule you wrote down earlier. Priya picks logistic regression: simplest, best log loss, easiest to explain to Jordan.

> **Try It Yourself (4 mins):** (a) The first fold trains through 2022-12 and tests from 2023-02. What would go wrong if it tested from 2023-01? (b) Name one piece of evidence that would change Priya's mind and make boosting worth it.

### 29. Step 5: Calibration, and a Better Question Than "Top 20"

The plan is to visit when the risk is over 0.102, so the probabilities must mean what they say. She sorts the validation rows by predicted risk and compares claim with reality in five equal groups:

```python
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, P_STAR, prep, cost, top_per_month
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
train = df[df.month <= "2024-05"]
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(train[F], train[target])
p, y = model.predict_proba(valid[F])[:, 1], valid[target].to_numpy()

order = np.argsort(p)
for group in np.array_split(order, 5):
    print(f"model said {p[group].mean():.3f}   really happened {y[group].mean():.3f}")
```

```text
model said 0.002   really happened 0.000
model said 0.008   really happened 0.013
model said 0.021   really happened 0.021
model said 0.052   really happened 0.054
model said 0.211   really happened 0.200
```

That's very good. The riskiest fifth were given an average of 21% and failed 20% of the time. The safest fifth were given 0.2%, and none failed. No recalibration needed.

Now, how many pumps should the crew visit? Twenty was a habit. The numbers have an opinion:

```python
for k in (0, 10, 20, 40, 80, 240):
    visit = top_per_month(valid.month, p, k)
    print(f"visit {k:3d} a month: caught {y[visit].sum():2d}, "
          f"cost per month ${cost(y, visit) / 5:,.0f}")
over = p > P_STAR
print(f"visit everything above {P_STAR:.3f}: {over.sum() / 5:.0f} a month, "
      f"caught {y[over].sum()}, cost per month ${cost(y, over) / 5:,.0f}")
```

```text
visit   0 a month: caught  0, cost per month $193,200
visit  10 a month: caught 15, cost per month $175,800
visit  20 a month: caught 27, cost per month $163,680
visit  40 a month: caught 41, cost per month $157,040
visit  80 a month: caught 59, cost per month $161,360
visit 240 a month: caught 69, cost per month $287,760
visit everything above 0.102: 40 a month, caught 45, cost per month $150,180
```

![Cost per month against the number of pumps visited. The model's line dips lowest between about 35 and 65 visits; the highest-vibration line is above it from 30 visits on; a star marks the threshold plan at 40 visits and about 150 thousand dollars.](figures/cost-curve.svg)

*Figure 12. Cost on the validation months. Visiting too few pumps wastes the model; visiting too many wastes the crew.*

Look at the last line. The threshold plan averages 40 visits a month, the same as the "40 a month" row, yet catches 45 failures instead of 41 and costs \$7,000 less. Why? Because it isn't the *same* 40 every month. It sends the crew out more in bad months and less in quiet ones.

Priya takes this to Jordan: "Can the crew flex between about 10 and 45 visits?" Jordan thinks so, if there's a week's notice. **That conversation is part of the model.** If the answer had been "20, no more," the right design would have been the top 20.

They freeze the plan and write it down: logistic regression, these features, `alpha=10`, visit everything over 0.102. No more changes.

> **Try It Yourself (4 mins):** Using the table, what does it cost per month to go from 20 to 40 visits, and how many more failures are caught over the five months? Why does visiting all 240 cost more than visiting nobody?

### 30. Step 6: One Final Test, and a Model Card

The choices are frozen, so Priya retrains on everything through November 2024 and opens the 2025 test set. Once.

```python
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, P_STAR, prep, cost, top_per_month
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

df, truth = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
fit_on = df[df.month <= "2024-11"]                     # train + validation; choices are frozen
is_test = (df.month >= "2025-01").to_numpy()
test, y = df[is_test], df[is_test][target].to_numpy()
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(fit_on[F], fit_on[target])
p = model.predict_proba(test[F])[:, 1]
print(f"AUC {roc_auc_score(y, p):.3f}  average precision {average_precision_score(y, p):.3f}  "
      f"base rate {y.mean():.3f}  Brier {brier_score_loss(y, p):.4f}  "
      f"mean prediction {p.mean():.3f}")
over = p > P_STAR                                      # the frozen plan
def rule(col, k): return top_per_month(test.month, test[col].fillna(0), k)
plans = {
    "visit nobody": np.zeros(len(y), bool),
    "20 highest vibration": rule("vibration_mm_s", 20),
    "30 highest vibration": rule("vibration_mm_s", 30),
    "30 longest since service": rule("months_since_service", 30),
    "model's top 20": top_per_month(test.month, p, 20),
    f"model, everything over {P_STAR:.3f}": over,
}
for name, v in plans.items():
    print(f"{name:32s} visits/month {v.sum() / 12:4.1f}  "
          f"caught {y[v].sum():3d} of {y.sum()}  cost/month ${cost(y, v) / 12:,.0f}")
per_month = np.bincount(test.month.dt.month, weights=over)[1:].astype(int)
print("model's visits, January to December:", per_month.tolist())
```

```text
AUC 0.811  average precision 0.223  base rate 0.050  Brier 0.0428  mean prediction 0.046
visit nobody                     visits/month  0.0  caught   0 of 144  cost/month $168,000
20 highest vibration             visits/month 20.0  caught  36 of 144  cost/month $159,600
30 highest vibration             visits/month 30.0  caught  46 of 144  cost/month $161,267
30 longest since service         visits/month 30.0  caught  49 of 144  cost/month $159,067
model's top 20                   visits/month 20.0  caught  50 of 144  cost/month $149,333
model, everything over 0.102     visits/month 29.8  caught  75 of 144  cost/month $139,850
model's visits, January to December: [10, 15, 18, 32, 33, 39, 42, 44, 38, 43, 29, 15]
```

AUC is 0.811, down from about 0.85 in validation. Some decline is normal: 2025 is a new year, and earlier scores helped pick the model. In dollars it holds up very well. The plan costs \$139,850 a month against \$168,000 for doing nothing and \$161,267 for the same number of visits chosen by vibration. It catches 75 of 144 failures. It also misses 69, nearly half. Say that out loud too, before somebody else does.

Notice the visits by month: 10 in January, 44 in August. Nobody told the model about seasons, but pumps work harder in summer and wear faster.

#### Is It Luck?

One year is one roll of the dice. The **bootstrap** estimates how much the savings could wobble: resample the pumps with replacement 2,000 times and recompute. We resample whole pumps, since rows from the same pump aren't independent.

```python
pumps = test.pump_id.to_numpy()
rows = {q: np.flatnonzero(pumps == q) for q in np.unique(pumps)}
def saving(plan, other, reps=2000):
    rng, out = np.random.default_rng(0), []
    for _ in range(reps):                              # resample whole pumps, not rows
        r = np.concatenate([rows[q] for q in rng.choice(list(rows), len(rows))])
        out.append((cost(y[r], other[r]) - cost(y[r], plan[r])) / 12)
    return np.mean(out), *np.percentile(out, [2.5, 97.5])
for name in ("30 highest vibration", "30 longest since service"):
    mean, lo, hi = saving(over, plans[name])
    print(f"saving vs. {name}: ${mean:,.0f} a month (95% interval ${lo:,.0f} to ${hi:,.0f})")
```

```text
saving vs. 30 highest vibration: $21,368 a month (95% interval $13,539 to $29,501)
saving vs. 30 longest since service: $19,026 a month (95% interval $9,997 to $27,950)
```

The savings against either simple rule are clearly above zero, probably somewhere from \$10,000 to \$30,000 a month. That's the honest way to say it: a range, not a brag. It covers luck in *which pumps* we happened to have. It doesn't cover the future being different.

#### Opening the Envelope

Now for the treat that only synthetic data allows. What would someone get who knew each pump's *true* failure probability?

```python
q = truth[is_test]
print(f"perfect knowledge of the true risk: AUC {roc_auc_score(y, q):.3f}, "
      f"catches {y[q > P_STAR].sum()}, cost/month ${cost(y, q > P_STAR) / 12:,.0f}")
```

```text
perfect knowledge of the true risk: AUC 0.857, catches 84, cost/month $135,125
```

Perfect knowledge scores an AUC of only 0.857 and still misses 60 failures. The rest is pure chance, and no algorithm will ever find it. Our little logistic regression captured most of what was there to capture. When someone demands 99% on a problem like this, the correct reply is that the universe didn't put 99% in the data.

#### Does It Work for Everyone?

```python
for col in ("pump_type", "supplier"):
    for g, r in test.groupby(col).indices.items():
        print(f"{col:9s} {g:12s} rows {len(r):4d}  AUC {roc_auc_score(y[r], p[r]):.2f}  "
              f"said {p[r].mean():.3f}  happened {y[r].mean():.3f}")
```

```text
pump_type booster      rows  984  AUC 0.77  said 0.044  happened 0.047
pump_type centrifugal  rows 1104  AUC 0.85  said 0.049  happened 0.045
pump_type submersible  rows  792  AUC 0.80  said 0.044  happened 0.061
supplier  Arden        rows 1224  AUC 0.81  said 0.049  happened 0.048
supplier  Brightwell   rows 1128  AUC 0.84  said 0.046  happened 0.046
supplier  Corvane      rows  528  AUC 0.77  said 0.040  happened 0.062
```

Ranking is weaker for boosters and for supplier Corvane, and risk is understated for submersibles (said 4.4%, happened 6.1%) and Corvane (said 4.0%, happened 6.2%). The groups are small, so some of this is noise, but both belong in the monitoring plan. If the rows were people instead of pumps, this table would be the most important one in the project.

#### A Confession About Difficulty

This story has a happy ending partly because the generator was built so that sensors carry real information. Same utility, with failures that depend less on wear:

```python
weak, _ = make_pumps(signal=1.2)                       # same utility, noisier failures
a, b = weak[weak.month <= "2024-11"], weak[weak.month >= "2025-01"]
pw = model.fit(a[F], a[target]).predict_proba(b[F])[:, 1]
yw = b[target].to_numpy()
simple = top_per_month(b.month, b.vibration_mm_s.fillna(0), 30)
print(f"weak signal: AUC {roc_auc_score(yw, pw):.3f}, model ${cost(yw, pw > P_STAR) / 12:,.0f}, "
      f"30 highest vibration ${cost(yw, simple) / 12:,.0f}, nobody ${cost(yw, yw < 0) / 12:,.0f}")
```

```text
weak signal: AUC 0.689, model $141,742, 30 highest vibration $156,400, nobody $147,000
```

The model still saves about \$5,000 a month over doing nothing, which might not pay for its own upkeep. Sorting by vibration now *loses* money. Same code, same effort, different world. You can't know which world you're in until you do the honest test, and "we tried, and it isn't worth it" is a perfectly professional result.

#### The Model Card

A **model card** is a one-page label for a model, an idea introduced by Margaret Mitchell and colleagues in 2019. Here's Priya's:

| Field | Entry |
| :--- | :--- |
| **Name and version** | Cedar Hollow pump risk, v1.0, trained on data through 2024-11 |
| **What it does** | Estimates each pump's chance of failing in the next 30 days |
| **Intended use** | Choosing monthly inspection visits. A person makes the final list. |
| **Not for** | Judging technicians, skipping safety inspections required by rules, pumps from new suppliers |
| **Data** | 240 pumps, monthly records from 2022; synthetic |
| **Model** | Logistic regression, `alpha=10`, 10 inputs with missing-value flags |
| **Test (2025)** | AUC 0.811, average precision 0.223 (base rate 0.050), catches 75 of 144 failures with about 30 visits a month |
| **Value** | About \$19,000 to \$21,000 a month better than simple rules (95% interval roughly \$10,000 to \$30,000), under the stated costs |
| **Known weak spots** | Understates risk for submersibles and supplier Corvane; misses about half of failures |
| **Watch** | Sensor units, missing rate, monthly calibration; review every quarter |
| **Owner** | Priya; ask Jordan about costs |

> **Try It Yourself (5 mins):** (a) Compute precision and recall for the threshold plan in 2025, using 29.8 visits a month. (b) A manager sees precision and says "most visits are wasted!" Write a two-sentence reply using the costs.

### 31. Step 7: Ship It, Then Keep Watching

Shipping here is refreshingly dull. On the first of each month a script reads the readings, scores 240 pumps, and emails a ranked list with the top reasons. No servers, no GPUs. **Batch scoring** like this covers a surprising share of real ML.

Then the world changes. In April 2026, four stations get new vibration sensors, and the new ones report *inches per second* instead of millimeters per second. Nobody mentions it. (Nobody ever mentions it.) Every value from those stations is now 25.4 times too small.

Failure labels take a month or more to arrive, so accuracy can't warn you quickly. Watch the inputs instead. The **population stability index** (PSI) compares the shape of a column now with its shape in training:

```python
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

def psi(ref, new, bins=10):
    """Population stability index: 0 = same shape; bigger = more drift."""
    ref, new = ref[~np.isnan(ref)], new[~np.isnan(new)]
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    share = lambda v: np.bincount(np.searchsorted(edges, v), minlength=bins) / len(v) + 1e-4
    a, b = share(ref), share(new)
    return ((b - a) * np.log(b / a)).sum()

df, _ = make_pumps(months=54)                          # six extra months: 2026-01 to 2026-06
F, target = NUM + CAT, "fails_next_30d"
fit_on = df[df.month <= "2025-11"]
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(fit_on[F], fit_on[target])

live = df[df.month >= "2026-01"].copy()
swapped = live.station.isin(["S02", "S05", "S07", "S11"]) & (live.month >= "2026-04")
live.loc[swapped, "vibration_mm_s"] /= 25.4            # new sensors report inches per second
```

```python
for month, d in live.groupby("month"):
    same = fit_on[fit_on.month.dt.month == month.month]          # the same month in earlier years
    drift = lambda col, ref: psi(ref[col].to_numpy(), d[col].to_numpy())
    print(f"{month}  vibration {drift('vibration_mm_s', fit_on):.2f}  "
          f"motor temp {drift('motor_temp_c', fit_on):.2f}"
          f"  (vs. same month: {drift('motor_temp_c', same):.2f})  "
          f"mean prediction {model.predict_proba(d[F])[:, 1].mean():.3f}")
```

```text
2026-01  vibration 0.05  motor temp 1.58  (vs. same month: 0.09)  mean prediction 0.036
2026-02  vibration 0.01  motor temp 0.97  (vs. same month: 0.05)  mean prediction 0.036
2026-03  vibration 0.03  motor temp 0.45  (vs. same month: 0.07)  mean prediction 0.039
2026-04  vibration 0.45  motor temp 0.19  (vs. same month: 0.02)  mean prediction 0.043
2026-05  vibration 0.51  motor temp 0.61  (vs. same month: 0.05)  mean prediction 0.052
2026-06  vibration 0.46  motor temp 1.42  (vs. same month: 0.03)  mean prediction 0.050
```

A common rule of thumb reads PSI below 0.1 as stable and above 0.25 as worth investigating. Vibration jumps from 0.03 to 0.45 in April. Caught it!

But look at motor temperature: 1.58 in January, and nothing is wrong. It's *winter*. One month was compared with all months. Compare January with earlier Januaries and it drops to 0.09. **An alarm that cries wolf gets muted**, so compare like with like. Notice also that the average prediction barely moved. If that had been the only monitor, no one would have known.

![Line chart of PSI for January to June 2026. Motor temperature stays below 0.1. Vibration jumps from near zero to above 0.4 in April, when new sensors were installed, and stays there.](figures/drift.svg)

*Figure 13. Drift by month, each compared fairly. The solid line with circles is vibration.*

A cheaper check would have caught it on day one, with no statistics at all:

```python
q = live[live.month >= "2026-04"]
auc = lambda rows: roc_auc_score(rows[target], model.predict_proba(rows[F])[:, 1])
fixed = q.copy()
fixed.loc[swapped[q.index], "vibration_mm_s"] *= 25.4
print(f"AUC April-June, wrong units: {auc(q):.3f}   units fixed: {auc(fixed):.3f}")
def check(d):
    bad = d.vibration_mm_s.dropna()
    bad = bad[(bad < 0.3) | (bad > 25)]
    return f"{len(bad)} readings outside 0.3-25 mm/s" if len(bad) else "ok"
print("March:", check(live[live.month == "2026-03"]),
      "| April:", check(live[live.month == "2026-04"]))
```

```text
AUC April-June, wrong units: 0.864   units fixed: 0.896
March: ok | April: 65 readings outside 0.3-25 mm/s
```

A **range check**: vibration must be between 0.3 and 25 mm/s. The damage had been moderate, with AUC falling from 0.896 to 0.864, because the other sensors covered for the broken one. Quiet damage is the worst kind. It can go on for a year.

#### The Monthly Checklist

| Check | Act when | Done? |
| :--- | :--- | :--- |
| All 240 pumps present, columns and units as expected | Any mismatch: stop, don't score | |
| Missing rate by pump type | Doubles | |
| PSI against the same months in past years | Above 0.25 | |
| Number of pumps over the threshold | Outside 5 to 60 | |
| Last month's failures: predicted vs. happened | Off by a third, two months running | |
| Jordan's crew: did the visits find anything? | Always ask | |

One subtle trap remains. Once the model works, it changes its own data. Visited pumps get fixed and *don't* fail, so next year's training data says that high-risk pumps are fine. This is a **feedback loop**. Record which pumps were visited and what was found, and consider visiting a few at random each month so there's always an unbiased sample.

> **Try It Yourself (5 mins):** (a) Write a range check for `flow_ratio`, the actual flow divided by the rated flow. (b) After a successful year, failures fall by half. Name two very different explanations, and one piece of evidence that would tell them apart.

## Part 5: Neural Networks, From NumPy to the Edge of Modern AI

Everything so far needed *you* to supply good features. Neural networks learn their own, which is why they own images, sound and language, where nobody can say what the right columns would be. For ordinary tables they're usually more work than they're worth. We'll build one with nothing but NumPy first, because after that nothing in PyTorch looks like magic.

### 32. A Neural Network From Scratch

A **neuron** is a small logistic-regression-like unit: a weighted sum of inputs plus a bias, pushed through a bend. A **layer** is a row of neurons side by side. A **neural network** stacks layers, so each works with the outputs of the one before.

The bend, or **activation function**, is essential. Stack two straight-line layers and you get... another straight line. The popular choice is **ReLU**: keep positive numbers, turn negatives into zero. It's almost insultingly simple, and enough of those little hinges can approximate very complicated shapes.

Our network reads the 8-by-8 digits: 64 pixels in, 32 hidden neurons, 10 scores out. **Softmax** turns the 10 scores into probabilities, and **cross-entropy** charges $-\log(\text{probability given to the right digit})$. That's log loss again, for ten classes.

```python
import numpy as np

class Net:
    """One hidden layer, ReLU, softmax output, cross-entropy loss."""
    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {"W1": rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden)),
                  "b1": np.zeros(d_hidden),
                  "W2": rng.normal(0, np.sqrt(1 / d_hidden), (d_hidden, d_out)),
                  "b2": np.zeros(d_out)}

    def forward(self, X):
        p = self.p
        self.X = X
        self.z = X @ p["W1"] + p["b1"]                 # weighted sums
        self.h = np.maximum(self.z, 0)                 # ReLU: keep the positive part
        s = self.h @ p["W2"] + p["b2"]                 # one score per class
        e = np.exp(s - s.max(axis=1, keepdims=True))
        self.prob = e / e.sum(axis=1, keepdims=True)   # softmax: scores to probabilities
        return self.prob

    def loss(self, X, y):
        return -np.log(self.forward(X)[np.arange(len(y)), y]).mean()

    def backward(self, y):
        n = len(y)
        ds = self.prob.copy()
        ds[np.arange(n), y] -= 1                       # dLoss/dscores = prob - truth
        ds /= n
        dz = (ds @ self.p["W2"].T) * (self.z > 0)      # back through W2, then the ReLU
        return {"W2": self.h.T @ ds, "b2": ds.sum(axis=0),
                "W1": self.X.T @ dz, "b1": dz.sum(axis=0)}
```

#### Backprop in Plain Words

`forward` computes the answer. `backward` assigns blame. **Backpropagation** is the chain rule from calculus, applied from the end to the start:

1. At the output, the blame is *prediction minus truth*. That's the same friendly formula as in linear and logistic regression.
2. Send it back through the last weights: a hidden neuron that contributed a lot gets a lot of blame.
3. At each ReLU, blame passes only if the neuron was switched on.
4. Each weight's gradient is *(what came in) × (blame going out)*.

That's all of it. The matrix version does it for a whole batch at once.

It's also easy to get subtly wrong, so nudge every parameter and compare, as in Section 9:

```python
rng = np.random.default_rng(1)
X, y = rng.normal(size=(6, 4)), rng.integers(0, 3, 6)
net = Net(4, 5, 3)
net.loss(X, y)
g = net.backward(y)
worst = 0
for name, W in net.p.items():
    for i in np.ndindex(W.shape):
        old, eps = W[i], 1e-5
        W[i] = old + eps; up = net.loss(X, y)
        W[i] = old - eps; down = net.loss(X, y)
        W[i] = old
        num = (up - down) / (2 * eps)
        worst = max(worst, abs(num - g[name][i]) / max(1e-8, abs(num) + abs(g[name][i])))
print(f"checked {sum(W.size for W in net.p.values())} gradients, worst relative error {worst:.1e}")
```

```text
checked 43 gradients, worst relative error 4.7e-09
```

All 43 gradients agree to about eight digits. Never skip this when you write a backward pass yourself.

#### Train It

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
X = X / 16.0                                           # pixels run 0-16; scale to 0-1
A, Xte, a, yte = train_test_split(X, y, test_size=360, random_state=0, stratify=y)
Xtr, Xva, ytr, yva = train_test_split(A, a, test_size=300, random_state=0, stratify=a)

net, rng = Net(64, 32, 10), np.random.default_rng(0)
for epoch in range(1, 61):
    order = rng.permutation(len(Xtr))
    for i in range(0, len(Xtr), 32):                   # mini-batches of 32
        batch = order[i:i + 32]
        net.forward(Xtr[batch])
        for name, grad in net.backward(ytr[batch]).items():
            net.p[name] -= 0.2 * grad
    if epoch in (1, 5, 20, 60):
        acc = (net.forward(Xva).argmax(axis=1) == yva).mean()
        print(f"epoch {epoch:2d}: train loss {net.loss(Xtr, ytr):.3f}  "
              f"validation loss {net.loss(Xva, yva):.3f}  accuracy {acc:.3f}")
```

```text
epoch  1: train loss 1.187  validation loss 1.193  accuracy 0.757
epoch  5: train loss 0.231  validation loss 0.265  accuracy 0.930
epoch 20: train loss 0.063  validation loss 0.163  accuracy 0.963
epoch 60: train loss 0.018  validation loss 0.168  accuracy 0.973
```

The loop is mini-batch gradient descent, exactly as in Section 9. Watch the last two rows: from epoch 20 to 60, training loss keeps dropping, from 0.063 to 0.018, while validation loss has stopped improving (0.163, then 0.168). That's overfitting starting to knock. And the final exam, once:

```python
print("test accuracy:", (net.forward(Xte).argmax(axis=1) == yte).mean().round(3))
```

```text
test accuracy: 0.972
```

97.2% on handwriting, from about 25 lines of arithmetic you can read in one sitting. Be honest about the comparison, though: the SVM and even k-NN did about as well in Section 13, on a slightly different split. This is a small, easy dataset. Networks pull ahead when the data is big and raw.

#### Small Print That Matters

- **Initialization:** start with small random weights. All zeros would make every neuron identical forever. The square roots in the code keep signals from exploding or fading.
- **Depth:** more layers build features out of features: edges, then corners, then shapes.
- **Universal approximation:** a wide enough network *can* represent nearly any smooth function. It doesn't say training will find it, or that you have enough data.

> **Try It Yourself (6 mins):** (a) How many parameters does a 64-32-10 network have, counting biases? (b) One neuron has weights (2, −1), bias 0.5, ReLU. What does it output for inputs (1, 3) and (2, 1)? (c) For which of those would any gradient flow back?

### 33. The Same Network in PyTorch

Writing backward passes by hand gets old fast. **PyTorch** records the operations you do and works out all the gradients for you, a feature called **autograd**. It also runs on graphics cards (**GPUs**) without changing much code. The Building LLMs guide's §7 is a fuller tour of tensors and shapes. Here we want the training habits.

```python
import torch
from torch import nn
from digits_data import Xtr, Xva, Xte, ytr, yva, yte        # the same split as Section 32

torch.manual_seed(0)
T = lambda a: torch.tensor(a, dtype=torch.float32)
Y = lambda a: torch.tensor(a)
model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()                          # wants raw scores, not probabilities

best, best_state, wait = float("inf"), None, 0
for epoch in range(200):
    model.train()
    for batch in torch.randperm(len(Xtr)).split(32):
        opt.zero_grad()
        loss_fn(model(T(Xtr[batch])), Y(ytr[batch])).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        v = loss_fn(model(T(Xva)), Y(yva)).item()
    if v < best - 1e-4:
        best, wait = v, 0
        best_state = {k: t.clone() for k, t in model.state_dict().items()}
    elif (wait := wait + 1) == 10:                        # ten epochs without progress: stop
        break
model.load_state_dict(best_state)
acc = lambda X, y: (model(T(X)).argmax(1) == Y(y)).float().mean().item()
print(f"stopped after epoch {epoch + 1}, best validation loss {best:.3f}")
print(f"parameters {sum(p.numel() for p in model.parameters())}, "
      f"validation accuracy {acc(Xva, yva):.3f}")
```

```text
stopped after epoch 43, best validation loss 0.141
parameters 2410, validation accuracy 0.963
```

The five-step rhythm inside the loop is the same in nearly every PyTorch program on Earth: zero the gradients, predict, compute the loss, go backward, step. Around it are three habits worth stealing:

- **Early stopping with the best weights kept.** It ran until ten epochs passed with no improvement, then went back to the best version. No guessing the number of epochs.
- **`model.train()` and `model.eval()`.** Some layers act differently while training. Forgetting `eval()` is a classic cause of oddly bad test scores.
- **Raw scores into the loss.** `CrossEntropyLoss` applies softmax itself. If you do it too, training limps along without any error message.

Is autograd really doing what we did by hand? Copy our weights into a PyTorch twin and compare gradients:

```python
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):           # Section 32's file prints as it runs
    from s32_numpy_net import Net
net = Net(64, 32, 10, seed=5)
twin = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10)).double()
with torch.no_grad():
    for layer, W, b in [(twin[0], "W1", "b1"), (twin[2], "W2", "b2")]:
        layer.weight.copy_(torch.tensor(net.p[W].T)); layer.bias.copy_(torch.tensor(net.p[b]))
net.loss(Xtr[:50], ytr[:50])
loss_fn(twin(torch.tensor(Xtr[:50])), Y(ytr[:50])).backward()
diff = abs(net.backward(ytr[:50])["W1"].T - twin[0].weight.grad.numpy()).max()
print(f"largest gap between our gradient and PyTorch's: {diff:.1e}")
```

```text
largest gap between our gradient and PyTorch's: 2.8e-17
```

Identical, down to the last bits a computer can hold. Now you know what `.backward()` does, because you wrote it.

#### Dials You'll Actually Turn

| Dial | Sensible start | If it's wrong |
| :--- | :--- | :--- |
| Learning rate | 1e-3 to 3e-3 with AdamW | Too high: loss jumps or becomes NaN. Too low: crawls. |
| Batch size | 32 to 256 | Changing it a lot means revisiting the learning rate |
| Width and depth | Small, then grow | Too small: can't even fit the training data |
| Dropout | 0 to 0.5 | Randomly silences neurons in training; use it if you're overfitting |
| Weight decay | 0.01 | Regularization from Section 11 under another name |

> [!TIP]
> **Overfit ten examples first.** Before the real training run, make the network memorize ten rows. If it can't reach nearly zero loss, you have a bug, and you've found it in five seconds rather than five hours.

> **Try It Yourself (5 mins):** Your network's training loss is stuck at 2.303 on ten-class data. Where does that number come from, and what does it tell you? (Hint: $\ln 10$.)

### 34. Convolutional Networks: Seeing With Small Windows

Our network treated each pixel as an unrelated column. Shuffle all the pixels the same way in every image and it would learn just as well! That's a waste, since neighbors matter in pictures.

A **convolution** slides a small grid of weights, a **kernel** or filter, over the image. At each spot it multiplies and adds. Here's one that responds to vertical edges, dark on the left and bright on the right:

```python
import numpy as np
from digits_data import Xtr, Xva, Xte, ytr, yva, yte

def conv2d(img, kernel):
    k = kernel.shape[0]
    out = np.zeros((img.shape[0] - k + 1, img.shape[1] - k + 1))
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            out[r, c] = (img[r:r + k, c:c + k] * kernel).sum()     # slide, multiply, add
    return out

img = np.zeros((5, 5)); img[:, 2:] = 1                    # dark left, bright right
edge = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
print(conv2d(img, edge))
```

```text
[[3. 3. 0.]
 [3. 3. 0.]
 [3. 3. 0.]]
```

It outputs 3 wherever its window touches the edge and 0 in the flat area. A **convolutional neural network** (CNN) *learns* its kernels, dozens of them, then stacks more layers that find patterns among the patterns. **Pooling** shrinks the image in between, keeping the strongest response in each little patch.

The big idea is **weight sharing**: the same small detector is used everywhere. Fewer weights to learn, and a 7 looks like a 7 in any corner. Let's test that. We'll train a plain network and a CNN of about the same size, five times each, then slide every validation image one pixel to the right:

```python
import torch
from torch import nn
from sklearn.svm import SVC

T = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)
Y = torch.tensor

def make(kind):
    if kind == "cnn":
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 2 * 2, 10))
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 85), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(85, 10))

def train(kind, seed, epochs=40):
    torch.manual_seed(seed)
    m = make(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    x, y = T(Xtr), Y(ytr)
    for _ in range(epochs):
        m.train()
        for b in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(m(x[b]), y[b]).backward()
            opt.step()
    return m.eval()

nudge = lambda a: torch.roll(T(a), 1, dims=3)             # shift every image one pixel right
for kind in ("mlp", "cnn"):
    ms = [train(kind, s) for s in range(5)]
    score = lambda x: np.mean([(m(x).argmax(1) == Y(yva)).float().mean().item() for m in ms])
    print(f"{kind}: {sum(p.numel() for p in ms[0].parameters())} parameters, "
          f"validation {score(T(Xva)):.3f}, shifted one pixel {score(nudge(Xva)):.3f}")
svm = SVC().fit(Xtr, ytr)
moved = nudge(Xva).reshape(-1, 64).numpy()
print(f"SVM: validation {svm.score(Xva, yva):.3f}, shifted one pixel {svm.score(moved, yva):.3f}")
```

```text
mlp: 6385 parameters, validation 0.969, shifted one pixel 0.478
cnn: 6090 parameters, validation 0.979, shifted one pixel 0.752
SVM: validation 0.977, shifted one pixel 0.510
```

On the normal images, all three are within about a percentage point. Shift by *one pixel*, which you'd hardly notice, and the plain network and the SVM fall to about half. The CNN keeps 75%.

That's better, but still a big drop, which is a sobering lesson about robustness. None of these models ever saw a shifted digit. The standard cure is **data augmentation**: during training, show randomly shifted, tilted and brightened copies. Only use changes that keep the label true. Flipping a cat gives you a cat, but flipping a "2" doesn't give you a 2.

```python
cnn = train("cnn", 0)
pred = cnn(T(Xte)).argmax(1).numpy()
print(f"CNN test accuracy {(pred == yte).mean():.3f}: {(pred != yte).sum()} wrong of {len(yte)}")
bad = pred != yte
print("mistakes (truth -> guess):", *[f"{t}->{g}" for t, g in zip(yte[bad], pred[bad])])
```

```text
CNN test accuracy 0.969: 11 wrong of 360
mistakes (truth -> guess): 8->1 4->9 3->7 4->1 9->3 8->6 6->1 4->9 2->1 9->1 8->1
```

The CNN's test score is 96.9%, with 11 wrong of 360, no better than the plain network's 97.2%. With 360 images, scores within about two points of each other are a tie. Always look at the actual mistakes. A 4 read as a 9 is forgivable. If your errors are all of one kind, you've found your next hour of work.

> **Try It Yourself (5 mins):** (a) How many weights are in 16 filters of size 3×3 on a one-channel image, with one bias each? (b) How many would a fully connected layer need to go from 64 pixels to 16 maps of 64 values each? (c) Name one augmentation that's safe for street signs and one that isn't.

### 35. Transfer Learning and Embeddings: Standing on Big Shoulders

You'll rarely train a large network from zero. Someone with a warehouse of GPUs already did, and the early layers they learned, such as edges, textures and word patterns, are useful for your problem too. **Transfer learning** means starting from there:

1. **Feature extraction:** freeze the pretrained body, train a small new **head** on your labels. Works with little data and runs on a laptop.
2. **Fine-tuning:** also let the body adjust, with a small learning rate. Better when you have more data.

For photos that means a pretrained network from `torchvision` or `timm`. For text it means an open language model from Hugging Face. Read the license and the model card before you build on one.

Let's try it in miniature. Train a CNN on digits 0 to 6 only. Then ask it to learn 7, 8 and 9 from a handful of examples, reusing its body, versus starting over:

```python
import numpy as np, torch
from torch import nn
from digits_data import Xtr, Xva, Xte, ytr, yva, yte

T = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)
def body():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())

def fit(params, forward, x, y, epochs):
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for b in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(forward(x[b]), y[b]).backward()
            opt.step()

torch.manual_seed(0)
old, new = ytr < 7, ytr >= 7                             # 7, 8, 9 are the "new" task
features, head = body(), nn.Linear(128, 7)
fit([*features.parameters(), *head.parameters()], lambda x: head(features(x)),
    T(Xtr[old]), torch.tensor(ytr[old]), 40)

xn, yn = T(Xtr[new]), torch.tensor(ytr[new] - 7)
xv, yv = T(Xva[yva >= 7]), torch.tensor(yva[yva >= 7] - 7)
for shots in (2, 5, 20):
    frozen, scratch = [], []
    for seed in range(10):
        torch.manual_seed(seed)
        mix = torch.randperm(len(yn))
        pick = torch.cat([mix[yn[mix] == c][:shots] for c in range(3)])      # a few of each digit
        with torch.no_grad():
            f_tr, f_va = features(xn[pick]), features(xv)          # frozen body = feature maker
        h = nn.Linear(128, 3)
        fit(h.parameters(), h, f_tr, yn[pick], 200)
        frozen.append((h(f_va).argmax(1) == yv).float().mean().item())
        b, h2 = body(), nn.Linear(128, 3)
        fit([*b.parameters(), *h2.parameters()], lambda x: h2(b(x)), xn[pick], yn[pick], 200)
        scratch.append((h2(b(xv)).argmax(1) == yv).float().mean().item())
    print(f"{shots:2d} examples per class: reuse the body {np.mean(frozen):.3f}   "
          f"from scratch {np.mean(scratch):.3f}")
```

```text
 2 examples per class: reuse the body 0.837   from scratch 0.874
 5 examples per class: reuse the body 0.903   from scratch 0.938
20 examples per class: reuse the body 0.976   from scratch 0.978
```

An honest result: borrowing didn't help. Starting from scratch was three to four points better with 2 or 5 examples per class, and the two tied at 20. (With a different random draw of examples, all three rows were ties, so don't read much into a gap that size.) On images this tiny, a small network learns three classes easily by itself, and the frozen body was trained on only seven digits. The reused version did train just 387 numbers, against more than 5,000. The advantage grows when the images are complicated and the pretraining was enormous. It's a hypothesis to test each time, not a law.

#### Embeddings: Meaning as Coordinates

Now something more striking. Throw away the head and look at what the body outputs for each image: 128 numbers. A vector like that is an **embedding**, a set of coordinates in which similar things land near each other. For each validation image, find the training image with the most similar embedding:

```python
with torch.no_grad():
    E = nn.functional.normalize(features(T(Xtr)), dim=1)
    q = nn.functional.normalize(features(T(Xva)), dim=1)
near = (q @ E.T).argmax(dim=1).numpy()                   # most similar training image, by cosine
hit = ytr[near] == yva
print(f"nearest neighbor shares the digit: {hit[yva < 7].mean():.3f} for 0-6, "
      f"{hit[yva >= 7].mean():.3f} for the never-trained 7-9")
unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
raw = unit(Xva) @ unit(Xtr).T
hit = ytr[raw.argmax(axis=1)] == yva
print(f"the same test on raw pixels:       {hit[yva < 7].mean():.3f} for 0-6, "
      f"{hit[yva >= 7].mean():.3f} for 7-9")
```

```text
nearest neighbor shares the digit: 0.986 for 0-6, 0.978 for the never-trained 7-9
the same test on raw pixels:       0.981 for 0-6, 0.966 for 7-9
```

For digits it never saw in training, the nearest neighbor is the same digit 97.8% of the time. The network was never told that 8s exist, yet it puts 8s next to each other. (A fair comparison: raw pixels manage 96.6% on the same test, because these digits are easy. The learned coordinates are better, but the gap is small.)

Embeddings are the quiet workhorse of modern AI. Search by meaning, "more like this," duplicate detection and the retrieval step that feeds documents to a chatbot are all the same recipe: turn everything into vectors with a good pretrained model, then find the nearest ones. It's k-NN from Section 13 with better coordinates. Similarity is usually measured with **cosine similarity**, the angle between vectors.

> [!CAUTION]
> **Embeddings absorb the habits of their training data,** including stereotypes and blind spots. Test them on *your* cases, in your language and for your users, before you trust them.

> **Try It Yourself (4 mins):** (a) You have 300 labeled photos of leaf diseases. Which approach do you start with? (b) Compute the cosine similarity of (3, 4) and (4, 3), and of (3, 4) and (−4, 3).

### 36. Attention: The Door to Building LLMs

One more idea and you're standing at the entrance of modern AI. A convolution looks only at close neighbors. In language, the word that matters may be twenty words back. **Attention** lets every item look at every other item and decide which ones are relevant.

You already know most of it. Think of k-NN, but soft. Rather than picking the 3 nearest neighbors, take a weighted average of *everyone*, with closer ones counting more:

```python
import numpy as np

def rbf(q, k, width=1.0):
    return np.exp(-((q[:, None] - k) ** 2) / (2 * width**2))
x, y = np.array([1.0, 2.0, 3.0, 6.0]), np.array([10.0, 12.0, 15.0, 30.0])
s = rbf(np.array([2.5]), x)
print("soft nearest neighbors at 2.5:", ((s / s.sum()) @ y).round(2))
```

```text
soft nearest neighbors at 2.5: [12.97]
```

Attention is that, with learned similarity. Each item offers three vectors:

- a **query**: what am I looking for?
- a **key**: what do I have to offer?
- a **value**: what do I hand over if you pick me?

Compare a query with every key using a dot product, use softmax to turn the scores into weights that add up to 1, and average the values:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{T}}{\sqrt{d}}\right)V$$

```python
def attention(Q, K, V):
    scores = Q @ K.T / np.sqrt(K.shape[1])               # how well does each query match each key?
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)                    # turn scores into shares of attention
    return w @ V, w

keys   = np.array([[4.0, 0.0], [0.0, 4.0], [3.0, 0.5]])  # three items, two traits each
values = np.array([[10.0], [20.0], [30.0]])
out, w = attention(np.array([[2.0, 0.0]]), keys, values)
print("weights:", w.round(3), " answer:", out.round(2))
```

```text
weights: [[0.802 0.003 0.195]]  answer: [[13.93]]
```

The query matches the first key best, so 80% of the answer comes from the first value, almost 20% from the third, and nearly nothing from the second. In a real network, $Q$, $K$ and $V$ come from the same words through learned weight matrices, and training discovers which words should listen to which.

A **transformer** stacks this: attention to gather information, then a small network like the one in Section 32 to think it over, repeated dozens of times. Train it to predict the next token over an enormous pile of text and you have a **large language model**. The loss is cross-entropy. The gradients come from backprop. The optimizer is a cousin of the loop you wrote. The scale is astonishing, but the parts are the ones you've already built.

*The "Pro Enough" Guide to Building LLMs* starts from here: tokenizers, multi-head attention, and a small GPT you train yourself (§12 is self-attention in full).

> **Try It Yourself (4 mins):** Three keys give raw scores of 2, 1 and 0 for a query. (a) Compute the softmax weights. (b) With values 10, 20 and 30, what's the output? (c) If all three scores were equal, what would attention do?

### 37. Reinforcement Learning in One Small Maze

Supervised learning has an answer key. **Reinforcement learning** (RL) has only consequences. An **agent** observes a **state**, takes an **action**, and gets a **reward**. It wants the most reward over time, and so it must learn which early moves pay off later.

One classic method is **Q-learning**. Keep a table: for each state and action, how good is it in the long run? After each step, nudge the entry toward *the reward I just got, plus the best I think I can do from here*:

$$Q(s,a) \leftarrow Q(s,a) + \eta\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$

The $\gamma$ (gamma) discounts the future, so sooner is better. Our maze is a 3-by-4 grid. G is worth +1, the pit X costs −1, every step costs 0.02, and 10% of the time the floor is slippery and you move at random:

```python
import numpy as np
SLIP, GOAL, PIT, SHAPE = 0.1, (0, 3), (1, 3), (3, 4)      # 3 rows, 4 columns
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]; ARROW = "↑↓←→"
rng = np.random.default_rng(0)

def step(s, a):
    if rng.random() < SLIP:
        a = rng.integers(4)                               # the floor is slippery
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    s2 = (r, c) if 0 <= r < 3 and 0 <= c < 4 else s       # walls: stay put
    if s2 == GOAL: return s2, 1.0, True
    if s2 == PIT:  return s2, -1.0, True
    return s2, -0.02, False                               # every step costs a little

Q = np.zeros(SHAPE + (4,))
for episode in range(5000):
    s, done = (2, 0), False
    while not done:
        a = rng.integers(4) if rng.random() < 0.1 else int(Q[s].argmax())      # explore a little
        s2, reward, done = step(s, a)
        target = reward + (0 if done else 0.95 * Q[s2].max())
        Q[s] += 0.1 * (target - Q[s])[a] * np.eye(4)[a]                         # nudge one entry
        s = s2
for r in range(3):
    row = [ARROW[Q[r, c].argmax()] for c in range(4)]
    print(*["G" if (r, c) == GOAL else "X" if (r, c) == PIT else row[c] for c in range(4)])
print("value of the start square:", Q[2, 0].max().round(2))
```

```text
→ → → G
↑ ↑ ↑ X
↑ ↑ ↑ ←
value of the start square: 0.71
```

Nobody told it the map. After 5,000 tries, each arrow is the best move it found. Look at the bottom right corner, just below the pit: it learned to walk *away* rather than up. Look, too, at the 10% random moves in the code. That's **exploration**: without trying things that look bad, it would never discover anything better. Balancing it with **exploitation**, doing what already works, is RL's permanent dilemma.

Swap the table for a neural network and you get deep RL, which has mastered board games and video games and helps to control robots. A relative of these ideas helps shape chatbots after pretraining, with rewards from human preferences or checkable answers.

Be warned that RL is hungry (often millions of tries), touchy to tune, and gifted at cheating. If the reward has a loophole, the agent finds it. A cleaning robot paid per piece of trash collected may learn to tip over the bin. This is called **reward hacking**, and it's the proxy problem from Section 4 with a motor attached. If you have labeled examples or a good simulator plus a classic planner, try those first. (*The "Pro Enough" Guide to Robotics & Control Systems* covers the planners.)

> **Try It Yourself (5 mins):** (a) $Q(s,a) = 0.5$, reward −0.02, best next value 0.8, $\gamma = 0.95$, rate 0.1. What's the new $Q$? (b) A delivery app rewards drivers only for speed. Describe the reward hack, and a better reward.

## Part 6: The Real World

A model is a small part of a system that touches people, money and Monday mornings. This part is about everything around the model.

### 38. Explaining a Model: What Did It Look At?

People will ask "why?" Sometimes it's the law, often it's trust, and very often it's how you find a bug, as in Section 27. There are two levels of question.

#### Why Does the Model Work This Way Overall?

If you can use a model that's readable to begin with, do. Here's the pump model, strongest weights first. The inputs were standardized, so each weight is per one standard deviation:

```python
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
fit_on, test = df[df.month <= "2024-11"], df[df.month >= "2025-01"]
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(fit_on[F], fit_on[target])
names, w = model[0].get_feature_names_out(), model[-1].coef_[0]
for i in np.argsort(-abs(w))[:6]:
    print(f"{names[i]:32s} {w[i]:+.2f}   odds x {np.exp(w[i]):.2f}")
```

```text
num__flow_ratio                  -0.64   odds x 0.53
num__service_hours_trailing90    -0.43   odds x 0.65
num__months_since_service        +0.39   odds x 1.48
num__vibration_mm_s              +0.33   odds x 1.39
num__motor_temp_c                +0.28   odds x 1.33
num__age_years                   +0.27   odds x 1.31
```

Lower flow means more risk (the weight is negative), and so do more months since service, more vibration and more heat. Sensible. A mechanic can nod at this list, and a mechanic frowning at it would be worth even more.

For models that can't be read, use **permutation importance** (shuffle a column, measure the damage; do it on held-out data) or **partial dependence** (sweep one input, watch the average prediction). Permutation importance has a famous blind spot:

```python
rng = np.random.default_rng(0)
a = rng.normal(size=2000); twin = a + rng.normal(0, 0.05, 2000); junk = rng.normal(size=2000)
X, y = np.column_stack([a, twin, junk]), (a + rng.normal(0, 0.5, 2000) > 0).astype(int)
from sklearn.ensemble import RandomForestClassifier
for cols, label in [([0, 2], "without the twin"), ([0, 1, 2], "with the twin   ")]:
    m = RandomForestClassifier(200, min_samples_leaf=5, random_state=0, n_jobs=4)
    m.fit(X[:1000, cols], y[:1000])
    imp = permutation_importance(m, X[1000:, cols], y[1000:], random_state=0)
    print(label, imp.importances_mean.round(3))
```

```text
without the twin [0.343 0.001]
with the twin    [0.108 0.182 0.001]
```

Give the model an identical twin of an important column, and the credit gets split. The original's importance falls from 0.34 to 0.11, though it's no less informative. When columns are correlated, judge them as a group.

#### Why Did It Say That About This One?

For a linear model you just read the terms. Each contribution is weight times value, on the log-odds scale:

```python
row = test.iloc[[model.predict_proba(test[F])[:, 1].argmax()]]      # the riskiest row of 2025
parts = model[0].transform(row)[0] * w
print("pump", row.pump_id.item(), row.month.item(),
      "risk", model.predict_proba(row[F])[0, 1].round(2))
for i in np.argsort(-abs(parts))[:4]:
    print(f"   {names[i]:32s} {parts[i]:+.2f}")
print("a pump with average readings:", round(1 / (1 + np.exp(-model[-1].intercept_[0])), 3))
```

```text
pump P110 2025-05 risk 0.62
   num__flow_ratio                  +2.38
   num__vibration_mm_s              +0.70
   num__months_since_service        +0.60
   num__motor_temp_c                +0.50
a pump with average readings: 0.018
```

Pump P110 is at 62% mainly because its flow is far below its rating. That's something a person can go and check. Jordan's monthly email includes the top reasons for each pump, and it's the part the crew actually reads.

For complex models, **SHAP** values split a prediction fairly among the inputs, using an idea from game theory. It's widely used and worth learning.

> [!WARNING]
> **Explanations describe the model, not the world.** "Low flow raises the predicted risk" doesn't mean that raising the flow prevents failures. A model of umbrellas predicts rain. For cause and effect you need an experiment or careful causal reasoning; see the Statistics guide's §25.

One more well-known story makes the point. Rich Caruana and colleagues described a pneumonia model that learned patients with asthma were at *lower* risk of dying. The pattern was in the data because the hospital treated asthma patients more aggressively, and it worked. Used for triage, the model might have sent the most vulnerable people home. They found it because the model was readable.

> **Try It Yourself (4 mins):** (a) A weight of −0.64 per standard deviation of flow: what happens to the odds when flow is *two* standard deviations below average? (b) Your loan model's top feature is ZIP code. Give one innocent and one worrying explanation.

### 39. Fairness, Privacy, Consent and the Law

When rows are people, a model's mistakes land on somebody. This section is an outline in general terms. It isn't legal advice, and the law is changing quickly.

#### How Unfairness Gets In

Rarely through malice. It arrives through **history** (past decisions were biased and the model copies them), **representation** (few examples of some group), **measurement** (the label is a slanted proxy, like cost for need in Section 4), and **use** (built for one purpose, applied to another). Deleting the sensitive column doesn't fix it, since other columns stand in for it. You usually need that column in order to *check*.

So check results by group, like the table in Section 30. And know that "fair" has several mathematical meanings that can't all be true at once. Here's a perfectly calibrated score, the same threshold for everyone, and two groups with different base rates:

```python
import numpy as np
rng = np.random.default_rng(0)
n = 100_000
group = rng.integers(0, 2, n)                              # two groups, A = 0 and B = 1
p = np.where(group == 0, rng.beta(2, 6, n), rng.beta(3, 4, n))        # different base rates
y = rng.random(n) < p                                      # so p is perfectly calibrated
flag = p > 0.5
for g, name in enumerate("AB"):
    m = group == g
    print(f"group {name}: base rate {y[m].mean():.2f}  flagged {flag[m].mean():.2f}  "
          f"precision {y[m & flag].mean():.2f}  "
          f"false positive rate {flag[m & ~y].mean():.2f}  recall {flag[m & y].mean():.2f}")
```

```text
group A: base rate 0.25  flagged 0.06  precision 0.57  false positive rate 0.04  recall 0.14
group B: base rate 0.43  flagged 0.35  precision 0.62  false positive rate 0.23  recall 0.50
```

Among those flagged, precision is similar (0.57 and 0.62). But a person in group B who'd have been fine is wrongly flagged 23% of the time, against 4% in group A. Is that fair? Calibration says yes. Equal false alarm rates say no. Researchers proved in the 2010s that when base rates differ, you generally can't have both, short of perfect prediction. So somebody has to choose which kind of fairness fits the situation. It's a human decision, and it should be made openly, with the people affected in the room.

Sometimes the right answer is not to build it.

#### Privacy and Consent

- Collect only what you need, and delete it on schedule.
- Removing names isn't anonymity. A birth date, a ZIP code and a sex can single out a lot of people.
- Models can memorize, and training examples have been extracted from large models. A model trained on private data should be treated as private.
- Ask before you reuse data for a new purpose. *Could* and *may* are different verbs.
- Worth knowing by name: **differential privacy** (add calibrated noise so no individual stands out) and **federated learning** (train where the data lives).

#### The Law, as of December 2026

| Where | What to know |
| :--- | :--- |
| **EU, GDPR** | You need a lawful basis for personal data. Article 22 limits decisions based *solely* on automated processing that seriously affect people. |
| **EU, AI Act** | Risk-based rules. A 2026 amendment moved the main obligations for stand-alone high-risk systems (hiring, credit, education and others) to December 2, 2027, and for AI inside regulated products to August 2, 2028. |
| **US, federal** | No single AI law. Existing laws on credit, housing, employment and consumer protection still apply. Under Regulation B, a lender that denies credit must give, or offer on request, the *specific* principal reasons. "The score was too low" doesn't count. |
| **US, states** | A patchwork. Colorado replaced its 2024 AI act in May 2026 with a law on automated decisions that has key duties starting January 1, 2027, including notices, explanations and human review. |

Rules in this table have moved more than once, some are being challenged in court, and yours may not be listed. Before you ship anything that affects someone's job, home, credit, health or freedom, talk to an actual lawyer.

> **Try It Yourself (5 mins):** A gym wants to predict which members will quit and offer them discounts. List three possible harms or complaints, and one design choice that reduces each.

### 40. Shipping, Monitoring and Reproducing

#### Three Ways to Serve

| Pattern | Good for | Watch out for |
| :--- | :--- | :--- |
| **Batch** (nightly or monthly job) | Lists, reports, most business problems | Stale answers |
| **Online** (a web service) | Fraud checks, search, recommendations | Speed, uptime, features computed differently from training |
| **On-device** (phone, sensor) | Privacy, no network | Model size, slow updates |

Choose batch unless someone needs the answer in seconds. The bug that haunts online serving is **training-serving skew**: the training code computed "average of the last 30 days" one way and the live code does it another. Use the same function for both.

#### Save the Whole Story

A model file without its context is a mystery meat. Save the pipeline, plus everything needed to understand and rebuild it, plus a few known answers so you can prove it loaded correctly:

```python
import json, pathlib, tempfile
import joblib, sklearn
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(df[F], df[target])
folder = pathlib.Path(tempfile.mkdtemp())
joblib.dump(model, folder / "pumps.joblib")
sample = df[F].head(3)
meta = {"trained_through": str(df.month.max()), "rows": len(df), "features": F, "threshold": 0.102,
        "sklearn": sklearn.__version__,
        "check": model.predict_proba(sample)[:, 1].round(6).tolist()}
(folder / "pumps.json").write_text(json.dumps(meta, indent=1))

again = joblib.load(folder / "pumps.joblib")               # only ever load files you made or trust
saved = json.loads((folder / "pumps.json").read_text())
assert again.predict_proba(sample)[:, 1].round(6).tolist() == saved["check"]
print("reloaded model gives the same answers;", saved["rows"],
      "rows through", saved["trained_through"])
```

```text
reloaded model gives the same answers; 11520 rows through 2025-12
```

> [!WARNING]
> **Never load a model file from someone you don't trust.** `pickle` and `joblib` files can run any code when opened. PyTorch's `torch.load` has defaulted to a safer weights-only mode since version 2.6, but keep it updated and stay careful. Safer formats include `safetensors` for network weights, `skops` for scikit-learn, and **ONNX** when you only need predictions.

Also, scikit-learn doesn't support loading a model saved by a different version. Pin your versions and keep the training script, so you can rebuild instead of praying.

#### Refuse Bad Input

A model never says "that's weird." It cheerfully returns a number for nonsense. So put a guard at the door:

```python
def score(records):
    missing = [f for f in F if f not in records.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    bad = ~records.vibration_mm_s.dropna().between(0.3, 25)
    if bad.any():
        raise ValueError(f"{bad.sum()} vibration readings out of range: check units")
    return again.predict_proba(records[F])[:, 1]
print(score(df.tail(2)).round(3))
try:
    score(df.tail(2).assign(vibration_mm_s=0.12))
except ValueError as e:
    print("refused:", e)
```

```text
[0.213 0.042]
refused: 2 vibration readings out of range: check units
```

That little `raise` would have saved Cedar Hollow three months.

#### Release Gently

1. **Shadow mode:** run the new model silently beside the old way and compare. It catches leakage and skew before they can hurt anyone.
2. **Small slice:** a few users or one station first.
3. **Experiment:** if you can, randomize. The A/B testing chapter of the Statistics guide (§31) shows how.
4. **A way back:** keep the old version one switch away, and know what happens if the model is simply off.

Then watch four things: is the service up, do the inputs look right, do the predictions look right, and, when labels arrive, is it still correct? Change comes in two flavors. **Data drift** means the inputs changed, like new sensors or new customers. **Concept drift** means the *relationship* changed: the same inputs now lead to different outcomes. Retraining helps with both, on a schedule or on an alarm, and each new model must beat the current one on recent data before it replaces it.

#### Reproducible Means Someone Else Can Do It

Keep code in Git, data in dated snapshots, versions in a lock file (`uv.lock`), random seeds in the code, and one command that rebuilds everything. The usual someone else is you, in six months, with no memory of any of this. Exact bit-for-bit repeats across different hardware aren't always possible, especially on GPUs, but the conclusion should survive. If it changes with the seed, it wasn't a conclusion.

> **Try It Yourself (4 mins):** (a) Data drift or concept drift: a new age group signs up; customers start returning a product because a rival got cheaper. (b) A new model scores better offline. Name two things to do before giving it all the traffic.

### 41. Reading Papers (and Press Releases) Without Being Fooled

You'll want to read the source sooner or later. Papers look forbidding, but there's a trick: nobody reads them front to back.

1. **First pass, 5 minutes:** title, abstract, figures, conclusion. What's claimed? Do I care?
2. **Second pass, 30 minutes:** the introduction and the experiments. What did they compare against, on what data, with what metric?
3. **Third pass, only if it matters:** the method, with a pencil. Then the code, if there is any.

#### Questions That Cut Through

- **What's the baseline, and was it tuned as hard as the new thing?** This is the most common weakness, and it's rarely deliberate.
- **How was the data split?** By person? By time? Could anything leak?
- **How big is the improvement compared with the wobble?** Look for several seeds and error bars.
- **What does the ablation say?** An **ablation** removes one piece at a time to show which one matters. Sometimes it's the boring one.
- **Is the test like my situation?** A record on a public benchmark may mean little for your data.
- **For big pretrained models: could the test have been in the training data?** That's called **contamination**, and it's hard to rule out.
- **What did they say doesn't work?** A good limitations section is a sign of trustworthy authors.

The press-release version is shorter. When you see "AI is 95% accurate," ask: *compared with what, on whom, and how rare is the thing?* You learned in Section 7 how to be 95% accurate while doing nothing at all.

Where to find papers: arXiv (free, and mostly not yet peer-reviewed), and the proceedings of NeurIPS, ICML, ICLR and KDD. Survey papers are the kindest way into a new area.

> **Try It Yourself (6 mins):** "Our new network detects a rare disease with 98% accuracy, beating a decision tree at 94%. We tested on a random 10% of 2,000 scans from 300 patients at one hospital." List four questions you'd ask.

### 42. My Model Is Great in the Notebook and Useless in Real Life, Now What?

It happens to everyone. Don't start by changing the model. Start by finding out which kind of wrong it is.

```mermaid
flowchart TD
    B["1. Same row in both places: same prediction?"]
    B -- "no" --> C["Plumbing: features, units,<br/>versions, column order"]
    B -- "yes" --> D["2. Every feature known at prediction time?"]
    D -- "no" --> E["Leakage: rebuild features<br/>as of that date"]
    D -- "yes" --> F["3. Do live inputs look like training inputs?"]
    F -- "no" --> G["Drift, or the wrong<br/>training data"]
    F -- "yes" --> H["4. Is the metric what people care about?"]
    H -- "no" --> I["Reframe: metric,<br/>threshold, label"]
    H -- "yes" --> J["Overfit to validation,<br/>or bad luck: retest"]
```

*Figure 14. Work from the top. The boring causes are the common ones.*

#### In Real Life

| Symptom | Likely cause | What to do |
| :--- | :--- | :--- |
| Brilliant offline, poor live, from day one | Leakage, or training-serving skew | Log live features; compare them row by row with training features for the same date |
| Good at first, slowly worse | Drift | Drift checks, retrain on recent data |
| Good at first, suddenly worse | Something upstream changed | Range checks; ask who deployed what that day |
| Good on average, awful for one group | Too few examples, or a proxy label | Results by group; collect more; maybe don't use it for them |
| Ranking fine, decisions bad | Bad calibration or threshold | Reliability diagram, then redo the cost arithmetic |
| Correct, and nobody uses it | Not trusted, or it answers the wrong question | Sit with the users for an hour. Bring snacks. |

#### In the Notebook

| Symptom | Likely cause | What to do |
| :--- | :--- | :--- |
| Too good to be true | It isn't true | Section 6. Check the top feature, duplicates and the split |
| No better than the dummy | No signal, or a bug | Overfit ten rows; shuffle check; look at raw rows |
| Training great, validation poor | Overfitting | Section 11 |
| Scores jump around with the seed | Too little data | Repeated CV; report the spread; get more positives |
| "Failed to converge" warning | Unscaled features | Standardize, then raise `max_iter` |
| Loss is NaN | Learning rate too high, or bad input | Lower it by 10×; look for NaN and infinity in the data |
| Loss stuck at $\ln(\text{classes})$ | Learning nothing | Learning rate, labels misaligned with rows, forgotten `step()` |
| Different answer each run | Unset seeds, cells run out of order | Restart and run all |

#### Two Tests Worth Ten Opinions

- **The shuffle test.** Scramble the labels and retrain. The score should fall to chance. If it doesn't, your evaluation is broken.
- **The single-row test.** Take one real case. Follow it by hand from the source system through every transformation to the final prediction. It's tedious and nearly unbeatable.

And if it's honestly built, honestly tested, and still not good enough? Then you've learned that the signal isn't there. Ship the sorted spreadsheet, write a page about what you tried, and go find a better problem. That's not failure. That's the job done properly.

You started this guide able to fit a model in three lines. Now you know what those three lines leave out: the question, the baseline, the leak, the cost, the calibration, and the Monday after launch. That's Pro Enough. Go predict something useful.

> **Try It Yourself (10 mins):** Choose a prediction you'd like to make from data you're allowed to use. Write one page: the decision, the row and label, what's known at prediction time, the cost of each mistake, the baseline, the split and the metric. Don't write any code. If you can finish that page, you're ahead of a good share of the projects out there.

## Appendix A: The "Pro Enough" Machine Learning Cheat Sheet

### Which Model First?

```mermaid
flowchart TD
    A["Can you write the rule?"] -- "yes" --> R["Write the rule"]
    A -- "no" --> L["Got labels?"]
    L -- "no" --> U["Clustering, PCA,<br/>anomaly checks"]
    L -- "yes" --> T["Table, or images, sound, text?"]
    T -- "images, sound, text" --> P["Pretrained network,<br/>then a small head"]
    T -- "table" --> B["Dummy, sorted column,<br/>then linear or logistic"]
    B --> G["Gradient boosting,<br/>if it clearly wins"]
```

*Figure 15. A starting point, not a law.*

### The Order of Work

| Step | Ask | Done? |
| :--- | :--- | :--- |
| 1. Frame | What decision, one row, one label, known when, cost of mistakes? | |
| 2. Metric | Chosen before any results? | |
| 3. Split | By time or group, if real use needs it? Test set locked away? | |
| 4. Baseline | Dummy, current practice, one sorted column? | |
| 5. Leakage | Would each column have held this value on that morning? | |
| 6. Model | Simple first, everything in a pipeline? | |
| 7. Validate | Mean and spread; results by group? | |
| 8. Calibrate | Does 20% mean 20%? Threshold from costs? | |
| 9. Test | Once? | |
| 10. Ship | Model card, input guard, monitoring, way back? | |

### scikit-learn Phrasebook

| I want to… | Code |
| :--- | :--- |
| Split at random, same class mix | `train_test_split(X, y, stratify=y, random_state=0)` |
| Split by group | `GroupKFold(5)` with `groups=` |
| Split by time | `TimeSeriesSplit(5, gap=1)` |
| Set the floor | `DummyClassifier()`, `DummyRegressor()` |
| Fill gaps and flag them | `SimpleImputer(strategy="median", add_indicator=True)` |
| Encode categories | `OneHotEncoder(handle_unknown="ignore")` |
| Treat columns differently | `ColumnTransformer([...])` |
| Chain steps | `make_pipeline(prep, model)` |
| Yes/no, first try | `LogisticRegression(alpha=1.0)` (1.10 and later) |
| Tables, strong | `HistGradientBoostingClassifier()` |
| Cross-validate | `cross_val_score(pipe, X, y, cv=5, scoring="neg_log_loss")` |
| Tune | `RandomizedSearchCV(pipe, space, n_iter=25)` |
| Fix probabilities | `CalibratedClassifierCV(model, method="isotonic")` |
| See what matters | `permutation_importance(model, X_val, y_val)` |

### Metrics

| Metric | Formula | Use when |
| :--- | :--- | :--- |
| Accuracy | $(TP+TN)/n$ | Classes are balanced and mistakes cost the same |
| Precision | $TP/(TP+FP)$ | False alarms hurt |
| Recall | $TP/(TP+FN)$ | Misses hurt |
| F1 | $2PR/(P+R)$ | You must have one number and accept its assumption |
| ROC AUC | Chance a positive outranks a negative | Comparing ranking quality |
| Average precision | Area under precision-recall | Rare events; compare with the base rate |
| Log loss | Mean of $-\log p(\text{truth})$ | You use the probabilities |
| Brier score | Mean of $(p-y)^2$ | Same, gentler on extremes |
| MAE | Mean of $\lvert\text{error}\rvert$ | Plain-English size of a miss |
| RMSE | $\sqrt{\text{mean of error}^2}$ | Big misses are extra bad |
| Break-even threshold | $C_{FA}/(C_{FA}+C_M)$ | Turning probabilities into actions |

### Formulas

| What | Formula |
| :--- | :--- |
| Slope, one feature | $w = \sum(x-\bar x)(y-\bar y)\,/\,\sum(x-\bar x)^2$ |
| Gradient step | $w \leftarrow w - \eta\,\partial L/\partial w$ |
| Sigmoid | $\sigma(z) = 1/(1+e^{-z})$ |
| Softmax | $p_i = e^{s_i}/\sum_j e^{s_j}$ |
| Gradient for linear, logistic, softmax | (prediction − truth) × input |
| Ridge / lasso penalty | $\alpha\sum w^2$ / $\alpha\sum\lvert w\rvert$ |
| Gini impurity, two classes | $2p(1-p)$ |
| Attention | $\text{softmax}(QK^T/\sqrt{d})\,V$ |

### Numbers Worth Remembering

| Number | Meaning |
| :--- | :--- |
| 0.5 | AUC of a coin flip |
| Base rate | Average precision of random guessing |
| $\ln(\text{classes})$ | Loss of a network that has learned nothing (2.303 for ten) |
| 5 or 10 | Usual number of folds |
| 0.1 / 0.25 | PSI rules of thumb: stable below, investigate above |
| 1e-3 | A reasonable first learning rate for AdamW |

### Greek Letters Used Here

$\alpha$ (alpha) regularization strength · $\eta$ (eta) learning rate · $\sigma$ (sigma) sigmoid · $\gamma$ (gamma) discount on future rewards

## Appendix B: The "Pro Enough" Glossary

### A

- **A/B test:** A randomized comparison of two versions with real users.
- **Ablation:** Removing one piece of a method to see how much it mattered.
- **Accuracy:** The share of predictions that are right. Misleading when one class is rare.
- **Activation function:** The bend between network layers, such as ReLU.
- **AdamW:** A popular optimizer that adapts step sizes and applies weight decay.
- **Adjusted Rand index:** Agreement between two groupings; 1 is perfect, about 0 is random.
- **Agent:** In reinforcement learning, the thing that acts.
- **AI (Artificial Intelligence):** The broad effort to make machines do things that seem to need intelligence.
- **AI Act:** The European Union's risk-based AI law.
- **AlexNet:** The network whose 2012 ImageNet win set off the deep learning boom.
- **Alpha:** The strength of regularization in scikit-learn's linear models.
- **Anomaly detection:** Finding unusual examples, usually without labels.
- **ARIMA:** A classic family of time series forecasting models.
- **arXiv:** A free site for research papers, mostly before peer review.
- **Attention:** A weighted average in which learned similarity decides the weights.
- **AUC (Area Under the Curve):** Usually ROC AUC: the chance that a random positive outranks a random negative.
- **Augmentation:** Making altered copies of training examples that keep the label true.
- **Autograd:** PyTorch's automatic gradient calculator.
- **Average precision:** The area under the precision-recall curve.

### B

- **Backpropagation:** The chain rule applied backward through a network to get every gradient.
- **Bagging:** Training models on random resamples and averaging them.
- **Base rate:** How often something happens overall.
- **Baseline:** The simple method your model must beat.
- **Batch scoring:** Making many predictions at once, on a schedule.
- **Bias (error):** Being wrong in a consistent direction; also the underfitting half of bias-variance.
- **Bias (parameter):** Another word for intercept.
- **Binary cross-entropy:** Log loss for two classes.
- **Boosting:** Building models in sequence, each correcting the last.
- **Bootstrap:** Resampling with replacement to estimate uncertainty.
- **Brier score:** The mean squared error of predicted probabilities.

### C

- **`C`:** The old scikit-learn setting for inverse regularization strength; `alpha = 1/C` replaces it.
- **Calibration:** Agreement between predicted probabilities and how often things happen.
- **CatBoost:** A gradient boosting library that's strong with categories.
- **Class imbalance:** One class being much rarer than another.
- **Classification:** Predicting a category.
- **Clustering:** Grouping similar items without labels.
- **CNN (Convolutional Neural Network):** A network that slides small learned filters over its input.
- **Coefficient:** A weight in a linear model.
- **Cold start:** Having no history for a new user or item.
- **Concept drift:** The relationship between inputs and outcomes changing.
- **Confusion matrix:** The table of right and wrong predictions by class.
- **Contamination:** Test examples having been in the training data.
- **Convolution:** Sliding a small grid of weights over an input, multiplying and adding.
- **Cosine similarity:** Similarity of two vectors by the angle between them.
- **Cross-entropy:** The average of −log(probability given to the truth).
- **Cross-validation (CV):** Rotating which part of the data is held out.
- **Curse of dimensionality:** Distances losing meaning when there are many features.

### D

- **Data drift:** The inputs changing over time.
- **DBSCAN:** A clustering method that follows dense regions.
- **Decision tree:** A flowchart of learned yes/no questions.
- **Deep learning:** Machine learning with many-layered networks.
- **Differential privacy:** Adding controlled noise so no one individual can be singled out.
- **Dimension reduction:** Squeezing many columns into few.
- **Dropout:** Randomly silencing neurons during training.
- **Dummy model:** A model that ignores the inputs; a floor for comparison.

### E

- **Early stopping:** Ending training when validation stops improving.
- **Elastic net:** A mix of ridge and lasso penalties.
- **Embedding:** A vector that places similar things near each other.
- **Epoch:** One pass through the training data.
- **Experiment tracker:** Software that records runs, settings and scores.
- **Exploration and exploitation:** Trying new actions versus using what works.
- **Exponential smoothing:** Forecasting with averages that favor recent data.

### F

- **F1:** The harmonic mean of precision and recall.
- **False negative:** A miss.
- **False positive:** A false alarm. The **false positive rate** is false alarms over all real negatives.
- **Feature:** An input column.
- **Feature engineering:** Building useful columns from raw data.
- **Federated learning:** Training where the data lives and sharing only updates.
- **Feedback loop:** A model changing the data it will later learn from.
- **Fine-tuning:** Continuing to train a pretrained model on your data.
- **Fold:** One of the parts in cross-validation.

### G

- **GDPR (General Data Protection Regulation):** The EU's main privacy law.
- **Generalization:** Doing well on examples never seen before.
- **Gini impurity:** How mixed a group is; 0 is pure.
- **GPU (Graphics Processing Unit):** A chip good at the parallel math networks need.
- **Gradient:** The list of slopes of the loss, one per parameter.
- **Gradient boosting:** Boosting in which each new tree follows the downhill direction of the loss.
- **Gradient check:** Comparing a gradient formula with tiny numeric nudges.
- **Gradient descent:** Repeatedly stepping downhill on the loss.
- **Grid search:** Trying every combination of settings.

### H

- **HDBSCAN:** A relative of DBSCAN that copes with varying density.
- **Head:** The last layer or layers, specific to a task.
- **Hierarchical clustering:** Merging items step by step into a tree of groups.
- **Hugging Face:** A popular site for open models and datasets.
- **Hyperparameter:** A setting chosen before training.

### I

- **ImageNet:** A large labeled image collection used in a famous contest.
- **Inertia:** Total squared distance from points to their k-means centers.
- **Inference:** Using a trained model on new data.
- **Intercept:** The constant added in a linear model.
- **Isolation forest:** An anomaly detector based on how quickly random cuts isolate a point.
- **Isotonic:** A calibration method that fits a rising staircase.

### J

- **joblib:** A Python tool often used to save scikit-learn models; pickle-based, so load only trusted files.
- **Jupyter:** Software for interactive notebooks.

### K

- **k-means:** Clustering by moving centers to the middle of their members.
- **k-nearest neighbors (k-NN):** Predicting by a vote of the most similar examples.
- **Kernel:** In CNNs, the small sliding grid of weights; in SVMs, a similarity function.
- **Kernel trick:** Working as if in a higher-dimensional space without going there.

### L

- **L1 and L2:** Penalties on absolute and squared weights.
- **Label:** The known answer for an example.
- **Lasso:** Linear regression with an L1 penalty; it can drop features.
- **Layer:** A set of neurons working side by side.
- **Leaf:** An end point of a decision tree.
- **Leakage:** Information in training or testing that wouldn't exist at prediction time.
- **Learning rate:** The step size of gradient descent.
- **Least squares:** Choosing the line with the smallest total squared error.
- **LightGBM:** A fast gradient boosting library.
- **Linear regression:** Predicting a number as a weighted sum.
- **LLM (Large Language Model):** A big network trained to predict text.
- **Log loss:** The penalty −log(probability given to what happened).
- **Log-odds (logit):** The log of p/(1−p); the score inside logistic regression.
- **Logistic regression:** A linear model for yes/no probabilities.
- **Loss:** A number for how wrong the model is.

### M

- **Machine learning (ML):** Finding rules from examples.
- **Macro and micro average:** Averaging a metric over classes, or over rows.
- **MAE (Mean Absolute Error):** The average size of a miss.
- **MAPE (Mean Absolute Percentage Error):** The average miss as a percentage.
- **Margin:** The empty street an SVM tries to widen.
- **matplotlib:** Python's standard plotting library.
- **Matrix factorization:** Explaining a grid with short lists of numbers for its rows and columns.
- **Mini-batch:** The small set of rows used for one step.
- **MLflow:** An open-source experiment tracker.
- **Model:** A function with learned numbers inside.
- **Model card:** A one-page description of a model, its limits and its tests.
- **MSE (Mean Squared Error):** The average squared miss.

### N

- **Naive Bayes:** A classifier that treats features as independent given the class.
- **NaN (Not a Number):** The value computers use for missing or impossible results.
- **Neuron:** A weighted sum pushed through an activation.
- **Neural network:** Layers of neurons.
- **NumPy:** Python's array library.

### O

- **Odds:** p/(1−p). An **odds ratio** is how much they multiply.
- **One-hot encoding:** One yes/no column per category.
- **Online serving:** Answering prediction requests as they arrive.
- **ONNX:** An open file format for running models without the training library.
- **Optimizer:** The rule that turns gradients into updates.
- **Optuna:** A library for hyperparameter search.
- **Out-of-bag score:** A forest's free estimate from the rows each tree skipped.
- **Outlier:** A point far from the rest.
- **Overfitting:** Memorizing noise.

### P

- **pandas:** Python's table library.
- **Parameter:** A number the model learns.
- **Partial dependence:** The average prediction as one input is swept.
- **PCA (Principal Component Analysis):** Finding the directions of greatest variation.
- **Perceptron:** A 1958 ancestor of neural networks.
- **Permutation importance:** The loss in score when a column is shuffled.
- **Perplexity:** t-SNE's main dial, roughly the number of neighbors considered.
- **pickle:** Python's object-saving format; opening an untrusted one can run code.
- **Pipeline:** Preprocessing and model bundled as one object.
- **Platt scaling (sigmoid):** Calibrating with a fitted S-curve.
- **Pooling:** Shrinking an image inside a CNN.
- **Precision:** Of the alarms, the share that were right. **Precision at k** looks only at the top k.
- **Precision-recall curve:** Precision against recall over all thresholds.
- **Proxy:** Something measured in place of what you care about.
- **PSI (Population Stability Index):** A measure of how much a column's shape has changed.
- **PyTorch:** A leading library for neural networks.

### Q

- **Q-learning:** Learning a table of long-run values for actions.
- **Quantile regression:** Predicting a chosen percentile.
- **Query, key, value:** The three vectors in attention: what I want, what I have, what I give.

### R

- **$R^2$:** The share of variation explained, compared with guessing the mean.
- **Random forest:** Many randomized trees, averaged.
- **Random search:** Trying random combinations of settings.
- **Range check:** Refusing values outside sensible limits.
- **RBF kernel:** An SVM similarity based on closeness.
- **Recall:** Of the real positives, the share caught. Also called sensitivity.
- **Regression:** Predicting a number.
- **Regularization:** A penalty that discourages complexity.
- **Regulation B:** The US rule implementing the Equal Credit Opportunity Act.
- **Reinforcement learning (RL):** Learning from rewards.
- **Reliability diagram:** Predicted probability against observed frequency.
- **ReLU (Rectified Linear Unit):** Keep positives, zero out negatives.
- **Residual:** Truth minus prediction.
- **Reward:** The score an agent receives. **Reward hacking** is exploiting a loophole in it.
- **Ridge:** Linear regression with an L2 penalty.
- **RMSE (Root Mean Squared Error):** The square root of MSE, in the target's units.
- **ROC curve:** Recall against the false positive rate over all thresholds.

### S

- **safetensors:** A file format for network weights that can't run code.
- **scikit-learn:** Python's standard library for classic ML.
- **Seed:** The starting number that makes random choices repeatable.
- **Self-supervised learning:** Making labels out of the data itself.
- **Shadow mode:** Running a new model silently beside the current one.
- **SHAP:** A method that shares a prediction out among its inputs.
- **Sigmoid:** The S-curve that turns any number into 0 to 1.
- **Silhouette score:** How well points sit in their own cluster.
- **skops:** A safer way to save scikit-learn models.
- **SMOTE:** A method that invents synthetic minority examples.
- **Softmax:** Turning scores into probabilities that add up to 1.
- **Specificity:** Of the real negatives, the share left alone.
- **Standardize:** Subtract the mean and divide by the standard deviation.
- **State:** What an agent can observe about its situation.
- **Stochastic gradient descent (SGD):** Gradient descent on small random batches.
- **Stratified:** Keeping class proportions equal across splits.
- **Supervised learning:** Learning from labeled examples.
- **Support vector:** A point that defines an SVM's margin.
- **SVD (Singular Value Decomposition):** The matrix factoring behind PCA.
- **SVM (Support Vector Machine):** A classifier that seeks the widest margin.

### T

- **t-SNE:** A neighbor-preserving map for looking at high-dimensional data.
- **TabPFN:** A pretrained network for small tables; check the license.
- **Target:** The thing being predicted.
- **Target encoding:** Replacing a category with its average outcome, carefully.
- **Test set:** Data opened once, for the final score.
- **Threshold:** The cutoff that turns a score into a decision.
- **timm:** A library of pretrained image models.
- **torchvision:** PyTorch's image library.
- **Training:** Adjusting parameters to fit examples.
- **Training-serving skew:** Features computed differently in training and in use.
- **Transfer learning:** Starting from a model trained on something else.
- **Transformer:** A network built from attention and small dense layers.
- **True positive, true negative:** The two ways of being right.

### U

- **UMAP:** A neighbor-preserving map, similar in use to t-SNE.
- **Underfitting:** Being too simple to catch the pattern.
- **Universal approximation:** The fact that wide networks can represent almost any smooth function.
- **Unsupervised learning:** Finding structure without labels.
- **uv:** A fast Python package and project manager.

### V

- **Validation set:** Data used to choose between models.
- **Variance:** How much a model changes with a different training sample.

### W

- **Walk-forward validation:** Training on the past and testing on what came next, repeatedly.
- **Weight:** A learned multiplier.
- **Weight decay:** Shrinking weights a little at every step.
- **Weight sharing:** Using the same filter everywhere in an image.
- **Winner's curse:** The best of many tries being partly luck.

### X

- **XGBoost:** A widely used gradient boosting library.

### Z

- **z-score:** Distance from the mean, in standard deviations.

## Appendix C: Where to Learn More

### Books

- ***An Introduction to Statistical Learning, with Applications in Python*** (James, Witten, Hastie, Tibshirani and Taylor, Springer): the friendliest serious textbook. The authors offer the PDF free at statlearning.com. If you read one next, read this.
- ***The Elements of Statistical Learning*** (Hastie, Tibshirani and Friedman, Springer): its big sibling, with the full math. Also free as a PDF from the authors.
- ***Hands-On Machine Learning with Scikit-Learn and PyTorch*** (Aurélien Géron, O'Reilly, 2025): long, practical and code-first, from regression to transformers.
- ***Designing Machine Learning Systems*** (Chip Huyen, O'Reilly): everything around the model.
- ***Interpretable Machine Learning*** (Christoph Molnar): explanation methods and their traps, readable free online.
- ***Deep Learning*** (Goodfellow, Bengio and Courville, MIT Press): the classic theory text, free to read online.
- ***Dive into Deep Learning*** (Zhang, Lipton, Li and Smola): an interactive, free online book with runnable code.
- ***Fairness and Machine Learning*** (Barocas, Hardt and Narayanan, MIT Press): the careful treatment of Section 39, free online.
- ***Reinforcement Learning: An Introduction*** (Sutton and Barto, MIT Press): the standard text, free from the authors.

### Courses and Videos

- **StatQuest with Josh Starmer** (YouTube): one idea at a time, cheerfully.
- **3Blue1Brown** (YouTube): the neural network series is the best picture of backprop there is.
- **Practical Deep Learning for Coders** (fast.ai): free, and top-down: build first, then understand.
- **Machine Learning Specialization** (Andrew Ng, on Coursera): the famous gentle start. Check current pricing.
- **Google's Machine Learning Crash Course:** free, short and hands-on.
- **Neural Networks: Zero to Hero** (Andrej Karpathy, YouTube): builds backprop and small language models live.

### Official Docs

- **scikit-learn user guide:** among the best documentation in software. Its "Common pitfalls" page is a companion to Section 6.
- **PyTorch tutorials,** **XGBoost docs** and **LightGBM docs.**
- **NIST AI Risk Management Framework:** a voluntary, readable structure for thinking about AI risk.

### Papers Worth Your First Hour

- **Kapoor and Narayanan,** "Leakage and the reproducibility crisis in machine-learning-based science" (*Patterns*, 2023).
- **Mitchell and colleagues,** "Model Cards for Model Reporting" (2019).
- **Obermeyer and colleagues,** "Dissecting racial bias in an algorithm used to manage the health of populations" (*Science*, 2019).
- **Caruana and colleagues,** "Intelligible Models for HealthCare" (KDD, 2015).
- **Grinsztajn, Oyallon and Varoquaux,** "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS, 2022).
- **Vaswani and colleagues,** "Attention Is All You Need" (2017).

### Practice and Community

- **Kaggle:** datasets, notebooks and competitions. Great for modeling practice. Remember that real life doesn't hand you the metric and the clean split.
- **UCI Machine Learning Repository** and **OpenML:** datasets with documentation. Check each license.
- **Cross Validated** (stats.stackexchange.com): careful answers about statistics and ML.
- **Your own small data.** A question you care about teaches more than a leaderboard.

### In This Series

- *The "Pro Enough" Guide to Building LLMs* is the natural next step.
- *The "Pro Enough" Guide to Statistics & Probability* for uncertainty, experiments and what coefficients mean.
- *The "Pro Enough" Guide to Linear Algebra* and *The "Pro Enough" Guide to Calculus* for the math underneath.
- *The "Pro Enough" Guide to Python* for the language, and *The "Pro Enough" Guide to Git & GitHub* for keeping your work.
- *The "Pro Enough" Guide to Creating & Managing Databases* for where features come from.
- *The "Pro Enough" Guide to Spreadsheets* for when the sorted column wins.
- *The "Pro Enough" Guide to Technical Writing & Presentations* for the page that gets the model used.

## Appendix D: Answers to the Try It Yourself Problems

Open-ended questions get a sample answer. Yours may differ and be just as good.

**1.** (a) Regression. (b) Classification. (c) Clustering, which is unsupervised. (d) Reinforcement learning.

**2.** (a) Rule: it's arithmetic. (b) Experiment: you want cause and effect. (c) Machine learning: hard to write as rules, plenty of examples. (d) Spreadsheet sort, by condition or years since painting.

**3.** Accuracy drops with less training data. Scoring on `X_train` gives 1.0 or very close, because the forest has already seen those answers. It measures memory.

**4.** Sample: the librarian decides who gets a reminder call; one row is one loan; the label is "returned more than 7 days late"; the prediction is made 3 days before the due date with borrowing history up to then; a needless call costs 2 minutes, and a late book annoys the next reader; today everyone gets the same email. Subtly wrong proxy: "a late fee was charged," since staff waive fees for some people.

**5.** (a) Time-based. (b) Grouped by patient. (c) Random, stratified by category.

**6.** (b) leaks: refunds happen after returns. (d) leaks: it's in the future on order day. (e) leaks, more subtly: it includes this order's own result and later ones; compute it from earlier orders only. (a) and (c) are fine, if (c) counts only returns made before this order.

**7.** Constant: the average number of rentals. Persistence: the same as yesterday, or the same weekday last week. One column: temperature. "Never fraud" gets 98% accuracy and 0% recall.

**8.** Means are 2 and 4. Slope $= 5/2 = 2.5$, intercept $= 4 - 5 = -1$. Predictions are 1.5, 4, 6.5, so residuals are 0.5, −1, 0.5. They add up to zero, as they always do with an intercept.

**9.** At zero, every error is $-y$. The slope for $w$ is $2 \times (-124.7)/5 = -49.88$, and for $b$ it's $2 \times (-35)/5 = -14$. So $w = 0.05 \times 49.88 = 2.494$ and $b = 0.7$.

**10.** (a) About 0.047, 0.198 and 0.731. (b) $e^{0.8} \approx 2.23$ times. (c) $3/0.8 = 3.75$ years.

**11.** (a) Overfitting: more regularization or more data. (b) Underfitting, and worse than a rule: look for a bug, then better features. (c) Healthy: check the test set and the costs, and consider stopping.

**12.** (a) 800. (b) 60, plus one final refit. (c) `GroupKFold`, grouped by patient.

**13.** (a) To avoid ties. (b) Income decides nearly everything, because its differences are thousands of times larger. (c) One zero wipes out all the other evidence. Pretend you saw every word once more than you did, which is called add-one or Laplace smoothing.

**14.** Before: $2 \times 0.4 \times 0.6 = 0.48$. After: the group of 6 has $2 \times \frac16 \times \frac56 = 0.278$ and the group of 4 has $2 \times 0.75 \times 0.25 = 0.375$. Weighted: $(6 \times 0.278 + 4 \times 0.375)/10 = 0.317$. A useful question.

**15.** The mean is 30, so residuals are −20, −10, 30. The leaves predict −15 and 30. Adding half gives 22.5, 22.5 and 45. The squared error falls from 1,400 to 387.5.

**16.** (a) Numbers in order, 0 to 3. (b) One-hot. (c) Log, then standardize. (d) Sine and cosine with a 24-hour period. (e) Median fill plus a "was missing" column, after asking why it's blank.

**17.** TP 80, FP 10, FN 20, TN 390. Accuracy 94%, precision 88.9%, recall 80%, F1 84.2%. Users would complain most about the 10 real emails sent to spam.

**18.** (a) Positives are 0.9 and 0.6; negatives are 0.7, 0.4 and 0.2. Correct pairs: 3 + 2 = 5 of 6, so 0.833. (b) $25/425 = 0.059$.

**19.** (a) At 0.3 it's too low: 60% left. At 0.8 it's spot on. (b) $(6 \times 0.49 + 4 \times 0.09 + 8 \times 0.04 + 2 \times 0.64)/20 = 0.245$.

**20.** MAE 16.7, RMSE 19.1, MAPE 8.3%, bias +10 (too high on average). MAPE goes haywire: that one row alone would be 1,000% off.

**21.** (a) $60 \times 5 = 300$. (b) A. The difference is well inside the noise, and 3 features are cheaper to collect, explain and maintain than 60.

**22.** Round 1: groups {1} and {2, 3, 10, 11, 12}, centers 1 and 7.6. Round 2: {1, 2, 3} and {10, 11, 12}, centers 2 and 11. Round 3 changes nothing.

**23.** (a) Nothing reliable. (b) One. (c) After splitting, on the training rows only. A pipeline handles it.

**24.** (a) 500 alerts, 10 real: 2%. (b) Naive: 150, the latest quarter. Seasonal naive: 80, the same quarter last year. Given the growth, both are probably low.

**25.** (a) $1{,}500/8{,}800 = 0.170$. (b) $900/11{,}000 = 0.082$. (c) June's label depends on what happens in July, so training on it would let the model learn from the validation period.

**26.** $69 \times 14{,}000/5 = 193{,}200$. A caught failure averages $2{,}400 + 2{,}800 = 5{,}200$ dollars. So $(25 \times 5{,}200 + 44 \times 14{,}000 + 100 \times 900)/5 = 167{,}200$.

**27.** (a) Unsafe: it's today's status. Compute it from the warranty's start and end dates. (b) Safe. (c) Unsafe: it's filled in only after replacement, so drop it. (d) Safe, if it uses only months that have already ended.

**28.** (a) December's label is decided in January, so training and testing would overlap. (b) A win for boosting on walk-forward log loss that's consistent across folds, or years more data.

**29.** Cost *falls* by \$6,640 a month (163,680 to 157,040), and 14 more failures are caught. Visiting all 240 costs \$216,000 a month in visits alone.

**30.** (a) About 358 visits, so precision is $75/358 = 21\%$, and recall is $75/144 = 52\%$. (b) Sample: "Four of five visits find nothing, and that's by design, because a visit costs \$900 and an emergency costs \$14,000. Even so, the plan saves about \$28,000 a month compared with waiting for failures."

**31.** (a) Sample: refuse anything outside 0.3 to 1.3, after checking with someone who knows the pumps. (b) The visits work, or it was simply a mild year (or failures are being recorded differently). Compare with pumps that were left alone at random.

**32.** (a) $64 \times 32 + 32 + 32 \times 10 + 10 = 2{,}410$. (b) $2 - 3 + 0.5 = -0.5$ becomes 0; $4 - 1 + 0.5 = 3.5$ stays 3.5. (c) Only the second.

**33.** $\ln 10 = 2.303$ is the loss when every class gets 10%. The network has learned nothing yet: check the learning rate, whether labels match rows, and whether `step()` is called.

**34.** (a) $16 \times 9 + 16 = 160$. (b) $64 \times 1{,}024 + 1{,}024 = 66{,}560$. (c) Safe: brightness changes. Not safe: mirror images, since they reverse arrows and text.

**35.** (a) A frozen pretrained network with a small new head, then fine-tuning if there's room to improve. (b) $24/25 = 0.96$, and 0 (they're at right angles).

**36.** (a) 0.665, 0.245, 0.090. (b) About 14.2. (c) Take a plain average.

**37.** (a) $0.5 + 0.1 \times (-0.02 + 0.76 - 0.5) = 0.524$. (b) Hack: drive dangerously, or mark orders delivered early. Better: on-time deliveries, with penalties for unsafe driving and customer-reported problems.

**38.** (a) The log-odds rise by 1.28, so the odds multiply by $e^{1.28} \approx 3.6$. (b) Innocent: local economic conditions. Worrying: it stands in for race or income.

**39.** Samples: members feel watched (say what's used, and offer an opt-out); loyal members resent discounts for quitters (reward loyalty too); it targets people with health problems (exclude health data and check results by group).

**40.** (a) Data drift, then concept drift. (b) Run it in shadow mode, then give it a small slice of traffic with a way back. Checking results by group is a good third.

**41.** Samples: Were scans from one patient on both sides of the split? How rare is the disease, and what would "always healthy" score? What are precision and recall? Was the tree tuned, and does this hold at another hospital?

**42.** Your page is the answer. Check it against the ten steps in Appendix A.
