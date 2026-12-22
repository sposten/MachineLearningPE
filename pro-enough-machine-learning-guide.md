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

That last question isn't decoration. "It was on the internet" isn't consent, and data gathered for one purpose may not be allowed for another. Section 40 has the outline. The short version is to collect less, keep it for less time, and ask before you're asked.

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
