"""
model_aware.py — the same data, judged by what each kind of model cares about.

Standard library only:   python docs/examples/model_aware.py
"""
import random

import psiwatch

r = random.Random(7)

# Training data: two customer groups, (0, 0) and (10, 10) in two features.
train = {"a": [], "b": []}
for i in range(400):
    c = 0 if i % 2 == 0 else 10
    train["a"].append(c + r.gauss(0, 0.5))
    train["b"].append(c + r.gauss(0, 0.5))

# Live data: each feature looks exactly as before, but the COMBINATIONS are new
# ((0, 10) and (10, 0)) — no training row looks like these.
live = {"a": [], "b": []}
for i in range(300):
    live["a"].append((0 if i % 2 == 0 else 10) + r.gauss(0, 0.5))
    live["b"].append((10 if i % 2 == 0 else 0) + r.gauss(0, 0.5))

plain = psiwatch.analyze(train, live)
print(f"Plain drift check : health {plain['health_score']}/100 "
      f"({plain['summary']['high_count']} HIGH columns)")

knn = psiwatch.analyze(train, live, model="knn")
print(f"model='knn'       : health {knn['health_score']}/100")
for f in knn["model"]["findings"]:
    print(f"   [{f['severity']}] {f['reason']}")

# A linear model fed values far outside what it was trained on:
x_train = {"distance_km": [r.uniform(1, 20) for _ in range(500)]}
x_live = {"distance_km": [r.uniform(40, 80) for _ in range(300)]}
lin = psiwatch.analyze(x_train, x_live, model="linear")
for why in lin["columns"]["distance_km"]["reasons"]:
    if why.startswith("[linear]"):
        print(why)
