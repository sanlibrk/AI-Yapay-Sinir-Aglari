"""Ek öğretim deneyleri; Python 3.11+, yalnız standart kütüphane.
python foundations.py                    # JSON sonuçlarını stdout'a yazar
python foundations.py --self-test        # Uygulama kontrolleri
"""
import itertools
import json
import math
import random
import sys

def expert(temp, load, sensor=True):
    """Öncelikli kurallar; (eylem, kural) birlikte döner."""
    if not sensor:
        return "incele", "R1: sensör verisi geçersiz"
    if temp >= 85:
        return "durdur", "R2: sıcaklık en az 85"
    if temp >= 65 or load >= 75:
        return "hızlandır", "R3: sıcaklık en az 65 veya yük en az 75"
    return "normal", "R4: diğer durumlar"

def _ramp(x, lo, hi):
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))

def fuzzy_fan(temp, load):
    """İki girdili, dört kurallı sıfırıncı derece Sugeno örneği."""
    hot = _ramp(temp, 45, 85)
    busy = _ramp(load, 35, 85)
    rules = [
        ((1-hot) * (1-busy), 20),
        ((1-hot) * busy, 50),
        (hot * (1-busy), 75),
        (hot * busy, 100),
    ]
    return sum(w*y for w, y in rules) / sum(w for w, _ in rules)

WEIGHTS = (9, 2, 3, 8, 5, 4, 1, 7, 6, 2, 5, 3)
VALUES = (15, 6, 6, 13, 9, 8, 3, 10, 12, 4, 11, 5)
CAPACITY = 22
N = len(WEIGHTS)
POP = 12
GENERATIONS = 8
BUDGET = POP * (1 + GENERATIONS)

def fitness(bits):
    w, v = (sum(xs[j] for j in range(N) if (bits >> j) & 1) for xs in (WEIGHTS, VALUES))
    return v if w <= CAPACITY else -w

def exact_optimum():
    return max(map(fitness, range(1 << N)))

def search(seed, ga):
    rng = random.Random(seed)
    if not ga:
        return max(fitness(rng.randrange(1 << N)) for _ in range(BUDGET))
    pop = [rng.randrange(1 << N) for _ in range(POP)]
    scores = [fitness(x) for x in pop]
    for _ in range(GENERATIONS):
        def pick():
            return pop[max(rng.choices(range(POP), k=3), key=scores.__getitem__)]
        nxt = [pop[max(range(POP), key=scores.__getitem__)]]
        while len(nxt) < POP:
            a, b = pick(), pick()
            mask = (1 << rng.randrange(1, N)) - 1
            child = (a & mask) | (b & ~mask)
            for j in range(N):
                if rng.random() < 1 / N:
                    child ^= 1 << j
            nxt.append(child)
        pop = nxt
        scores = [fitness(x) for x in pop]
    return max(scores)

PATTERNS = ((1, 1, 1, 1, -1, -1, -1, -1),
            (1, 1, -1, -1, 1, 1, -1, -1))

def hebb_weights(patterns):
    n = len(patterns[0])
    return [[sum(p[i]*p[j] for p in patterns) if i != j else 0
             for j in range(n)] for i in range(n)]

def relax(state, weights, max_sweeps=20):
    x = list(state)
    energies = [energy(x, weights)]
    for _ in range(max_sweeps):
        prior = x.copy()
        for i, row in enumerate(weights):
            field = sum(w*s for w, s in zip(row, x))
            if field:
                x[i] = 1 if field > 0 else -1
        energies.append(energy(x, weights))
        if prior == x:
            return tuple(x), energies
    return tuple(x), energies

def energy(state, weights):
    n = len(state)
    return -sum(state[i]*weights[i][j]*state[j] for i in range(n) for j in range(i))

def recall_rows():
    weights = hebb_weights(PATTERNS)
    rows = []
    for flips in range(4):
        recovered = trials = 0
        for target in PATTERNS:
            for ix in itertools.combinations(range(len(target)), flips):
                item = tuple(-value if j in ix else value for j, value in enumerate(target))
                prediction, _ = relax(item, weights)
                recovered += prediction == target
                trials += 1
        rows.append(dict(flips=flips, recovered=recovered, trials=trials,
                         recall_pct=100*recovered/trials))
    return rows

def distance(x, y):
    return sum((a-b)**2 for a,b in zip(x, y))

def som(train, seed, units=6, steps=700):
    rng = random.Random(seed)
    initial = [list(rng.choice(train)) for _ in range(units)]
    codebook = [w.copy() for w in initial]
    for t in range(steps):
        item = rng.choice(train)
        bmu = min(range(units), key=lambda i: distance(item, codebook[i]))
        phase = t / max(1, steps-1)
        lr = 0.5 * (0.1 ** phase)
        sigma = 2.0 * (0.2 ** phase)
        for i, w in enumerate(codebook):
            gain = lr * math.exp(-((i-bmu)**2)/(2*sigma**2))
            codebook[i] = [v + gain*(x-v) for v,x in zip(w,item)]
    return initial, codebook

def som_eval(data, weights):
    n = len(data)
    errors, non_adjacent = [], 0
    for x in data:
        a, b, *_ = sorted(range(len(weights)), key=lambda j: distance(x, weights[j]))
        errors.append(math.sqrt(distance(x, weights[a])))
        non_adjacent += abs(a-b) != 1
    return dict(mean_quantization_error=sum(errors)/n, topographic_errors=non_adjacent,
                test_n=n, topographic_error_pct=100*non_adjacent/n)

def run():
    probes = [(45, 35, True), (65, 35, True), (64, 75, True), (85, 85, True), (86, 85, False)]
    optimum = exact_optimum()
    seeds = range(50)
    ga = [search(s, True) for s in seeds]
    rn = [search(s, False) for s in seeds]
    def search_summary(xs):
        hits = sum(x == optimum for x in xs)
        return dict(hits=hits, trials=len(xs), hit_pct=100*hits/len(xs), mean_best=sum(xs)/len(xs))
    rng = random.Random(2026)
    seq = [(x, .6*x + rng.gauss(0, .04)) for x in (rng.uniform(0,1) for _ in range(180))]
    initial, trained = som(seq[:120], seed=42)
    return {
        "expert_and_fuzzy": [dict(temp=t, load=l, sensor=s, expert=expert(t,l,s),
          fan_pct=fuzzy_fan(t,l) if s else None) for t,l,s in probes],
        "bag_problem": dict(optimum=optimum, budget_per_seed=BUDGET, ga=search_summary(ga),
                            random=search_summary(rn)),
        "hopfield": recall_rows(),
        "som": dict(train_n=120, seed=42, initial=som_eval(seq[120:],initial),
                    trained=som_eval(seq[120:],trained)),
    }

def self_test():
    assert expert(88, 95, False)[0] == "incele"
    assert expert(85, 0)[0] == "durdur"
    assert expert(65, 0)[0] == "hızlandır" and expert(64, 74)[0] == "normal"
    assert fuzzy_fan(40, 10) == 20 and fuzzy_fan(100, 100) == 100
    assert fuzzy_fan(70, 50) > fuzzy_fan(60, 50)
    assert exact_optimum() == 47 and search(4, False) <= exact_optimum()
    assert search(4, True) <= exact_optimum()
    assert all(row["recovered"] <= row["trials"] for row in recall_rows())
    assert recall_rows()[0]["recovered"] == 2
    w = hebb_weights(PATTERNS)
    for bits in itertools.product((-1,1), repeat=8):
        _, e = relax(bits, w)
        assert all(a >= b for a,b in zip(e, e[1:]))
    r = run()
    assert r == run()
    assert r["som"]["trained"]["mean_quantization_error"] < r["som"]["initial"]["mean_quantization_error"]
    print("Ek öğretim örnekleri: tüm kontroller geçti.")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif not sys.argv[1:]:
        print(json.dumps(run(), indent=2, ensure_ascii=False))
    else:
        sys.exit("Kullanım: python foundations.py [--self-test]")
