"""学習データ外（TinyCodes / SFTデータにない）評価データを書き出す。

ここにあるコード片・指示は本実験のために作成したもの（AI 支援で作成し、人手で確認）。
TinyCodes に含まれていないことは tests/test_data.py で確認する。
実行: uv run python task1/data/make_ood_data.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# near: TinyCodes と同じ文体（input/print/f-string の短いスクリプト）だが題材が異なる
NEAR = [
"""seeds = int(input('Enter the number of seeds planted: '))
sprouted = int(input('Enter the number of seeds that sprouted: '))
rate = sprouted / seeds * 100
print(f'Germination rate: {rate}%')""",
"""laps = []
for i in range(1, 6):
    t = float(input(f'Enter the time for lap {i}: '))
    laps.append(t)
print(f'Fastest lap: {min(laps)} seconds')""",
"""volcano_heights = {}
while True:
    name = input('Enter a volcano name or type quit: ')
    if name == 'quit': break
    height = int(input('Enter its height in meters: '))
    volcano_heights[name] = height
print(f'Tallest volcano: {max(volcano_heights, key=volcano_heights.get)}')""",
"""stamps = int(input('How many stamps do you own? '))
albums = stamps // 50 + (1 if stamps % 50 else 0)
print(f'You need {albums} albums for your stamps.')""",
"""knots = float(input('Enter wind speed in knots: '))
kmh = knots * 1.852
print(f'Wind speed: {kmh} km/h')""",
"""candles = int(input('Enter the age for the birthday cake: '))
for i in range(candles):
    print('*', end='')
print()""",
"""bees = int(input('Enter the number of bees in the hive: '))
honey = bees * 0.083
print(f'Expected honey per season: {honey} grams')""",
"""tide_levels = []
for hour in range(0, 24, 6):
    level = float(input(f'Enter tide level at hour {hour}: '))
    tide_levels.append(level)
print(f'Tidal range: {max(tide_levels) - min(tide_levels)}')""",
"""chess_wins = int(input('Enter chess games won: '))
chess_losses = int(input('Enter chess games lost: '))
draws = int(input('Enter draws: '))
score = chess_wins + draws * 0.5
print(f'Tournament score: {score} out of {chess_wins + chess_losses + draws}')""",
"""planets = ['Mercury', 'Venus', 'Earth', 'Mars']
for index, planet in enumerate(planets, start=1):
    print(f'Planet {index} from the sun is {planet}')""",
"""lighthouse_range = float(input('Enter lighthouse height in meters: '))
distance = 3.57 * lighthouse_range ** 0.5
print(f'Visible up to {distance} km')""",
"""origami = {}
while True:
    shape = input('Enter an origami shape or type stop: ')
    if shape == 'stop': break
    folds = int(input(f'How many folds for the {shape}? '))
    origami[shape] = folds
print(f'Total folds: {sum(origami.values())}')""",
"""aquarium_liters = float(input('Enter aquarium volume in liters: '))
fish = int(aquarium_liters // 10)
print(f'You can keep about {fish} small fish.')""",
"""pages_read = []
for day in ['Mon', 'Tue', 'Wed']:
    pages_read.append(int(input(f'Pages read on {day}: ')))
print(f'Average pages: {sum(pages_read) / len(pages_read)}')""",
"""dice_rolls = input('Enter dice rolls separated by commas: ').split(',')
sixes = sum(1 for roll in dice_rolls if roll.strip() == '6')
print(f'You rolled {sixes} sixes.')""",
"""bridge_length = float(input('Enter bridge length in meters: '))
walk_speed = float(input('Enter walking speed in m/s: '))
print(f'Crossing takes {bridge_length / walk_speed} seconds')""",
"""glacier_melt = float(input('Enter yearly glacier retreat in meters: '))
years = int(input('Enter number of years: '))
print(f'Total retreat: {glacier_melt * years} meters')""",
"""tea_types = ['green', 'black', 'oolong']
choice = input('Choose a tea: ')
if choice in tea_types:
    print(f'Brewing {choice} tea.')
else:
    print('Sorry, that tea is not available.')""",
"""kite_string = float(input('Enter kite string length: '))
angle_height = kite_string * 0.7
print(f'The kite is roughly {angle_height} meters high.')""",
"""marathon_km = 42.195
pace = float(input('Enter your pace in minutes per km: '))
print(f'Estimated marathon time: {marathon_km * pace} minutes')""",
"""violin_practice = {}
for week in range(1, 5):
    violin_practice[week] = int(input(f'Minutes practiced in week {week}: '))
best = max(violin_practice, key=violin_practice.get)
print(f'Best week was week {best}')""",
"""snowfall = [float(x) for x in input('Enter daily snowfall values: ').split()]
print(f'Total snowfall: {sum(snowfall)} cm')""",
"""ladder = float(input('Enter ladder length: '))
wall = float(input('Enter wall height: '))
base = (ladder ** 2 - wall ** 2) ** 0.5
print(f'Place the ladder {base} meters from the wall.')""",
"""mushrooms = {'edible': 0, 'poisonous': 0}
while True:
    kind = input('Enter mushroom kind or done: ')
    if kind == 'done': break
    if kind in mushrooms:
        mushrooms[kind] += 1
print(mushrooms)""",
"""trains = int(input('Enter trains per hour: '))
hours = int(input('Enter service hours: '))
print(f'Total trains today: {trains * hours}')""",
"""puzzle_pieces = int(input('Enter puzzle pieces: '))
placed = int(input('Enter pieces placed: '))
print(f'Puzzle {placed / puzzle_pieces * 100}% complete')""",
"""compost = []
while True:
    item = input('Add a compost item or type end: ')
    if item == 'end': break
    compost.append(item)
print(f'Compost bin contains {len(compost)} items')""",
"""telescope_aperture = float(input('Enter aperture in mm: '))
max_magnification = telescope_aperture * 2
print(f'Maximum useful magnification: {max_magnification}x')""",
"""sushi_rolls = int(input('Enter number of sushi rolls: '))
pieces = sushi_rolls * 8
print(f'That makes {pieces} pieces of sushi.')""",
"""elevator_floors = [int(x) for x in input('Enter floors visited: ').split()]
travel = sum(abs(a - b) for a, b in zip(elevator_floors, elevator_floors[1:]))
print(f'Elevator traveled {travel} floors')""",
]

# far: 文体が異なる（関数・クラス・アルゴリズム中心で input() を使わない）
FAR = [
"""def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def lcm(a, b):
    return a * b // gcd(a, b)""",
"""class Stack:
    def __init__(self):
        self._items = []

    def push(self, item):
        self._items.append(item)

    def pop(self):
        return self._items.pop()

    def is_empty(self):
        return not self._items""",
"""def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1""",
"""def flatten(nested):
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten(item))
        else:
            result.append(item)
    return result""",
"""from dataclasses import dataclass


@dataclass
class Point:
    x: float
    y: float

    def norm(self) -> float:
        return (self.x ** 2 + self.y ** 2) ** 0.5""",
"""def run_length_encode(s):
    if not s:
        return ''
    out = []
    prev, count = s[0], 1
    for ch in s[1:]:
        if ch == prev:
            count += 1
        else:
            out.append(f'{prev}{count}')
            prev, count = ch, 1
    out.append(f'{prev}{count}')
    return ''.join(out)""",
"""import itertools


def pairwise_sums(values):
    return [a + b for a, b in itertools.combinations(values, 2)]""",
"""def transpose(matrix):
    return [list(row) for row in zip(*matrix)]


m = [[1, 2, 3], [4, 5, 6]]
print(transpose(m))""",
"""def sieve(n):
    is_prime = [True] * (n + 1)
    is_prime[0] = is_prime[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if is_prime[i]:
            for j in range(i * i, n + 1, i):
                is_prime[j] = False
    return [i for i, p in enumerate(is_prime) if p]""",
"""from collections import Counter


def most_common_word(text):
    words = text.lower().split()
    return Counter(words).most_common(1)[0][0]""",
"""def memoize(func):
    cache = {}

    def wrapper(n):
        if n not in cache:
            cache[n] = func(n)
        return cache[n]
    return wrapper


@memoize
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)""",
"""class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius

    @property
    def fahrenheit(self):
        return self.celsius * 9 / 5 + 32""",
"""def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


for part in chunked(list(range(10)), 3):
    print(part)""",
"""import json


def load_config(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}""",
"""def is_palindrome(s):
    cleaned = [c.lower() for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]""",
"""def merge_sorted(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out + a[i:] + b[j:]""",
"""from enum import Enum


class Color(Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


print([c.name for c in Color])""",
"""def dot(u, v):
    assert len(u) == len(v)
    return sum(x * y for x, y in zip(u, v))""",
"""def count_islands(grid):
    seen = set()

    def visit(r, c):
        if (r, c) in seen or not (0 <= r < len(grid) and 0 <= c < len(grid[0])) or grid[r][c] == 0:
            return
        seen.add((r, c))
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            visit(r + dr, c + dc)

    count = 0
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c] == 1 and (r, c) not in seen:
                visit(r, c)
                count += 1
    return count""",
"""def safe_divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return float('inf')
    finally:
        print('division attempted')""",
]

# SFTデータにないコード生成指示と参照解答（SFT形式の損失・構文評価に使う）
OOD_INSTRUCTIONS = [
    ("count spaces in a sentence", "spaces = sentence.count(' ')"),
    ("reverse each word in a sentence", "result = ' '.join(w[::-1] for w in sentence.split())"),
    ("find the median of three numbers", "median = sorted([a, b, c])[1]"),
    ("convert minutes to hours and minutes", "hours, minutes = divmod(total_minutes, 60)"),
    ("check if a year is a leap year", "is_leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)"),
    ("swap keys and values in a dictionary", "swapped = {v: k for k, v in d.items()}"),
    ("remove vowels from a string", "result = ''.join(c for c in text if c not in 'aeiouAEIOU')"),
    ("compute the average of a list of grades", "average = sum(grades) / len(grades)"),
    ("print a multiplication table for 7", "for i in range(1, 11):\n    print(f'7 x {i} = {7 * i}')"),
    ("capitalize every word in a title", "title = title.title()"),
    ("rotate a list left by two positions", "rotated = items[2:] + items[:2]"),
    ("count words longer than five letters", "count = len([w for w in text.split() if len(w) > 5])"),
    ("convert a list of strings to integers", "numbers = [int(s) for s in strings]"),
    ("find the index of the maximum value", "idx = values.index(max(values))"),
    ("map each name to its length", "lengths = {name: len(name) for name in names}"),
    ("check if a list is sorted", "is_sorted = all(x <= y for x, y in zip(items, items[1:]))"),
    ("sum the digits of a number", "total = sum(int(d) for d in str(n))"),
    ("keep only words starting with a vowel", "words = [w for w in words if w[0].lower() in 'aeiou']"),
    ("print a triangle of stars", "for i in range(1, 6):\n    print('*' * i)"),
    ("round a price to two decimals", "price = round(price, 2)"),
    ("compute the factorial of a number with a loop", "result = 1\nfor i in range(2, n + 1):\n    result *= i"),
    ("count occurrences of each letter", "from collections import Counter\ncounts = Counter(text)"),
    ("convert celsius list to fahrenheit", "fahrenheit = [c * 9 / 5 + 32 for c in celsius]"),
    ("find common elements of two lists", "common = list(set(a) & set(b))"),
    ("pad a number with leading zeros", "padded = str(n).zfill(5)"),
    ("split a list into pairs", "pairs = [items[i:i + 2] for i in range(0, len(items), 2)]"),
    ("check if a number is a perfect square", "is_square = int(n ** 0.5) ** 2 == n"),
    ("remove duplicates while keeping order", "unique = list(dict.fromkeys(items))"),
    ("compute compound interest", "amount = principal * (1 + rate) ** years"),
    ("print numbers from 10 down to 1", "for i in range(10, 0, -1):\n    print(i)"),
]


def main():
    data = {"near": NEAR, "far": FAR}
    with open(HERE / "ood_code.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    with open(HERE / "ood_instructions.json", "w", encoding="utf-8") as f:
        json.dump([{"instruction": i, "response": r} for i, r in OOD_INSTRUCTIONS], f,
                  ensure_ascii=False, indent=2)
    print(f"near={len(NEAR)} far={len(FAR)} instructions={len(OOD_INSTRUCTIONS)}")


if __name__ == "__main__":
    main()
