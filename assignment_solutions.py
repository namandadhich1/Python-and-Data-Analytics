"""Python, OOP & NumPy Coding Assignment - Solutions (Q1-Q15)"""
import re
import time
import functools
from collections import Counter, defaultdict
import numpy as np



# Q1
def top_k_words(text, k):
    words = re.findall(r"[a-z0-9']+", text.lower())
    words = [w.strip("'") for w in words if w.strip("'")]
    counts = Counter(words)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:k]]


# Q2
def flatten_dict(d, parent_key="", sep="."):
    items = {}
    for key, val in d.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(val, dict):
            items.update(flatten_dict(val, new_key, sep))
        else:
            items[new_key] = val
    return items


# Q3
def chunk_list(data, size):
    if size <= 0:
        raise ValueError("size must be positive")
    for i in range(0, len(data), size):
        yield data[i:i + size]          # last chunk may be shorter


# Q4
def summarize_logs(logs):
    parts = [[p.strip() for p in line.split("|")] for line in logs]
    counts = Counter(p[1] for p in parts)
    summary = {lvl: counts.get(lvl, 0) for lvl in ("INFO", "WARNING", "ERROR")}
    error_times = [p[0] for p in parts if p[1] == "ERROR"]
    return summary, error_times


# Q5
def measure_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        ms = (time.perf_counter() - start) * 1000
        print(f"{func.__name__} took {ms:.3f} ms")
        return result
    return wrapper


@measure_time
def sum_of_squares(n=1_000_000):
    return sum(i * i for i in range(1, n + 1))


# Q6
class BankAccount:
    def __init__(self, opening_balance=0):
        if opening_balance < 0:
            raise ValueError("Opening balance cannot be negative")
        self.__balance = opening_balance
        self.__transactions = []

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.__balance += amount
        self.__transactions.append(("deposit", amount))

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("Withdrawal must be positive")
        if amount > self.__balance:
            raise ValueError("Insufficient funds")
        self.__balance -= amount
        self.__transactions.append(("withdraw", amount))

    @property
    def balance(self):
        return self.__balance

    @property
    def transactions(self):
        return list(self.__transactions)


# Q7
class Employee:
    def __init__(self, name, base_salary):
        self.name = name
        self.base_salary = base_salary

    def calculate_pay(self):
        return self.base_salary


class FullTimeEmployee(Employee):
    def __init__(self, name, base_salary, bonus):
        super().__init__(name, base_salary)
        self.bonus = bonus

    def calculate_pay(self):
        return self.base_salary + self.bonus


class ContractEmployee(Employee):
    def __init__(self, name, hourly_rate, hours_worked):
        super().__init__(name, 0)
        self.hourly_rate = hourly_rate
        self.hours_worked = hours_worked

    def calculate_pay(self):
        return self.hourly_rate * self.hours_worked


# Q8
class Vector2D:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __add__(self, o):
        return Vector2D(self.x + o.x, self.y + o.y)

    def __sub__(self, o):
        return Vector2D(self.x - o.x, self.y - o.y)

    def __eq__(self, o):
        return isinstance(o, Vector2D) and self.x == o.x and self.y == o.y

    def __hash__(self):
        return hash((self.x, self.y))

    def __repr__(self):
        return f"Vector2D({self.x}, {self.y})"


# Q9
class Student:
    total_students = 0

    def __init__(self, name, roll_no, marks):
        self.name, self.roll_no, self.marks = name, roll_no, marks
        Student.total_students += 1

    @classmethod
    def from_string(cls, data_str):
        name, roll, marks = (s.strip() for s in data_str.split(","))
        return cls(name, roll, float(marks))

    @staticmethod
    def is_passing(marks):
        return marks >= 40


# Q10
class Book:
    def __init__(self, title, author, isbn, is_available=True):
        self.title, self.author, self.isbn = title, author, isbn
        self.is_available = is_available

    def __repr__(self):
        return f"Book({self.title!r}, {self.author!r}, available={self.is_available})"


class Library:
    def __init__(self):
        self.books = {}                      # isbn -> Book (composition)

    def add_book(self, book):
        self.books[book.isbn] = book

    def borrow_book(self, isbn):
        book = self.books.get(isbn)
        if book is None or not book.is_available:
            return False
        book.is_available = False
        return True

    def return_book(self, isbn):
        book = self.books.get(isbn)
        if book is None or book.is_available:
            return False
        book.is_available = True
        return True

    def search_by_author(self, author):
        return [b for b in self.books.values()
                if b.author.lower() == author.lower()]



# Q11
def q11():
    scores = np.random.randint(0, 101, 20)
    grades = np.select([scores >= 85, scores >= 70, scores >= 50],
                       ["A", "B", "C"], default="F")
    return scores, grades


# Q12
def q12():
    X = np.random.rand(6, 4)
    Z = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    return Z, Z.mean(axis=1), Z.std(axis=1)


# Q13
def q13():
    M = np.random.rand(5, 5) * 10
    idx = np.random.choice(25, 4, replace=False)
    M.flat[idx] = np.nan
    col_means = np.nanmean(M, axis=0)
    filled = np.where(np.isnan(M), col_means, M)
    return M, filled


# Q14
def q14():
    A = np.random.rand(4, 2)
    B = np.random.rand(3, 2)
    D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
    return D


# Q15
def q15():
    A = np.array([[3, 2, -1], [2, -2, 4], [-1, 0.5, -1]])
    b = np.array([1, -2, 0])
    sol = np.linalg.solve(A, b)
    ok = np.allclose(A @ sol, b)
    vals, vecs = np.linalg.eig(A)
    return sol, ok, vals, vecs


# ---------------- DRIVER ----------------
if __name__ == "__main__":
    print("Q1", top_k_words("The cat and the hat. The cat sat; a hat!", 3))
    print("Q2", flatten_dict({"a": 1, "b": {"c": 2, "d": {"e": 3}}}))
    print("Q3", list(chunk_list([1, 2, 3, 4, 5, 6, 7], 3)))
    logs = ["2026-11-30 10:15:02 | ERROR | Database timeout",
            "2026-11-30 10:16:10 | INFO | Started",
            "2026-11-30 10:17:45 | WARNING | Slow query",
            "2026-11-30 10:18:00 | ERROR | Disk full"]
    print("Q4", summarize_logs(logs))
    print("Q5", sum_of_squares())

    acc = BankAccount(100)
    acc.deposit(50); acc.withdraw(30)
    print("Q6 balance:", acc.balance)
    for bad in (lambda: acc.withdraw(500), lambda: acc.deposit(-5)):
        try:
            bad()
        except ValueError as e:
            print("Q6 error:", e)

    staff = [FullTimeEmployee("Asha", 50000, 5000),
             ContractEmployee("Ravi", 500, 80), Employee("Meera", 30000)]
    for e in staff:
        print(f"Q7 {e.name}: {e.calculate_pay()}")

    v1, v2 = Vector2D(1, 2), Vector2D(3, 4)
    print("Q8", v1 + v2, v1 - v2, v1 == v2, v1 == Vector2D(1, 2))

    s = Student.from_string("Kiran,1BI23EC001,72")
    Student("Neha", "1BI23EC002", 35)
    print("Q9", s.name, Student.total_students, Student.is_passing(s.marks),
          Student.is_passing(35))

    lib = Library()
    lib.add_book(Book("Signals", "Oppenheim", "111"))
    lib.add_book(Book("Networks", "Hayt", "222"))
    print("Q10", lib.borrow_book("111"), lib.borrow_book("111"),
          lib.return_book("111"), lib.search_by_author("hayt"))

    sc, gr = q11()
    print("Q11", sc, gr, sep="\n")
    Z, m, sd = q12()
    print("Q12 means~0:", np.allclose(m, 0), "stds~1:", np.allclose(sd, 1))
    M, F = q13()
    print("Q13 NaNs left:", np.isnan(F).sum()); print(F.round(2))
    D = q14()
    print("Q14 shape", D.shape); print(D.round(3))
    sol, ok, vals, vecs = q15()
    print("Q15 solution (x,y,z):", sol, "| allclose:", ok)
    print("eigenvalues:", vals); print("eigenvectors:\n", vecs)
