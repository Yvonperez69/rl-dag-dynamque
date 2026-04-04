"""Structured benchmark tasks for RL-based code generation.

This module keeps `all_tasks` as a list of prompt strings so the current
training code remains compatible. It also exposes richer task metadata for
future reward functions built around public and hidden tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent
from typing import Mapping


@dataclass(frozen=True)
class TaskSpec:
    id: str
    prompt: str
    difficulty: str
    family: str
    mode: str
    starter_files: Mapping[str, str]
    public_tests: tuple[str, ...]
    hidden_tests: tuple[str, ...]
    timeout_sec: int = 2
    expected_entrypoint: str = "solution.py"
    tags: tuple[str, ...] = ()


def _clean(text: str) -> str:
    return dedent(text).strip()


def _task(
    *,
    id: str,
    prompt: str,
    difficulty: str,
    family: str,
    mode: str,
    starter_files: Mapping[str, str],
    public_tests: tuple[str, ...],
    hidden_tests: tuple[str, ...],
    timeout_sec: int = 2,
    expected_entrypoint: str = "solution.py",
    tags: tuple[str, ...] = (),
) -> TaskSpec:
    return TaskSpec(
        id=id,
        prompt=_clean(prompt),
        difficulty=difficulty,
        family=family,
        mode=mode,
        starter_files=dict(starter_files),
        public_tests=tuple(public_tests),
        hidden_tests=tuple(hidden_tests),
        timeout_sec=timeout_sec,
        expected_entrypoint=expected_entrypoint,
        tags=tuple(tags),
    )


train_task_specs = (
    _task(
        id="algo_fib_iter",
        prompt="""
        Implement `fib(n: int) -> int` in `solution.py`.

        Requirements:
        - Return the nth Fibonacci number with `fib(0) == 0` and `fib(1) == 1`.
        - Raise `ValueError` if `n` is negative.
        - Use an iterative O(n) implementation.
        - Do not print anything and do not read input.
        """,
        difficulty="easy",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def fib(n: int) -> int:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import fib

                assert fib(0) == 0
                assert fib(1) == 1
                assert fib(7) == 13
                """
            ),
            _clean(
                """
                from solution import fib

                try:
                    fib(-1)
                except ValueError:
                    pass
                else:
                    raise AssertionError("negative input must raise ValueError")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import fib

                assert fib(10) == 55
                assert fib(25) == 75025
                """
            ),
            _clean(
                """
                from solution import fib

                assert fib(2) == 1
                assert fib(3) == 2
                assert fib(15) == 610
                """
            ),
        ),
        tags=("dp", "iterative", "integer"),
    ),
    _task(
        id="string_palindrome_normalized",
        prompt="""
        Implement `is_palindrome(text: str) -> bool` in `solution.py`.

        Requirements:
        - Ignore case.
        - Ignore non-alphanumeric characters.
        - Return `True` for empty strings after normalization.
        - Do not print anything.
        """,
        difficulty="easy",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def is_palindrome(text: str) -> bool:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import is_palindrome

                assert is_palindrome("radar") is True
                assert is_palindrome("python") is False
                """
            ),
            _clean(
                """
                from solution import is_palindrome

                assert is_palindrome("A man, a plan, a canal: Panama!") is True
                assert is_palindrome("No lemon, no melon") is True
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import is_palindrome

                assert is_palindrome("12321") is True
                assert is_palindrome("Was it a car or a cat I saw?") is True
                """
            ),
            _clean(
                """
                from solution import is_palindrome

                assert is_palindrome("ab_a") is True
                assert is_palindrome("abca") is False
                """
            ),
        ),
        tags=("string", "normalization"),
    ),
    _task(
        id="math_factorial_validated",
        prompt="""
        Implement `factorial(n: int) -> int` in `solution.py`.

        Requirements:
        - Return `n!` for `n >= 0`.
        - Raise `ValueError` if `n` is negative.
        - Raise `TypeError` if `n` is not an integer.
        - Do not use recursion.
        """,
        difficulty="easy",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def factorial(n: int) -> int:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import factorial

                assert factorial(0) == 1
                assert factorial(5) == 120
                """
            ),
            _clean(
                """
                from solution import factorial

                try:
                    factorial(-3)
                except ValueError:
                    pass
                else:
                    raise AssertionError("negative input must raise ValueError")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import factorial

                try:
                    factorial(3.5)
                except TypeError:
                    pass
                else:
                    raise AssertionError("non integer input must raise TypeError")
                """
            ),
            _clean(
                """
                from solution import factorial

                assert factorial(1) == 1
                assert factorial(8) == 40320
                """
            ),
        ),
        tags=("math", "validation"),
    ),
    _task(
        id="search_binary_leftmost",
        prompt="""
        Implement `binary_search_leftmost(values: list[int], target: int) -> int`
        in `solution.py`.

        Requirements:
        - `values` is sorted in ascending order.
        - Return the leftmost index of `target`.
        - Return `-1` if the target is absent.
        - Do not use `list.index()` or `bisect`.
        """,
        difficulty="medium",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def binary_search_leftmost(values: list[int], target: int) -> int:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import binary_search_leftmost

                assert binary_search_leftmost([1, 3, 5, 7], 5) == 2
                assert binary_search_leftmost([1, 3, 5, 7], 2) == -1
                """
            ),
            _clean(
                """
                from solution import binary_search_leftmost

                assert binary_search_leftmost([1, 2, 2, 2, 3], 2) == 1
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import binary_search_leftmost

                assert binary_search_leftmost([], 10) == -1
                assert binary_search_leftmost([4], 4) == 0
                """
            ),
            _clean(
                """
                from solution import binary_search_leftmost

                assert binary_search_leftmost([0, 0, 0, 1], 0) == 0
                assert binary_search_leftmost([1, 2, 3, 4, 5], 5) == 4
                """
            ),
        ),
        tags=("search", "array"),
    ),
    _task(
        id="merge_sorted_lists",
        prompt="""
        Implement `merge_sorted_lists(left: list[int], right: list[int]) -> list[int]`
        in `solution.py`.

        Requirements:
        - Both inputs are already sorted in ascending order.
        - Return a new sorted list containing all elements from both inputs.
        - Preserve duplicates.
        - Do not mutate the input lists.
        """,
        difficulty="medium",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def merge_sorted_lists(left: list[int], right: list[int]) -> list[int]:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import merge_sorted_lists

                assert merge_sorted_lists([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]
                """
            ),
            _clean(
                """
                from solution import merge_sorted_lists

                left = [1, 2, 2]
                right = [2, 3]
                merged = merge_sorted_lists(left, right)
                assert merged == [1, 2, 2, 2, 3]
                assert left == [1, 2, 2]
                assert right == [2, 3]
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import merge_sorted_lists

                assert merge_sorted_lists([], []) == []
                assert merge_sorted_lists([], [1, 2]) == [1, 2]
                """
            ),
            _clean(
                """
                from solution import merge_sorted_lists

                assert merge_sorted_lists([-3, 0, 4], [-2, 4, 10]) == [-3, -2, 0, 4, 4, 10]
                """
            ),
        ),
        tags=("merge", "array"),
    ),
    _task(
        id="substring_longest_unique",
        prompt="""
        Implement `longest_unique_substring_length(text: str) -> int` in `solution.py`.

        Requirements:
        - Return the length of the longest substring without repeated characters.
        - Handle empty strings.
        - The solution should run in O(n) time.
        - Do not print anything.
        """,
        difficulty="medium",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def longest_unique_substring_length(text: str) -> int:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import longest_unique_substring_length

                assert longest_unique_substring_length("") == 0
                assert longest_unique_substring_length("abcabcbb") == 3
                """
            ),
            _clean(
                """
                from solution import longest_unique_substring_length

                assert longest_unique_substring_length("bbbbb") == 1
                assert longest_unique_substring_length("pwwkew") == 3
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import longest_unique_substring_length

                assert longest_unique_substring_length("abba") == 2
                assert longest_unique_substring_length("dvdf") == 3
                """
            ),
            _clean(
                """
                from solution import longest_unique_substring_length

                assert longest_unique_substring_length("tmmzuxt") == 5
                """
            ),
        ),
        tags=("sliding-window", "string"),
    ),
    _task(
        id="files_csv_column_averages",
        prompt="""
        Implement `column_averages(path: str) -> dict[str, float]` in `solution.py`.

        Requirements:
        - Read a CSV file with a header row.
        - The first column is an identifier and must be ignored.
        - All remaining columns are numeric.
        - Ignore blank lines.
        - Return a dictionary mapping column names to averages.
        """,
        difficulty="medium",
        family="files",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def column_averages(path: str) -> dict[str, float]:
                    raise NotImplementedError
                """
            ),
            "sample_scores.csv": _clean(
                """
                name,math,science
                alice,10,14
                bob,20,16
                """
            ),
        },
        public_tests=(
            _clean(
                """
                from pathlib import Path
                from solution import column_averages

                csv_path = Path("tmp_scores.csv")
                csv_path.write_text("name,math,science\\nalice,10,20\\nbob,30,40\\n", encoding="utf-8")
                result = column_averages(str(csv_path))
                assert result == {"math": 20.0, "science": 30.0}
                csv_path.unlink()
                """
            ),
            _clean(
                """
                from pathlib import Path
                from solution import column_averages

                csv_path = Path("tmp_blank_lines.csv")
                csv_path.write_text("name,score\\nanna,4\\n\\nben,6\\n", encoding="utf-8")
                assert column_averages(str(csv_path)) == {"score": 5.0}
                csv_path.unlink()
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from pathlib import Path
                from solution import column_averages

                csv_path = Path("tmp_three_cols.csv")
                csv_path.write_text(
                    "id,a,b,c\\nrow1,1,2,3\\nrow2,4,5,6\\nrow3,7,8,9\\n",
                    encoding="utf-8",
                )
                assert column_averages(str(csv_path)) == {"a": 4.0, "b": 5.0, "c": 6.0}
                csv_path.unlink()
                """
            ),
            _clean(
                """
                from pathlib import Path
                from solution import column_averages

                csv_path = Path("tmp_single_row.csv")
                csv_path.write_text("id,score\\nonly,42\\n", encoding="utf-8")
                assert column_averages(str(csv_path)) == {"score": 42.0}
                csv_path.unlink()
                """
            ),
        ),
        tags=("csv", "io", "aggregation"),
    ),
    _task(
        id="files_json_extract_field",
        prompt="""
        Implement `extract_field(path: str, field: str, default=None) -> list`
        in `solution.py`.

        Requirements:
        - The JSON file contains a list of objects.
        - Return the value of `field` for each object.
        - If a record does not contain the field, append `default`.
        - Preserve the original order.
        """,
        difficulty="medium",
        family="files",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def extract_field(path: str, field: str, default=None) -> list:
                    raise NotImplementedError
                """
            ),
            "records.json": _clean(
                """
                [
                  {"name": "Ada", "age": 36},
                  {"name": "Linus"},
                  {"name": "Grace", "age": 41}
                ]
                """
            ),
        },
        public_tests=(
            _clean(
                """
                import json
                from pathlib import Path
                from solution import extract_field

                path = Path("tmp_records.json")
                path.write_text(
                    json.dumps([{"name": "Ada"}, {"name": "Grace"}]),
                    encoding="utf-8",
                )
                assert extract_field(str(path), "name") == ["Ada", "Grace"]
                path.unlink()
                """
            ),
            _clean(
                """
                import json
                from pathlib import Path
                from solution import extract_field

                path = Path("tmp_missing.json")
                path.write_text(
                    json.dumps([{"age": 10}, {"age": 20, "name": "Bob"}]),
                    encoding="utf-8",
                )
                assert extract_field(str(path), "name", default="unknown") == ["unknown", "Bob"]
                path.unlink()
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                import json
                from pathlib import Path
                from solution import extract_field

                path = Path("tmp_nested.json")
                path.write_text(
                    json.dumps([{"meta": {"a": 1}}, {"meta": {"a": 2}}, {}]),
                    encoding="utf-8",
                )
                values = extract_field(str(path), "meta", default={})
                assert values[0] == {"a": 1}
                assert values[1] == {"a": 2}
                assert values[2] == {}
                path.unlink()
                """
            ),
            _clean(
                """
                import json
                from pathlib import Path
                from solution import extract_field

                path = Path("tmp_mixed.json")
                path.write_text(json.dumps([]), encoding="utf-8")
                assert extract_field(str(path), "name") == []
                path.unlink()
                """
            ),
        ),
        tags=("json", "io", "lists"),
    ),
    _task(
        id="files_word_frequency",
        prompt="""
        Implement `word_frequency(path: str) -> dict[str, int]` in `solution.py`.

        Requirements:
        - Read a UTF-8 text file.
        - Count words case-insensitively.
        - Ignore punctuation.
        - Return a dictionary of word counts.
        """,
        difficulty="medium",
        family="files",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def word_frequency(path: str) -> dict[str, int]:
                    raise NotImplementedError
                """
            ),
            "sample_text.txt": "Hello, hello world.\nWorld of tests.\n",
        },
        public_tests=(
            _clean(
                """
                from pathlib import Path
                from solution import word_frequency

                path = Path("tmp_text.txt")
                path.write_text("Hello, hello world!", encoding="utf-8")
                assert word_frequency(str(path)) == {"hello": 2, "world": 1}
                path.unlink()
                """
            ),
            _clean(
                """
                from pathlib import Path
                from solution import word_frequency

                path = Path("tmp_lines.txt")
                path.write_text("One fish\\nTwo fish\\n", encoding="utf-8")
                assert word_frequency(str(path)) == {"one": 1, "fish": 2, "two": 1}
                path.unlink()
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from pathlib import Path
                from solution import word_frequency

                path = Path("tmp_punctuation.txt")
                path.write_text("Go, go... stop; stop!", encoding="utf-8")
                assert word_frequency(str(path)) == {"go": 2, "stop": 2}
                path.unlink()
                """
            ),
            _clean(
                """
                from pathlib import Path
                from solution import word_frequency

                path = Path("tmp_empty.txt")
                path.write_text("", encoding="utf-8")
                assert word_frequency(str(path)) == {}
                path.unlink()
                """
            ),
        ),
        tags=("io", "text", "parsing"),
    ),
    _task(
        id="oop_bank_account_bugfix",
        prompt="""
        Fix `BankAccount` in `solution.py`.

        Requirements:
        - The constructor accepts an optional non-negative opening balance.
        - `deposit(amount)` adds money and returns the new balance.
        - `withdraw(amount)` removes money and returns the new balance.
        - Negative or zero deposits must raise `ValueError`.
        - Negative or zero withdrawals must raise `ValueError`.
        - Withdrawing more than the current balance must raise `ValueError`.
        """,
        difficulty="medium",
        family="oop",
        mode="bugfix",
        starter_files={
            "solution.py": _clean(
                """
                class BankAccount:
                    def __init__(self, opening_balance: float = 0.0) -> None:
                        self.balance = opening_balance

                    def deposit(self, amount: float) -> float:
                        self.balance += amount
                        return self.balance

                    def withdraw(self, amount: float) -> float:
                        self.balance -= amount
                        return self.balance
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import BankAccount

                account = BankAccount(100)
                assert account.deposit(25) == 125
                assert account.withdraw(20) == 105
                """
            ),
            _clean(
                """
                from solution import BankAccount

                account = BankAccount(50)
                for amount in (0, -1):
                    try:
                        account.deposit(amount)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("invalid deposit must raise ValueError")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import BankAccount

                try:
                    BankAccount(-10)
                except ValueError:
                    pass
                else:
                    raise AssertionError("negative opening balance must raise ValueError")
                """
            ),
            _clean(
                """
                from solution import BankAccount

                account = BankAccount(10)
                try:
                    account.withdraw(20)
                except ValueError:
                    pass
                else:
                    raise AssertionError("overdraft must raise ValueError")
                """
            ),
        ),
        tags=("class", "state", "validation"),
    ),
    _task(
        id="oop_linked_list_reverse",
        prompt="""
        Implement a `LinkedList` class in `solution.py`.

        Requirements:
        - The class must expose `append(value)`, `to_list()`, and `reverse()`.
        - `append` adds to the tail.
        - `to_list` returns a Python list of node values.
        - `reverse` reverses the list in place and returns `None`.
        - An empty list must be supported.
        """,
        difficulty="medium",
        family="oop",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                class LinkedList:
                    def append(self, value):
                        raise NotImplementedError

                    def to_list(self):
                        raise NotImplementedError

                    def reverse(self) -> None:
                        raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import LinkedList

                linked = LinkedList()
                linked.append(1)
                linked.append(2)
                linked.append(3)
                assert linked.to_list() == [1, 2, 3]
                linked.reverse()
                assert linked.to_list() == [3, 2, 1]
                """
            ),
            _clean(
                """
                from solution import LinkedList

                linked = LinkedList()
                linked.reverse()
                assert linked.to_list() == []
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import LinkedList

                linked = LinkedList()
                linked.append("a")
                assert linked.to_list() == ["a"]
                linked.reverse()
                assert linked.to_list() == ["a"]
                """
            ),
            _clean(
                """
                from solution import LinkedList

                linked = LinkedList()
                for value in range(5):
                    linked.append(value)
                linked.reverse()
                assert linked.to_list() == [4, 3, 2, 1, 0]
                """
            ),
        ),
        tags=("linked-list", "class", "mutation"),
    ),
    _task(
        id="robustness_sanitize_user_record",
        prompt="""
        Implement `sanitize_user_record(record: dict) -> dict` in `solution.py`.

        Requirements:
        - Required keys are `name`, `email`, and `age`.
        - `name` must become a stripped non-empty string.
        - `email` must become a stripped lowercase string containing `@`.
        - `age` must become an integer between 0 and 130 inclusive.
        - Raise `ValueError` for invalid data and `KeyError` for missing keys.
        - Return a new dictionary and do not mutate the input.
        """,
        difficulty="medium",
        family="testing",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def sanitize_user_record(record: dict) -> dict:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import sanitize_user_record

                original = {"name": " Ada ", "email": " ADA@EXAMPLE.COM ", "age": "36"}
                cleaned = sanitize_user_record(original)
                assert cleaned == {"name": "Ada", "email": "ada@example.com", "age": 36}
                assert original["name"] == " Ada "
                """
            ),
            _clean(
                """
                from solution import sanitize_user_record

                try:
                    sanitize_user_record({"name": "Ada", "email": "bad-email", "age": 36})
                except ValueError:
                    pass
                else:
                    raise AssertionError("invalid email must raise ValueError")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import sanitize_user_record

                try:
                    sanitize_user_record({"name": "Ada", "email": "ada@example.com"})
                except KeyError:
                    pass
                else:
                    raise AssertionError("missing age must raise KeyError")
                """
            ),
            _clean(
                """
                from solution import sanitize_user_record

                for bad_age in (-1, 131, "not-a-number"):
                    try:
                        sanitize_user_record({"name": "Ada", "email": "ada@example.com", "age": bad_age})
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("invalid age must raise ValueError")
                """
            ),
        ),
        tags=("validation", "dict", "normalization"),
    ),
    _task(
        id="robustness_merge_intervals_bugfix",
        prompt="""
        Fix `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`
        in `solution.py`.

        Requirements:
        - The input may be unsorted.
        - Overlapping or touching intervals must be merged.
        - Return intervals sorted by start value.
        - Do not mutate the original input.
        """,
        difficulty="medium",
        family="testing",
        mode="bugfix",
        starter_files={
            "solution.py": _clean(
                """
                def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
                    if not intervals:
                        return []
                    intervals.sort()
                    merged = [intervals[0]]
                    for start, end in intervals[1:]:
                        last_end = merged[-1][1]
                        if start < last_end:
                            merged[-1][1] = max(last_end, end)
                        else:
                            merged.append([start, end])
                    return merged
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import merge_intervals

                assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]
                """
            ),
            _clean(
                """
                from solution import merge_intervals

                original = [[5, 7], [1, 2]]
                result = merge_intervals(original)
                assert result == [[1, 2], [5, 7]]
                assert original == [[5, 7], [1, 2]]
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import merge_intervals

                assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
                """
            ),
            _clean(
                """
                from solution import merge_intervals

                assert merge_intervals([[6, 8], [1, 9], [2, 4], [4, 7]]) == [[1, 9]]
                """
            ),
        ),
        tags=("bugfix", "intervals", "lists"),
    ),
    _task(
        id="numpy_normalize_array",
        prompt="""
        Implement `normalize_array(values)` in `solution.py` using NumPy.

        Requirements:
        - Accept a one-dimensional array-like input.
        - Return a NumPy array with zero mean and unit standard deviation.
        - If the standard deviation is zero, return an array of zeros.
        - Raise `ValueError` for empty input.
        """,
        difficulty="medium",
        family="data",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                import numpy as np


                def normalize_array(values):
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                import numpy as np
                from solution import normalize_array

                normalized = normalize_array([1, 2, 3, 4])
                assert np.allclose(normalized.mean(), 0.0)
                assert np.allclose(normalized.std(), 1.0)
                """
            ),
            _clean(
                """
                import numpy as np
                from solution import normalize_array

                assert np.allclose(normalize_array([5, 5, 5]), np.zeros(3))
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                import numpy as np
                from solution import normalize_array

                result = normalize_array(np.array([10.0, 20.0]))
                assert isinstance(result, np.ndarray)
                assert result.shape == (2,)
                """
            ),
            _clean(
                """
                from solution import normalize_array

                try:
                    normalize_array([])
                except ValueError:
                    pass
                else:
                    raise AssertionError("empty input must raise ValueError")
                """
            ),
        ),
        tags=("numpy", "statistics"),
    ),
    _task(
        id="data_moving_average",
        prompt="""
        Implement `moving_average(values: list[float], window: int) -> list[float]`
        in `solution.py`.

        Requirements:
        - Return the moving average over contiguous windows.
        - Raise `ValueError` if `window <= 0` or `window > len(values)`.
        - Return floats.
        - Do not mutate the input.
        """,
        difficulty="medium",
        family="data",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def moving_average(values: list[float], window: int) -> list[float]:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import moving_average

                assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
                """
            ),
            _clean(
                """
                from solution import moving_average

                assert moving_average([5, 7, 9], 3) == [7.0]
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import moving_average

                try:
                    moving_average([1, 2, 3], 0)
                except ValueError:
                    pass
                else:
                    raise AssertionError("window=0 must raise ValueError")
                """
            ),
            _clean(
                """
                from solution import moving_average

                original = [1.0, 2.0, 3.0]
                result = moving_average(original, 1)
                assert result == [1.0, 2.0, 3.0]
                assert original == [1.0, 2.0, 3.0]
                """
            ),
        ),
        tags=("array", "window", "time-series"),
    ),
    _task(
        id="math_prime_check",
        prompt="""
        Implement `is_prime(n: int) -> bool` in `solution.py`.

        Requirements:
        - Return `True` only for prime integers greater than 1.
        - Return `False` for numbers less than 2.
        - Raise `TypeError` if `n` is not an integer.
        - Use a square-root style primality test.
        """,
        difficulty="easy",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def is_prime(n: int) -> bool:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import is_prime

                assert is_prime(2) is True
                assert is_prime(17) is True
                assert is_prime(18) is False
                """
            ),
            _clean(
                """
                from solution import is_prime

                assert is_prime(0) is False
                assert is_prime(1) is False
                assert is_prime(-7) is False
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import is_prime

                try:
                    is_prime(2.5)
                except TypeError:
                    pass
                else:
                    raise AssertionError("non integer input must raise TypeError")
                """
            ),
            _clean(
                """
                from solution import is_prime

                assert is_prime(7919) is True
                assert is_prime(7920) is False
                """
            ),
        ),
        tags=("math", "number-theory"),
    ),
    _task(
        id="oop_lru_cache",
        prompt="""
        Implement an `LRUCache` class in `solution.py`.

        Requirements:
        - The constructor receives a positive integer capacity.
        - `get(key)` returns the stored value or `-1` if missing.
        - `put(key, value)` stores the pair and evicts the least recently used key
          when the capacity is exceeded.
        - Reading an entry makes it most recently used.
        """,
        difficulty="hard",
        family="oop",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                class LRUCache:
                    def __init__(self, capacity: int) -> None:
                        raise NotImplementedError

                    def get(self, key):
                        raise NotImplementedError

                    def put(self, key, value) -> None:
                        raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import LRUCache

                cache = LRUCache(2)
                cache.put(1, 1)
                cache.put(2, 2)
                assert cache.get(1) == 1
                cache.put(3, 3)
                assert cache.get(2) == -1
                """
            ),
            _clean(
                """
                from solution import LRUCache

                cache = LRUCache(1)
                cache.put("a", 10)
                cache.put("b", 20)
                assert cache.get("a") == -1
                assert cache.get("b") == 20
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import LRUCache

                try:
                    LRUCache(0)
                except ValueError:
                    pass
                else:
                    raise AssertionError("capacity=0 must raise ValueError")
                """
            ),
            _clean(
                """
                from solution import LRUCache

                cache = LRUCache(2)
                cache.put(1, 1)
                cache.put(2, 2)
                cache.get(1)
                cache.put(3, 3)
                assert cache.get(1) == 1
                assert cache.get(2) == -1
                assert cache.get(3) == 3
                """
            ),
        ),
        timeout_sec=3,
        tags=("cache", "design"),
    ),
    _task(
        id="numpy_cosine_similarity",
        prompt="""
        Implement `cosine_similarity(a, b) -> float` in `solution.py` using NumPy.

        Requirements:
        - Accept one-dimensional vectors of equal length.
        - Return the cosine similarity as a Python float.
        - Raise `ValueError` for mismatched lengths or zero vectors.
        - Do not modify the inputs.
        """,
        difficulty="medium",
        family="data",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                import numpy as np


                def cosine_similarity(a, b) -> float:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                import math
                from solution import cosine_similarity

                assert math.isclose(cosine_similarity([1, 0], [1, 0]), 1.0)
                assert math.isclose(cosine_similarity([1, 0], [0, 1]), 0.0)
                """
            ),
            _clean(
                """
                from solution import cosine_similarity

                try:
                    cosine_similarity([1, 2], [1])
                except ValueError:
                    pass
                else:
                    raise AssertionError("mismatched sizes must raise ValueError")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                import math
                from solution import cosine_similarity

                value = cosine_similarity([1, 2, 3], [1, 2, 3])
                assert math.isclose(value, 1.0)
                """
            ),
            _clean(
                """
                from solution import cosine_similarity

                try:
                    cosine_similarity([0, 0], [1, 2])
                except ValueError:
                    pass
                else:
                    raise AssertionError("zero vector must raise ValueError")
                """
            ),
        ),
        tags=("numpy", "vector", "geometry"),
    ),
)


validation_task_specs = (
    _task(
        id="oop_queue_two_stacks",
        prompt="""
        Implement a `QueueUsingStacks` class in `solution.py`.

        Requirements:
        - Expose `enqueue(value)`, `dequeue()`, and `peek()`.
        - `dequeue` and `peek` must raise `IndexError` on an empty queue.
        - Preserve FIFO order.
        - Do not use `collections.deque`.
        """,
        difficulty="medium",
        family="oop",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                class QueueUsingStacks:
                    def enqueue(self, value) -> None:
                        raise NotImplementedError

                    def dequeue(self):
                        raise NotImplementedError

                    def peek(self):
                        raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import QueueUsingStacks

                queue = QueueUsingStacks()
                queue.enqueue(1)
                queue.enqueue(2)
                assert queue.peek() == 1
                assert queue.dequeue() == 1
                assert queue.dequeue() == 2
                """
            ),
            _clean(
                """
                from solution import QueueUsingStacks

                queue = QueueUsingStacks()
                try:
                    queue.dequeue()
                except IndexError:
                    pass
                else:
                    raise AssertionError("dequeue on empty queue must raise IndexError")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import QueueUsingStacks

                queue = QueueUsingStacks()
                for value in range(5):
                    queue.enqueue(value)
                assert [queue.dequeue() for _ in range(5)] == [0, 1, 2, 3, 4]
                """
            ),
            _clean(
                """
                from solution import QueueUsingStacks

                queue = QueueUsingStacks()
                queue.enqueue("a")
                queue.enqueue("b")
                assert queue.peek() == "a"
                assert queue.dequeue() == "a"
                assert queue.peek() == "b"
                """
            ),
        ),
        tags=("queue", "stacks"),
    ),
    _task(
        id="graph_dijkstra_shortest_path",
        prompt="""
        Implement `shortest_path_cost(graph: dict[str, dict[str, int]], start: str, end: str)`
        in `solution.py`.

        Requirements:
        - `graph[node]` maps neighbors to non-negative edge weights.
        - Return the minimum path cost from `start` to `end`.
        - Return `float("inf")` when `end` is unreachable.
        - Raise `ValueError` if a negative edge weight is present.
        """,
        difficulty="hard",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def shortest_path_cost(graph: dict[str, dict[str, int]], start: str, end: str):
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import shortest_path_cost

                graph = {
                    "A": {"B": 1, "C": 4},
                    "B": {"C": 2, "D": 5},
                    "C": {"D": 1},
                    "D": {},
                }
                assert shortest_path_cost(graph, "A", "D") == 4
                """
            ),
            _clean(
                """
                from solution import shortest_path_cost

                graph = {"A": {"B": 3}, "B": {}, "C": {}}
                assert shortest_path_cost(graph, "A", "C") == float("inf")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import shortest_path_cost

                graph = {"A": {"B": -1}, "B": {}}
                try:
                    shortest_path_cost(graph, "A", "B")
                except ValueError:
                    pass
                else:
                    raise AssertionError("negative weights must raise ValueError")
                """
            ),
            _clean(
                """
                from solution import shortest_path_cost

                graph = {
                    "S": {"A": 2, "B": 5},
                    "A": {"B": 1, "T": 7},
                    "B": {"T": 1},
                    "T": {},
                }
                assert shortest_path_cost(graph, "S", "T") == 4
                """
            ),
        ),
        timeout_sec=3,
        tags=("graph", "shortest-path"),
    ),
    _task(
        id="data_linear_regression",
        prompt="""
        Implement `fit_line(x, y) -> tuple[float, float]` in `solution.py`.

        Requirements:
        - Use NumPy.
        - Return `(slope, intercept)` for the least-squares line.
        - Raise `ValueError` if `x` and `y` have different lengths or fewer than 2 points.
        - Return Python floats.
        """,
        difficulty="hard",
        family="data",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                import numpy as np


                def fit_line(x, y) -> tuple[float, float]:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                import math
                from solution import fit_line

                slope, intercept = fit_line([0, 1, 2], [1, 3, 5])
                assert math.isclose(slope, 2.0)
                assert math.isclose(intercept, 1.0)
                """
            ),
            _clean(
                """
                from solution import fit_line

                try:
                    fit_line([1], [2])
                except ValueError:
                    pass
                else:
                    raise AssertionError("need at least two points")
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                import math
                from solution import fit_line

                slope, intercept = fit_line([1, 2, 3, 4], [2, 4, 6, 8])
                assert math.isclose(slope, 2.0)
                assert math.isclose(intercept, 0.0)
                """
            ),
            _clean(
                """
                from solution import fit_line

                try:
                    fit_line([1, 2], [1])
                except ValueError:
                    pass
                else:
                    raise AssertionError("mismatched lengths must raise ValueError")
                """
            ),
        ),
        timeout_sec=3,
        tags=("numpy", "regression"),
    ),
)


test_task_specs = (
    _task(
        id="sorting_stable_insertion",
        prompt="""
        Implement `stable_insertion_sort(values: list[tuple[int, str]]) -> list[tuple[int, str]]`
        in `solution.py`.

        Requirements:
        - Sort by the integer key in ascending order.
        - Preserve the relative order of items with equal keys.
        - Return a new list and do not mutate the input.
        - Do not use `sorted()` or `.sort()`.
        """,
        difficulty="medium",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def stable_insertion_sort(values: list[tuple[int, str]]) -> list[tuple[int, str]]:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import stable_insertion_sort

                data = [(2, "b"), (1, "a"), (2, "c")]
                assert stable_insertion_sort(data) == [(1, "a"), (2, "b"), (2, "c")]
                assert data == [(2, "b"), (1, "a"), (2, "c")]
                """
            ),
            _clean(
                """
                from solution import stable_insertion_sort

                assert stable_insertion_sort([]) == []
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import stable_insertion_sort

                data = [(3, "x"), (3, "y"), (1, "z"), (2, "w")]
                assert stable_insertion_sort(data) == [(1, "z"), (2, "w"), (3, "x"), (3, "y")]
                """
            ),
            _clean(
                """
                from solution import stable_insertion_sort

                assert stable_insertion_sort([(1, "a")]) == [(1, "a")]
                """
            ),
        ),
        tags=("sorting", "stable"),
    ),
    _task(
        id="graph_cycle_detection",
        prompt="""
        Implement `has_cycle(graph: dict[str, list[str]]) -> bool` in `solution.py`.

        Requirements:
        - The graph is directed.
        - Return `True` if at least one directed cycle exists.
        - Return `False` otherwise.
        - The graph may contain disconnected components.
        """,
        difficulty="medium",
        family="algorithms",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def has_cycle(graph: dict[str, list[str]]) -> bool:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                from solution import has_cycle

                assert has_cycle({"A": ["B"], "B": ["C"], "C": ["A"]}) is True
                assert has_cycle({"A": ["B"], "B": [], "C": []}) is False
                """
            ),
            _clean(
                """
                from solution import has_cycle

                assert has_cycle({}) is False
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                from solution import has_cycle

                graph = {
                    "A": ["B"],
                    "B": ["C"],
                    "C": [],
                    "D": ["E"],
                    "E": ["D"],
                }
                assert has_cycle(graph) is True
                """
            ),
            _clean(
                """
                from solution import has_cycle

                graph = {"A": ["B"], "B": ["C"], "C": []}
                assert has_cycle(graph) is False
                """
            ),
        ),
        tags=("graph", "dfs"),
    ),
    _task(
        id="files_json_group_by_key",
        prompt="""
        Implement `group_counts(path: str, field: str) -> dict[str, int]` in `solution.py`.

        Requirements:
        - The JSON file contains a list of objects.
        - Count the number of records for each distinct value of `field`.
        - Ignore records where the field is missing.
        - Return keys as strings.
        """,
        difficulty="medium",
        family="files",
        mode="greenfield",
        starter_files={
            "solution.py": _clean(
                """
                def group_counts(path: str, field: str) -> dict[str, int]:
                    raise NotImplementedError
                """
            )
        },
        public_tests=(
            _clean(
                """
                import json
                from pathlib import Path
                from solution import group_counts

                path = Path("tmp_group.json")
                path.write_text(
                    json.dumps(
                        [
                            {"team": "red"},
                            {"team": "blue"},
                            {"team": "red"},
                            {"other": 1},
                        ]
                    ),
                    encoding="utf-8",
                )
                assert group_counts(str(path), "team") == {"red": 2, "blue": 1}
                path.unlink()
                """
            ),
            _clean(
                """
                import json
                from pathlib import Path
                from solution import group_counts

                path = Path("tmp_numbers.json")
                path.write_text(json.dumps([{"v": 1}, {"v": 1}, {"v": 2}]), encoding="utf-8")
                assert group_counts(str(path), "v") == {"1": 2, "2": 1}
                path.unlink()
                """
            ),
        ),
        hidden_tests=(
            _clean(
                """
                import json
                from pathlib import Path
                from solution import group_counts

                path = Path("tmp_empty_group.json")
                path.write_text(json.dumps([]), encoding="utf-8")
                assert group_counts(str(path), "field") == {}
                path.unlink()
                """
            ),
            _clean(
                """
                import json
                from pathlib import Path
                from solution import group_counts

                path = Path("tmp_bool_group.json")
                path.write_text(json.dumps([{"ok": True}, {"ok": False}, {"ok": True}]), encoding="utf-8")
                assert group_counts(str(path), "ok") == {"True": 2, "False": 1}
                path.unlink()
                """
            ),
        ),
        tags=("json", "aggregation"),
    ),
)


all_task_specs = train_task_specs + validation_task_specs + test_task_specs
TASKS_BY_ID = {task.id: task for task in all_task_specs}
PROMPT_TO_TASK = {task.prompt: task for task in all_task_specs}


def _prompts(specs: tuple[TaskSpec, ...]) -> list[str]:
    return [task.prompt for task in specs]


# Backward-compatible prompt lists used by the current training loop.
all_tasks = _prompts(train_task_specs)
validation_tasks = _prompts(validation_task_specs)
test_tasks = _prompts(test_task_specs)


# Category prompt views kept for compatibility with the previous module layout.
tasks_easy = [task.prompt for task in all_task_specs if task.difficulty == "easy"]
tasks_medium = [task.prompt for task in all_task_specs if task.difficulty in {"medium", "hard"}]
tasks_files = [task.prompt for task in all_task_specs if task.family == "files"]
tasks_oop = [task.prompt for task in all_task_specs if task.family == "oop"]
tasks_testing = [task.prompt for task in all_task_specs if task.family == "testing"]
tasks_data = [task.prompt for task in all_task_specs if task.family == "data"]


__all__ = [
    "TaskSpec",
    "TASKS_BY_ID",
    "PROMPT_TO_TASK",
    "train_task_specs",
    "validation_task_specs",
    "test_task_specs",
    "all_task_specs",
    "all_tasks",
    "validation_tasks",
    "test_tasks",
    "tasks_easy",
    "tasks_medium",
    "tasks_files",
    "tasks_oop",
    "tasks_testing",
    "tasks_data",
]
